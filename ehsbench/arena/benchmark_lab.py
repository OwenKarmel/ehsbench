"""Drive a registered Isaac Lab task with repeatable joint commands and check a stock trace.

For manager-based tasks using the Isaac Sim PhysX backend, one simulated
environment and a flat continuous action space. This exercises the simulator,
including episode resets. It does not attempt to solve the task.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import traceback

import numpy as np

from .benchmark import compare, physics_trace
from .benchmark_oracle import _proxy, check_clock, check_trace
from .timing import tick_metrics


def actions(steps, width):
    t = np.arange(1, steps + 1, dtype=np.float64)[:, None]
    j = np.arange(width, dtype=np.float64)
    return (0.28 * np.sin(t * (0.035 + 0.004 * j) + 0.7 * j)).astype(np.float32)


def compare_reference(samples, path, config):
    with np.load(path, allow_pickle=False) as recorded:
        data = dict(recorded)
    if json.loads(data.pop("config").item()) != config:
        raise ValueError("The task, seed, time step, decimation, objects or joints differ from the reference")
    return compare(samples, data)


def measure(env, args):
    import torch

    base = env.unwrapped
    sim = base.sim
    env.reset(seed=args.seed)
    controller = getattr(sim, "_ehsbench_accelerator", None)
    before = controller.counts() if controller else None
    proxy = _proxy(env)
    shape = env.action_space.shape
    if len(shape) != 2 or shape[0] != 1 or not shape[1]:
        raise ValueError(f"Expected a single flat action vector, got {shape}")
    commands = actions(args.steps, shape[1])
    inputs = torch.as_tensor(commands, device=base.device).unsqueeze(1)
    tracing = bool(args.save or args.reference)
    costs, outcomes = [], []
    first = sim.get_physics_step_count()
    with physics_trace(proxy, tracing, forces=True) as samples:
        torch.cuda.synchronize()
        start = time.perf_counter()
        for i in range(args.steps):
            begin = time.perf_counter()
            _, rewards, done, timeout, _ = env.step(inputs[i])
            if tracing:
                outcomes.append(torch.stack((rewards, done, timeout)).detach().cpu().numpy())
            elif not i:
                torch.cuda.synchronize()
            costs.append(time.perf_counter() - begin)
        torch.cuda.synchronize()
        wall = time.perf_counter() - start
    # A reset without settling steps leaves the adapter uninitialized.
    # In that case its first invocation was inside the measured loop.
    controller = getattr(sim, "_ehsbench_accelerator", None)
    count = sim.get_physics_step_count() - first
    dt = sim.get_physics_dt()
    simulated = check_clock(args.steps, count, dt, base.cfg.decimation, 1 / base.step_dt)
    report = dict(task=args.task, seed=args.seed, steps=args.steps, dt=dt, decimation=base.cfg.decimation,
                  joints={k: list(v.joint_names) for k, v in proxy.arms.items()}, objects=proxy._objects(),
                  physics_steps=count, simulated_s=simulated, wall_s=wall, realtime_factor=simulated / wall,
                  tracing=tracing, physx_backend=controller.backend if controller else "stock",
                  first_tick_ms=1000 * costs[0],
                  **tick_metrics(costs, base.step_dt))
    if len(costs) > 1:
        report["after_first_tick_factor"] = (simulated - base.step_dt) / (wall - costs[0])
    if controller:
        after = controller.counts()
        if before is None:
            before = (0,) * len(after)
        report.update(counts={k: after[i] - before[i] for i, k in enumerate(after._fields) if k != "last_fallback"},
                      last_fallback=after.last_fallback)
    if tracing:
        samples.update(actions=commands, outcomes=np.stack(outcomes))
        report["resets"] = int(np.any(samples["outcomes"][:, 1:, 0], axis=1).sum())
        check_trace(samples, count, None)
        config = {key: report[key] for key in ("task", "seed", "dt", "decimation", "objects", "joints")}
        if args.save:
            np.savez(args.save, config=json.dumps(config), **samples)
        if args.reference:
            report["differences"] = compare_reference(samples, args.reference, config)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", help="A registered Isaac Lab task such as Isaac-Reach-UR10")
    parser.add_argument("--steps", type=int, default=180)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--require-realtime", action="store_true")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--save", type=Path)
    output.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("steps must be positive")

    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True, device="cuda:0").app
    status, env = 1, None
    try:
        import gymnasium as gym
        import isaaclab_tasks  # noqa: F401 - register the gym environments
        from isaaclab_tasks.utils import parse_env_cfg

        cfg = parse_env_cfg(args.task, num_envs=1, device="cuda:0", overrides=["physics=isaacsim_physx"])
        cfg.seed = args.seed
        env = gym.make(args.task, cfg=cfg)
        report = measure(env, args)
        print("Lab benchmark", json.dumps(report, sort_keys=True), flush=True)
        status = int(bool(report.get("differences")) or args.require_realtime and report["realtime_factor"] <= 1)
    except Exception:
        traceback.print_exc()
    finally:
        if env is not None:
            env.close()
        app.close(exit_code=status)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
