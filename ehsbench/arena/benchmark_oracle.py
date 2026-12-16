"""Measure one MrRobo Harbor oracle, with the original policies, scoring and camera recording."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import cProfile
from functools import partial
import json
from pathlib import Path
import time
from types import SimpleNamespace
import traceback
from unittest.mock import patch

import numpy as np

from .benchmark import compare, has_forces, physics_trace
from .timing import tick_metrics


def check_clock(steps, count, dt, decimation, control_hz):
    if not steps or count != steps * decimation or not np.isclose(count * dt, steps / control_hz, rtol=0, atol=1e-7):
        raise RuntimeError(f"Unexpected simulator clock advance ({steps} actions, {count} physics steps at {dt} s)")
    return count * dt


def check_trace(samples, count, reference):
    physics = [v for k, v in samples.items() if k.startswith("physics.")]
    if not physics or any(len(a) != count for a in physics):
        raise RuntimeError(f"Incomplete physics trace, expected {count} samples per field")
    if not all(np.isfinite(v).all() for v in samples.values()):
        raise RuntimeError("Non-finite physics or action sample")
    if reference is None:
        return {}
    with np.load(reference, allow_pickle=False) as data:
        return compare(samples, data, compare_prefix=True)


def check_commands(commands, reference):
    """Compare only decision-rate data. The archive may include full substep traces."""
    if not np.isfinite(commands["actions"]).all():
        raise RuntimeError("Non-finite control action")
    with np.load(reference, allow_pickle=False) as data:
        expected = {key: data[key] for key in ("actions", "outcomes")}
    return compare(commands, expected, compare_prefix=True)


def _proxy(env):
    scene = env.unwrapped.scene
    return SimpleNamespace(env=env, arms=scene.articulations, scene=scene, _objects=lambda: list(scene.rigid_objects))


def _seeded_args(argv, seed):
    # Arena parses its global options before the environment subcommand.
    if any(a.split("=")[0] == "--placement_seed" for a in argv):
        raise ValueError("The task already specifies a placement seed")
    return ["--placement_seed", str(seed), *argv]


def _shutdown(close, robot, app, failed):
    # SimulationApp's fast shutdown exits from close(). Forward the result
    # there as well as returning it to a conventional Python caller.
    if failed and app is not None:
        with patch.object(app, "close", partial(app.close, exit_code=1)):
            close(robot)
    else:
        close(robot)


class Monitor:
    """Instrument one episode. Leave action selection and frame consumption to the official evaluation."""

    def __init__(self, args):
        self.args = args
        self.profile = cProfile.Profile() if args.profile else None
        self.trace = ExitStack()
        self.actions, self.outcomes, self.costs, self.frames = [], [], [], []
        self.begins = []
        self.start = self.end = None
        self.saved = set()
        self.failed = True
        self.begin = time.perf_counter()
        self.settling = {}
        self.sampling = args.trace or args.reference is not None

    def on_reset(self, robot):
        if hasattr(self, "base"):
            raise RuntimeError("Expected one episode per process")
        self.base = base = robot._env.unwrapped
        self.sim = base.sim
        self.first = self.sim.get_physics_step_count()
        self.engine = getattr(self.sim, "_ehsbench_accelerator", None)
        self.before = self.engine.counts() if self.engine else None
        proxy = _proxy(robot._env)
        forces = self.args.trace_forces
        if self.args.reference:
            with np.load(self.args.reference, allow_pickle=False) as fields:
                forces = forces or has_forces(fields.files)
        self.samples = self.trace.enter_context(physics_trace(proxy, self.sampling, forces=forces))
        phy = base.cfg.sim.physics
        self.config = dict(task=self.args.task_dir.name, seed=self.args.seed, placement_seed=self.args.placement_seed,
                           embodiment=robot.spec.embodiment,
                           cameras={c.name: c.px for c in robot.spec.cameras}, control_hz=robot.spec.control_hz,
                           dt=base.physics_dt, decimation=base.cfg.decimation, render_interval=base.cfg.sim.render_interval,
                           max_position=phy.max_position_iteration_count, max_velocity=phy.max_velocity_iteration_count,
                           partitions=phy.gpu_max_num_partitions, objects=proxy._objects(), device=str(base.device),
                           joints={name: list(arm.joint_names) for name, arm in proxy.arms.items()},
                           setup_s=time.perf_counter() - self.begin, tracing=self.sampling, force_trace=forces)
        self.config["on_demand_fabric"] = getattr(base, "_ehsbench_on_demand", False)
        self.config["physx_backend"] = self.engine.backend if self.engine else "stock"
        if hasattr(base, "_ehsbench_prefill"):
            self.config["prefill_count"], self.config["prefill_s"] = base._ehsbench_prefill
        self.graphs = [term.apply_actions for term in base.action_manager._terms.values()
                       if hasattr(term.apply_actions, "replays")]
        self.initial_replays = sum(g.replays for g in self.graphs)
        print("Oracle config", json.dumps(self.config), flush=True)

    def on_frame(self, frames, duration):
        for name, size in self.config["cameras"].items():
            if frames[name].shape != (size, size, 3) or frames[name].dtype != np.uint8:
                raise RuntimeError(f"Unexpected {name} image shape or type")
        self.frames.append(duration)

    def finish(self):
        if self.profile:
            self.profile.disable()
            self.profile.dump_stats(str(self.args.out / "rollout.prof"))
        self.trace.close()
        steps = len(self.costs)
        count = self.sim.get_physics_step_count() - self.first
        sim_s = check_clock(steps, count, self.base.physics_dt, self.base.cfg.decimation, self.config["control_hz"])
        expected = {(i, name) for name in self.config["cameras"] for i in range(1, steps + 1)}
        if not expected or self.saved != expected or len(self.frames) != steps:
            raise RuntimeError(f"Expected {steps} camera sets and {len(expected)} saved frames, "
                               f"got {len(self.frames)} and {len(self.saved)}")
        if self.engine:
            after = self.engine.counts()
            counts = {key: after[i] - self.before[i] for i, key in enumerate(after._fields) if key != "last_fallback"}
            self.config.update(counts=counts, last_fallback=after.last_fallback)
        self.config["ik_graph_replays"] = sum(g.replays for g in self.graphs) - self.initial_replays
        result = json.loads((self.args.out / "result.json").read_text())
        wall = self.end - self.start
        # Consecutive commands include the intervening frame storage and
        # policy decision. The last cycle ends at the last step or save.
        cycles = np.diff([*self.begins, self.end])
        report = dict(self.config, steps=steps, physics_steps=count, simulated_s=sim_s, wall_s=wall,
                      realtime_factor=sim_s / wall, cycle=tick_metrics(cycles, 1 / self.config["control_hz"]),
                      step_s=sum(self.costs), mean_ms=1000 * float(np.mean(self.costs)),
                      p95_ms=1000 * float(np.percentile(self.costs, 95)), max_ms=1000 * max(self.costs),
                      camera_reads=len(self.frames), frames_saved=len(self.saved), camera_s=sum(self.frames), result=result)
        commands = dict(actions=np.stack(self.actions), outcomes=np.asarray(self.outcomes, dtype=np.uint8))
        if self.sampling:
            self.samples.update(commands)
            if self.args.trace:
                np.savez(self.args.out / "trace.npz", **self.samples)
            report["differences"] = check_trace(self.samples, count, self.args.reference)
            report["differences"].update({f"settling.{k}": v for k, v in self.settling.items()})
        elif self.args.reference_commands:
            report["differences"] = check_commands(commands, self.args.reference_commands)
            report["command_comparison"] = True
        reference = self.args.reference or self.args.reference_commands
        if reference and (recorded := reference.with_name("benchmark.json")).is_file():
            other = json.loads(recorded.read_text())
            for key in ("task", "seed", "placement_seed", "embodiment", "cameras", "joints", "objects", "dt",
                        "control_hz", "decimation", "render_interval", "max_position", "max_velocity", "partitions", "result"):
                if report[key] != other.get(key):
                    report["differences"][key] = {"expected": other.get(key), "actual": report[key]}
        np.savez(self.args.out / "timing.npz", step_s=self.costs, camera_s=self.frames, cycle_s=cycles, **commands)
        print("Oracle benchmark", json.dumps(report, sort_keys=True), flush=True)
        (self.args.out / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n")
        self.failed = (result["status"] != "scored" or bool(report.get("differences"))
                       or (self.args.require_realtime and wall >= sim_s)
                       or (self.args.require_success and not result["outcome"]["success"]))

    def install(self, hooks):
        from inspect_robots.frames import FrameStore
        import mrrobo.embodiments.embodiment as api

        if self.args.placement_seed is not None:
            argv = api.arena_argv

            def seeded(spec):
                return _seeded_args(argv(spec), self.args.placement_seed)

            hooks.enter_context(patch.object(api, "arena_argv", seeded))

        original = api.ArenaEmbodiment
        settle = original._settle

        def measured_settle(robot, env):
            reference = self.args.reference and self.args.reference.with_name("settling.npz")
            if reference is not None and not reference.is_file():
                reference = None
            if not self.args.trace and not reference:
                return settle(robot, env)
            sim = env.unwrapped.sim
            before = sim.get_physics_step_count()
            with physics_trace(_proxy(env), True) as samples:
                result = settle(robot, env)
            if self.args.trace:
                np.savez(self.args.out / "settling.npz", **samples)
            self.settling = check_trace(samples, sim.get_physics_step_count() - before, reference)
            return result

        reset, step, read, close = original.reset, original.step, original._read_cameras, original.close

        def measured_reset(robot, *args, **kwargs):
            result = reset(robot, *args, **kwargs)
            self.on_reset(robot)
            return result

        def measured_step(robot, action):
            if self.start is None:
                if self.profile:
                    self.profile.enable()
                self.start = time.perf_counter()
                self.begins.append(self.start)
            else:
                self.begins.append(time.perf_counter())
            self.actions.append(np.asarray(action.data).copy())
            before = time.perf_counter()
            result = step(robot, action)
            self.end = time.perf_counter()
            self.costs.append(self.end - before)
            self.outcomes.append((result.terminated, result.truncated, result.info["success"]))
            return result

        def measured_read(robot):
            begin = time.perf_counter()
            frames = read(robot)
            if self.start is not None:
                self.on_frame(frames, time.perf_counter() - begin)
                self.end = time.perf_counter()
            return frames

        put = FrameStore.put

        def measured_put(store, trial_id, t, camera, image):
            frame = put(store, trial_id, t, camera, image)
            if self.start is not None:
                self.saved.add((t, camera))
                self.end = time.perf_counter()
            return frame

        hooks.enter_context(patch.object(FrameStore, "put", measured_put))

        def measured_close(robot):
            # Kit can exit during shutdown, so validate and flush first.
            try:
                if self.costs:
                    self.finish()
            except Exception:
                traceback.print_exc()
                raise
            finally:
                self.trace.close()
                _shutdown(close, robot, api._ACTIVE_APP, self.failed)

        for name, function in (("_settle", measured_settle), ("reset", measured_reset), ("step", measured_step),
                               ("_read_cameras", measured_read), ("close", measured_close)):
            hooks.enter_context(patch.object(original, name, function))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task_dir", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--placement-seed", type=int,
                        help="also seed the initial Arena layout pool, before the official episode reset")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile", action="store_true", help="Save a cProfile report for the rollout")
    parser.add_argument("--trace", action="store_true", help="Save all physics samples and control actions")
    parser.add_argument("--trace-forces", action="store_true",
                        help="also trace every link wrench and each existing sensor's normal and friction forces")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--reference", type=Path, help="Compare with a fresh stock trace, without replaying actions")
    group.add_argument("--reference-commands", type=Path,
                       help="Check the stock actions, outcomes and result without tracing physics")
    parser.add_argument("--require-realtime", action="store_true")
    parser.add_argument("--require-success", action="store_true")
    args = parser.parse_args()
    if args.trace_forces:
        args.trace = True
    if args.trace and args.reference_commands:
        parser.error("Use --reference for physics comparisons, or omit --trace for command-only checks")
    reference = args.reference or args.reference_commands
    if reference and args.out.resolve() == reference.parent.resolve():
        parser.error("Choose a separate output directory for the comparison run")
    from mrrobo.harbor.oracle_episode import main as oracle

    args.out.mkdir(exist_ok=True, parents=True)
    monitor = Monitor(args)
    with ExitStack() as hooks:
        monitor.install(hooks)
        status = oracle(["--task-dir", str(args.task_dir), "--seed", str(args.seed), "--out", str(args.out),
                         "--log-dir", str(args.out / "inspect")])
    return status or int(monitor.failed)


if __name__ == "__main__":
    raise SystemExit(main())
