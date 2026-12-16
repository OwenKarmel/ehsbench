"""Measure single-scene, headless EHSBench wall time and compare trajectories across fresh processes."""

from __future__ import annotations

import argparse
from functools import partial
from contextlib import contextmanager
import json
from pathlib import Path
import time
import traceback

import numpy as np

from .. import robot
from ..tasks import TASKS
from .env import EHSBenchEnv, _np
from .timing import tick_metrics


def command(home: np.ndarray, t: float) -> np.ndarray:
    """Exercise both arms and both grippers with deterministic absolute commands."""
    x = home.copy()
    a = 2 * np.pi * t / 3
    x[0::7] += (0.17 * np.sin(a), -0.19 * np.sin(a))
    x[1::7] += 0.08 * (1 - np.cos(2 * a))
    x[5::7] += 0.25 * np.sin(0.5 * a)
    x[6::7] += (robot.GRIPPER_OPEN - x[6::7]) * (0.4 - 0.4 * np.cos(2 * a))
    return x


def snapshot(env, state, *, done=False) -> dict[str, np.ndarray]:
    """Read the entire articulation state, including the mimic joints, and all rigid body velocities."""
    # At an episode boundary Lab has already reset the live views.
    # Read those views consistently on both sides of the comparison.
    cached = env.realtime is not None and not done
    fields = env.realtime.snapshot() if cached else {}
    for arm, art in env.arms.items():
        if not cached:
            fields[f"{arm}.q"] = _np(art.data.joint_pos)[0].copy()
            fields[f"{arm}.dq"] = _np(art.data.joint_vel)[0].copy()
        for name, forces in state.arms[arm].contacts.items():
            fields[f"{arm}.{name}.forces"] = np.asarray(forces)
    for name, obj in state.objects.items():
        fields[f"{name}.pos"] = obj.pos.copy()
        fields[f"{name}.quat"] = obj.quat.copy()
        fields[f"{name}.v"] = obj.lin_vel.copy()
        if not cached:
            fields[f"{name}.omega"] = _np(env.scene[name].data.root_ang_vel_w)[0].copy()
    return fields


def compare(actual, reference, *, compare_prefix=False) -> dict:
    """No tolerances. Report the first differing sample and largest absolute delta per field."""
    if set(reference) != set(actual):
        raise ValueError("Reference and run have different fields")
    errors = {}
    for name, values in actual.items():
        expected = reference[name]
        if expected.shape != values.shape:
            if not compare_prefix or not expected.ndim or not values.ndim or expected.shape[1:] != values.shape[1:]:
                raise ValueError(f"{name} has shape {values.shape}, expected {expected.shape}")
            # Policies may stop earlier or later after a divergence. A missing
            # suffix fails parity even if every shared sample is identical.
            length = min(len(expected), len(values))
            errors[name] = {"first": length, "expected_length": len(expected), "actual_length": len(values)}
            expected, values = expected[:length], values[:length]
        if np.array_equal(expected, values):
            continue
        first = int(np.nonzero(expected != values)[0][0])
        delta = np.subtract(values, expected, dtype=np.float64)
        errors.setdefault(name, {}).update(first=first, max_abs=float(np.abs(delta).max()))
    return errors


def force_trace_fields(env):
    """Read existing PhysX views. Do not create reporters or change contact flags."""
    fields = {}
    for name, arm in env.arms.items():
        fields[f"physics.{name}.wrenches"] = arm.root_view.get_link_incoming_joint_force
    dt = env.env.unwrapped.physics_dt
    for name, sensor in env.scene.sensors.items():
        view = getattr(sensor, "contact_view", None)
        if view is not None:
            fields[f"physics.{name}.normal"] = partial(view.get_net_normal_contact_forces, dt)
            fields[f"physics.{name}.friction"] = partial(view.get_net_friction_contact_forces, dt)
    return fields


def has_forces(fields):
    return any(k.startswith("physics.") and k.endswith(".wrenches") for k in fields)


@contextmanager
def physics_trace(env, enabled, *, forces=False):
    """Sample directly after each fetch, before Lab can reset a finished episode."""
    if not enabled:
        yield {}
        return

    import torch
    import warp as wp

    sim = env.env.unwrapped.sim
    sources = {}
    for arm, art in env.arms.items():
        view = art.root_view
        sources[f"physics.{arm}.joints"] = view.get_dof_positions
        sources[f"physics.{arm}.speeds"] = view.get_dof_velocities
        sources[f"physics.{arm}.links"] = view.get_link_transforms
        sources[f"physics.{arm}.velocities"] = view.get_link_velocities
    for name in env._objects():
        view = env.scene[name].root_view
        sources[f"physics.{name}.transform"] = view.get_transforms
        sources[f"physics.{name}.velocity"] = view.get_velocities
    if forces:
        sources.update(force_trace_fields(env))
    records, buffers, frames = {}, {}, []
    step = sim.step
    previous = vars(sim).get("step")

    def capture(*args, **kwargs):
        result = step(*args, **kwargs)
        # PhysX refreshes each view in place. Read all of them on every
        # substep, but synchronize the host once for the whole frame.
        for key, read in sources.items():
            raw = read()
            if key not in buffers or raw.ptr != buffers[key][0]:
                tensor = wp.to_torch(raw)
                buffers[key] = raw.ptr, tensor.shape, tensor.reshape(-1)
        frame = torch.cat([flat for _, _, flat in buffers.values()])
        frames.append(frame.detach().cpu().numpy())
        return result

    sim.step = capture
    try:
        yield records
    finally:
        if previous is None:
            del sim.step
        else:
            sim.step = previous
        if frames:
            matrix = np.stack(frames)
            start = 0
            for key, (_, shape, flat) in buffers.items():
                end = start + flat.shape[0]
                records[key] = matrix[:, start:end].reshape(len(frames), *shape)
                start = end


def run(env, args, reference=None) -> dict:
    import torch

    sim = env.env.unwrapped.sim
    state = env.reset(args.seed)
    commands = None
    full_lift = False
    if args.scripted:
        # Only actuator targets are stored. The whole scene, including
        # grasp forces and success, is simulated anew on every run.
        path = Path(__file__).resolve().parents[2] / "tools/realtime/lift_tube.npz"
        with np.load(path, allow_pickle=False) as data:
            lift = data["actions"]
            commands = lift[:args.steps]
            full_lift = len(commands) == len(lift)
    elif args.commands is not None:
        commands = args.commands
    elif reference is not None:
        commands = reference["actions"]
    tracing = args.save is not None or reference is not None
    records = [snapshot(env, state)] if tracing else []
    steps = len(commands) if commands is not None else args.steps
    actions, outcomes, intervals = [], [], []
    first = sim.get_physics_step_count()
    before = env.realtime.counts() if env.realtime else None
    capture = args.physics_trace or (reference is not None and any(k.startswith("physics.") for k in reference))
    forces = args.trace_forces or (reference is not None and has_forces(reference))
    with physics_trace(env, capture, forces=forces) as samples:
        torch.cuda.synchronize()
        max_lag = 0.0
        start = time.perf_counter()
        for i in range(steps):
            tick = time.perf_counter()
            x = commands[i] if commands is not None else command(env.home, (i + 1) * env.control_dt)
            result = env.step(x)
            state = result.state
            if tracing:
                actions.append(x.copy())
                outcomes.append((result.success, result.terminated, result.truncated))
                records.append(snapshot(env, state, done=result.done))
            intervals.append(time.perf_counter() - tick)
            if args.pace:
                remaining = start + (i + 1) * env.control_dt - time.perf_counter()
                max_lag = max(max_lag, -remaining)
                if remaining > 0:
                    time.sleep(remaining)
            if result.done:
                break
        torch.cuda.synchronize()
        wall = time.perf_counter() - start
    count = sim.get_physics_step_count() - first
    simulated = count * sim.get_physics_dt()
    if count != 8 * len(intervals) or not np.isclose(simulated, len(intervals) / 30, rtol=0, atol=1e-8):
        raise RuntimeError(f"Unexpected simulation clock advance ({count} substeps, {simulated} seconds)")
    if full_lift and (len(intervals) != steps or not result.success):
        raise RuntimeError(f"Expected the scripted lift to succeed on tick {steps}, got {len(intervals)} ticks "
                           f"and success={result.success}")
    summary = dict(task=args.task, seed=args.seed, ticks=len(intervals), physics_steps=count,
                   simulated_s=simulated, wall_s=wall, realtime_factor=simulated / wall,
                   **tick_metrics(intervals, env.control_dt),
                   paced=args.pace, tracing=tracing, success=result.success, done=result.done)
    if args.pace:
        summary.update(max_lag_ms=1000 * max_lag, work_s=sum(intervals))
    if before is not None:
        summary["physx_backend"] = env.realtime.backend
        after = env.realtime.counts()
        summary.update(mesh=after.mesh - before.mesh, fused=after.fused - before.fused,
                       fallback=after.stock - before.stock, last_fallback=after.last_fallback)
        for field in ("graph_steps", "graph_iterations", "multi_partition_iterations"):
            summary[field] = getattr(after, field) - getattr(before, field)
        if (env.realtime.backend == "accelerated" and after.fused == before.fused
                and not summary["graph_steps"]):
            raise RuntimeError(f"No accelerated solver steps. GPU kernel counts were {after}")
    if tracing:
        actual = {name: np.stack([s[name] for s in records]) for name in records[0]}
        if capture and not samples:
            raise RuntimeError("No physics steps were captured")
        for key, series in samples.items():
            if len(series) != count:
                raise RuntimeError(f"Recorded {len(series)} of {count} steps for {key}")
            actual[key] = series
        summary["physics_trace"] = capture
        summary["force_trace"] = forces
        actual.update(actions=np.stack(actions), outcomes=np.asarray(outcomes, dtype=np.uint8))
        if not all(np.isfinite(v).all() for v in actual.values()):
            raise RuntimeError("Non-finite physics result")
        if args.save is not None:
            np.savez(args.save, task=args.task, seed=args.seed, **actual)
        if reference is not None:
            summary["differences"] = compare(actual, reference)
    return summary


def replay_settings(task, seed, reference):
    """Resolve the reset from a saved trace, with defaults for legacy files."""
    settings = {}
    for key, value, default in (("task", task, "lift_tube"), ("seed", seed, 0)):
        if key in reference:
            recorded = reference.pop(key).item()
            if value is not None and recorded != value:
                raise ValueError(f"Reference was recorded with --{key} {recorded}, received {value}")
            value = recorded
        settings[key] = default if value is None else value
    if settings["task"] not in TASKS:
        raise ValueError(f"Unknown reference task {settings['task']!r}")
    return settings["task"], settings["seed"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, help="default lift_tube or the reference task")
    parser.add_argument("--seed", type=int, help="default 0 or the reference seed")
    parser.add_argument("--steps", type=int, help="30 Hz control steps after reset (default 300, or the full scripted lift)")
    parser.add_argument("--save", type=Path, help="write an NPZ trajectory, including the settled initial state")
    parser.add_argument("--physics-trace", action="store_true",
                        help="also save all link and body poses and velocities at 240 Hz (adds readback overhead)")
    parser.add_argument("--trace-forces", action="store_true",
                        help="include link wrenches and contact sensor normal and friction forces at 240 Hz")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--reference", type=Path, help="replay all commands in an NPZ and check for exact equality")
    source.add_argument("--commands", type=Path, help="drive all joint targets saved by benchmark_vr")
    source.add_argument("--scripted", action="store_true", help="drive the recorded lift_tube input sequence (seed 0)")
    parser.add_argument("--pace", action="store_true", help="sleep until the next tick when ahead of schedule")
    parser.add_argument("--require-realtime", action="store_true",
                        help="require 1x sustained speed, or at most one tick of lag with --pace")
    args = parser.parse_args()
    reference = None
    source_file = args.reference or args.commands
    trace = {}
    if source_file:
        with np.load(source_file, allow_pickle=False) as data:
            trace = dict(data)
        actions = trace.get("actions")
        if (actions is None or actions.ndim != 2 or actions.shape[1] != 14 or not len(actions)
                or not np.isfinite(actions).all()):
            parser.error("Expected one or more finite 14-joint commands")
        if args.commands:
            args.commands = actions
        else:
            reference = trace
    try:
        args.task, args.seed = replay_settings(args.task, args.seed, trace)
    except ValueError as error:
        parser.error(str(error))
    if args.scripted and (args.task != "lift_tube" or args.seed != 0):
        parser.error("The scripted lift is for lift_tube seed 0")
    if args.trace_forces:
        args.physics_trace = True
    if args.physics_trace and not args.save:
        parser.error("--physics-trace requires --save. Replay detects 240 Hz traces automatically")
    if args.steps is None and not args.scripted:
        args.steps = 300
    if args.steps is not None and args.steps <= 0:
        parser.error("steps must be positive")
    env = EHSBenchEnv(args.task, cameras=False)
    status = 1
    try:
        summary = run(env, args, reference)
        print("EHSBench benchmark", json.dumps(summary, sort_keys=True), flush=True)
        # A paced run that sleeps until the final deadline always includes
        # some OS wake-up latency. Check the actual worst lag in this mode.
        slow = args.require_realtime and (
            summary["max_lag_ms"] > env.control_dt * 1000 if args.pace else summary["realtime_factor"] < 1.0
        )
        status = int(bool(summary.get("differences")) or slow)
    except BaseException:
        # Fast shutdown exits the process before Python can report a traceback.
        traceback.print_exc()
    finally:
        env.close(exit_code=status)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
