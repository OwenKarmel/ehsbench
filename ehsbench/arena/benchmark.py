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
from .contact_audit import CONTACT_CASES, SEAL_CASES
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
    """Compare dtype and bytes, reporting the first differing sample and peak numeric delta."""
    from .contact_audit import first_payload_difference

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
        if expected.dtype != values.dtype:
            errors.setdefault(name, {}).update(expected_dtype=expected.dtype.str, actual_dtype=values.dtype.str)
            continue
        first = first_payload_difference(expected, values)
        if first is None:
            continue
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
            if getattr(env, "contact_audit", False):
                fields[f"physics.{name}.pair_normal"] = partial(view.get_normal_contact_force_matrix, dt=dt)
                fields[f"physics.{name}.pair_friction"] = partial(view.get_friction_contact_force_matrix, dt=dt)
    return fields


def has_forces(fields):
    return any(k.startswith("physics.") and k.endswith(".wrenches") for k in fields)


def trace_buffer(buffers, key, raw, convert):
    """Reuse a flattened view only while it aliases the live PhysX buffer."""
    layout = (raw.ptr, getattr(raw, "shape", None), getattr(raw, "strides", None), getattr(raw, "dtype", None))
    previous = buffers.get(key)
    if previous is not None and previous[0] == layout:
        return previous[2]
    tensor = convert(raw)
    if previous is not None and (tensor.shape != previous[1] or tensor.dtype != previous[2].dtype):
        raise RuntimeError(f"Physics trace layout changed for {key}")
    flat = tensor.reshape(-1)
    # Flattening a strided matrix can allocate a private copy. The next
    # PhysX fetch updates the source in place, leaving that copy stale.
    if not hasattr(flat, "data_ptr") or flat.data_ptr() != raw.ptr:
        layout = None
    buffers[key] = layout, tensor.shape, flat
    return flat


@contextmanager
def physics_trace(env, enabled, *, forces=False, after_step=None):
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
        frame = torch.cat([trace_buffer(buffers, key, read(), wp.to_torch) for key, read in sources.items()])
        frames.append(frame.detach().cpu().numpy())
        if after_step:
            after_step()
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


def cross_reader():
    """Read the process-local inspection counts. Never include them in stock comparison fields."""
    import ctypes

    library = ctypes.CDLL(None)
    for version, width in ((4, 10), (3, 8), (2, 6)):
        read = getattr(library, f"ehsContactStatsV{version}", None)
        if read is not None:
            break
    else:
        raise RuntimeError("No compatible contact statistics entry point")
    read.argtypes = [ctypes.POINTER(ctypes.c_uint64)]
    read.restype = None
    data = (ctypes.c_uint64 * width)()

    def counts():
        read(data)
        return tuple(data)

    return counts


def _pace_multiplier(value: str) -> float:
    rate = float(value)
    if not np.isfinite(rate) or rate <= 0 or not np.isfinite((1 / 30) / rate):
        raise argparse.ArgumentTypeError("Use a positive finite pace rate")
    return rate


def pace_metrics(finished, period):
    """Compare actual completion times with an absolute, evenly spaced schedule."""
    late = np.maximum(0., np.asarray(finished) - period * np.arange(1, len(finished) + 1))
    return dict(period_ms=1000 * period, late_ticks=int(np.count_nonzero(late)),
                over_one_period=int(np.count_nonzero(late > period)),
                max_lag_ms=float(late.max() * 1000), p95_lag_ms=float(np.percentile(late, 95) * 1000),
                max_lag_tick=int(late.argmax()) + 1 if late.any() else None)


def deadline_breakdown(intervals, finished, period):
    """Partition actual misses by the time left when the command could first start."""
    work = np.asarray(intervals, dtype=float)
    finish = np.asarray(finished, dtype=float)
    costs = tick_metrics(work, period)
    if finish.shape != work.shape or not np.isfinite(finish).all():
        raise ValueError("Expected one finite completion time per command")
    scheduled = period * np.arange(len(work))
    earliest = np.maximum(scheduled, np.r_[0., finish[:-1]])
    gaps = finish - work - earliest
    if np.any(gaps < -1e-9):
        raise ValueError("Command starts before its scheduled time or the preceding finish")
    deadlines = period * np.arange(1, len(work) + 1)
    late = finish > deadlines
    # Count each miss once. The current command takes precedence. If it
    # fits a full period, test it against the time left after the last
    # command. Any remaining misses also needed a delay before starting.
    slow = late & (work > period)
    carried = late & ~slow & (earliest - scheduled > period - work)
    delayed = late & ~(slow | carried)
    return dict(work_over_period=int(slow.sum()), carried_delay=int(carried.sum()),
                delayed_start=int(delayed.sum()), max_start_gap_ms=max(0., float(gaps.max()) * 1000),
                work_only_peak_ms=costs["max_backlog_ms"])


def rate_check(intervals, steps, control_dt, wall, target):
    """Check throughput, tail latency and accumulated delay on the same run."""
    period = control_dt / target
    metrics = dict(rate=target, budget_ms=1000 * period, **tick_metrics(intervals, period))
    passed = (len(intervals) == steps and steps * period >= wall
              and metrics["p95_ms"] <= metrics["budget_ms"]
              and metrics["max_backlog_ms"] <= metrics["budget_ms"])
    return metrics, passed


def run(env, args, reference=None, *, initial_state=None) -> dict:
    import torch

    sim = env.env.unwrapped.sim
    # Ordered replays can supply the state from the reset they just traced.
    state = env.reset(args.seed) if initial_state is None else initial_state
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
    audit = getattr(env, "contact_audit", False)
    read = cross_reader() if audit and env.realtime and env.realtime.backend == "accelerated" else None
    stats_path = getattr(args, "save_contact_stats", None)
    if stats_path and not read:
        raise RuntimeError("--save-contact-stats needs the accelerated solver and contact audit")
    crossings, limits = [], []
    pose_checks = getattr(env.realtime, "seal_pose_checks", 0)
    # Keep older recordings comparable. The tight model updates the
    # configured torque immediately before each sim.step call.
    record_seal = (audit and getattr(env, "seal", None) is not None and
                   (reference is None or "physics.seal.limit_Nm" in reference))
    previous_counts = read() if read else None

    def record_counts():
        nonlocal previous_counts
        if record_seal:
            limits.append(env.seal.torque)
        if not read:
            return
        current = read()
        crossings.append([a - b for a, b in zip(current, previous_counts)])
        previous_counts = current

    with physics_trace(env, capture, forces=forces, after_step=record_counts if read or record_seal else None) as samples:
        torch.cuda.synchronize()
        rate = getattr(args, "pace_rate", None)
        paced = args.pace or rate is not None
        period = env.control_dt / (rate if rate is not None else 1.)
        completions = []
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
            finish = time.perf_counter()
            intervals.append(finish - tick)
            if paced:
                # Keep the original deadlines after a late wake-up. Never
                # drop a command or skip one of its eight physics steps.
                completions.append(finish - start)
                remaining = (i + 1) * period - completions[-1]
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
                   paced=paced, tracing=tracing, success=result.success, done=result.done)
    if getattr(result, "scoring", None) is not None:
        summary["scoring"] = result.scoring.as_dict()
    if getattr(args, "report_ticks", False):
        # Serialise only after the timed interval and the final GPU sync.
        summary["tick_s"] = intervals
        if commands is not None:
            from .contact_audit import payload_hash

            summary["command_sha256"] = payload_hash(
                dict(task=args.task, seed=args.seed, actions=commands[:len(intervals)]))
    target = getattr(args, "target_rate", None)
    if target is not None:
        summary["target"], summary["target_pass"] = rate_check(intervals, steps, env.control_dt, wall, target)
    if read:
        from .contact_audit import inspection_totals

        checks = np.asarray(crossings)
        summary.update(inspection_totals(checks, count))
    if paced:
        summary.update(pace_rate=rate if rate is not None else 1., work_s=sum(intervals),
                       **pace_metrics(completions, period))
        if getattr(args, "report_ticks", False):
            summary["completion_s"] = completions
            summary["deadlines"] = deadline_breakdown(intervals, completions, period)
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
        if record_seal:
            samples["physics.seal.limit_Nm"] = np.asarray(limits, dtype=np.float64)
            if read:
                verified = getattr(env.realtime, "seal_pose_checks", 0) - pose_checks
                if verified and verified != count:
                    raise RuntimeError(f"Verified {verified} of {count} batched seal readings")
                summary["seal_pose_checks"] = verified
        for key, series in samples.items():
            if len(series) != count:
                raise RuntimeError(f"Recorded {len(series)} of {count} steps for {key}")
            actual[key] = series
        summary["physics_trace"] = capture
        summary["force_trace"] = forces
        actual.update(actions=np.stack(actions), outcomes=np.asarray(outcomes, dtype=np.uint8))
        if not all(np.isfinite(v).all() for v in actual.values()):
            raise RuntimeError("Non-finite physics result")
        if audit:
            from .contact_audit import coverage
            summary["contacts"] = coverage(samples, checks[:, 1] if read else None,
                                           checks[:, 3] if read and record_seal else None)
        if args.save is not None:
            np.savez(args.save, task=args.task, seed=args.seed, **actual)
        if stats_path:
            from .contact_audit import save_inspections

            save_inspections(stats_path, checks, dict(task=args.task, seed=args.seed, **actual))
        if reference is not None:
            summary["differences"] = compare(actual, reference)
    final_path = getattr(args, "save_final_state", None)
    if final_path is not None:
        from .contact_audit import payload_hash

        # Timing, including the final synchronization, and all solver counts
        # are complete. Use the same episode-boundary convention as a trace.
        last = records[-1] if tracing else snapshot(env, state, done=result.done)
        if not all(np.isfinite(v).all() for v in last.values()):
            raise RuntimeError("Non-finite final state")
        final = dict(task=args.task, seed=args.seed, ticks=len(intervals), **last)
        final["outcomes"] = np.array([result.success, result.terminated, result.truncated], dtype=np.uint8)
        with final_path.open("xb") as output:
            np.savez(output, **final)
        summary["final_state_sha256"] = payload_hash(final)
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
    parser.add_argument("--audit-contacts", action="store_true",
                        help="include arm-to-arm and jaw-to-object pair forces at 240 Hz")
    parser.add_argument("--save-final-state", type=Path,
                        help="write the last control snapshot after timing to a new, separate NPZ")
    parser.add_argument("--save-contact-stats", type=Path,
                        help="write accelerated substep decisions to a separate NPZ alongside --save")
    parser.add_argument("--report-ticks", action="store_true",
                        help="include each unrounded command duration in seconds in the final JSON")
    parser.add_argument("--target-rate", type=float,
                        help="require full unpaced run, target average, p95 within budget and at most one tick backlog")
    parser.add_argument("--require-contact", choices=CONTACT_CASES + SEAL_CASES,
                        help="require the selected simultaneous loads and motion for the replay")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--reference", type=Path, help="replay all commands in an NPZ and check for exact equality")
    source.add_argument("--commands", type=Path, help="drive all joint targets saved by benchmark_vr")
    source.add_argument("--scripted", action="store_true", help="drive the recorded lift_tube input sequence (seed 0)")
    parser.add_argument("--pace", action="store_true", help="pace the control loop at real time")
    parser.add_argument("--pace-rate", type=_pace_multiplier,
                        help="pace at this multiple of real time and measure actual deadline misses")
    parser.add_argument("--require-realtime", action="store_true",
                        help="require 1x sustained speed or, when paced, at most one requested period of lag")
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
    if args.require_contact in SEAL_CASES and not TASKS[args.task].seal_torque_nm:
        parser.error("This contact condition requires a tight-cap task")
    trajectory = None
    if args.save:
        trajectory = args.save if str(args.save).endswith(".npz") else Path(str(args.save) + ".npz")
        if source_file and trajectory.exists() and trajectory.samefile(source_file):
            parser.error("Use a different file for the input and the recorded trajectory")
    if args.save_final_state:
        path = args.save_final_state
        if path.suffix != ".npz" or path.exists():
            parser.error("--save-final-state needs a new .npz output")
        if args.save_contact_stats and path.resolve() == args.save_contact_stats.resolve():
            parser.error("Use separate files for the final state and solver statistics")
        if trajectory and path.resolve() == trajectory.resolve():
            parser.error("Use separate files for the final state and full trajectory")
    if args.save_contact_stats:
        stats = args.save_contact_stats
        if trajectory is None or stats.suffix != ".npz":
            parser.error("--save-contact-stats needs a separate .npz output and --save")
        for path in (trajectory, source_file):
            if path and (path.resolve() == stats.resolve() or
                         (path.exists() and stats.exists() and path.samefile(stats))):
                parser.error("Use a separate file for solver statistics")
    if args.require_contact or args.save_contact_stats:
        args.audit_contacts = True
    if reference is not None and any(k.startswith("physics.cross_") for k in reference):
        args.audit_contacts = True
    if args.audit_contacts:
        if reference is None:
            args.trace_forces = True
        elif not any(k.startswith("physics.cross_") for k in reference):
            parser.error("Use a reference recorded with --audit-contacts")
    if args.pace_rate is not None:
        args.pace = True
    if args.target_rate is not None and (not np.isfinite(args.target_rate) or args.target_rate <= 0 or
                                         args.pace or args.save or reference is not None or args.require_realtime):
        parser.error("--target-rate needs a positive finite factor and unpaced, untraced timing")
    if args.trace_forces:
        args.physics_trace = True
    if args.physics_trace and not args.save:
        parser.error("--physics-trace requires --save. Replay detects 240 Hz traces automatically")
    if args.steps is None and not args.scripted:
        args.steps = 300
    if args.steps is not None and args.steps <= 0:
        parser.error("steps must be positive")
    env = EHSBenchEnv(args.task, cameras=False, contact_audit=args.audit_contacts)
    status = 1
    try:
        summary = run(env, args, reference)
        print("EHSBench benchmark", json.dumps(summary, sort_keys=True), flush=True)
        # A paced run that sleeps until the final deadline always includes
        # some OS wake-up latency. Check the actual worst lag in this mode.
        slow = args.require_realtime and (
            summary["max_lag_ms"] > summary["period_ms"] if args.pace else summary["realtime_factor"] < 1.0
        )
        missing = False
        if args.require_contact:
            from .contact_audit import covered
            missing = not covered(summary["contacts"], args.require_contact,
                                  summary.get("physx_backend") == "accelerated")
        status = int(bool(summary.get("differences")) or slow or missing or not summary.get("target_pass", True))
    except BaseException:
        # Fast shutdown exits the process before Python can report a traceback.
        traceback.print_exc()
    finally:
        env.close(exit_code=status)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
