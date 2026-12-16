"""Operate the simulated arms with the live policy and measure the VR follower.

The timed region includes policy decisions, full simulation, stage poses and
the four camera feeds. Report setup and planning separately. For ROS delivery
and headset timing run the leader and follower together.
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import time
import traceback

import numpy as np

from .. import rig
from ..tasks import TASKS
from ..vr_follower import DEFAULT_POLICY, add_camera_args, check_camera_args, make_backend_class
from .timing import tick_metrics


def check_images(snapshots):
    """Decode after timing, while the original JPEG bytes are still available."""
    from PIL import Image

    changes = {name: 0 for name in snapshots[0]}
    previous = {}
    for index, snapshot in enumerate(snapshots):
        if snapshot.keys() != changes.keys():
            raise ValueError(f"Incomplete camera set at frame {index}")
        for name, jpeg in snapshot.items():
            with Image.open(io.BytesIO(jpeg)) as frame:
                if frame.size != rig.C270_RESOLUTION or frame.format != "JPEG":
                    raise ValueError(f"Unexpected format for {name} at frame {index}")
                if np.std(np.asarray(frame.convert("L").resize((64, 48)))) < 1:
                    raise ValueError(f"Blank camera image for {name} at frame {index}")
                # A metadata-only change must never count as a camera moving.
                pixels = frame.tobytes()
            if name in previous and previous[name] != pixels:
                changes[name] += 1
            previous[name] = pixels
    return changes


def check_actions(path, task, seed, actions):
    """Verify the live policy did not change its decisions. Never supply recorded inputs."""
    with np.load(path, allow_pickle=False) as data:
        if data["task"].item() != task or data["seed"].item() != seed:
            raise ValueError("Reference task or seed mismatch")
        expected = data["actions"]
    actual = np.asarray(actions)
    if expected.shape != actual.shape:
        raise ValueError(f"Expected actions of shape {expected.shape}, got {actual.shape}")
    if not np.isfinite(actual).all():
        raise ValueError("Non-finite commands")
    if not np.array_equal(actual, expected):
        tick, channel = np.argwhere(actual != expected)[0]
        raise ValueError(f"First command difference at tick {tick} channel {channel}")


def profile_camera_worker(worker, poses, limit):
    """Time the already warm renderer after the live run, with physics idle.

    Use different poses from across the real trajectory. No input is held
    pending while the worker is busy. This includes process communication,
    camera transforms, GPU rendering, readback and JPEG encoding.
    """
    distinct = {}
    for pose in poses:
        distinct.setdefault(tuple(tuple(row) for row in pose.values()), pose)
    trajectory = list(distinct.values())
    indices = np.linspace(0, len(trajectory) - 1, min(len(trajectory), limit), dtype=int)
    if len(indices) < 2:
        raise ValueError("A renderer profile needs at least two different poses")
    worker.set_sink(None)
    frames, times = [], []
    start = time.perf_counter()
    for i in indices:
        worker.submit(trajectory[i])
        worker.drain(timeout=30)
        images = worker.take()
        if not images:
            raise RuntimeError("No completed camera set for this pose")
        frames.append(images)
        times.append(time.perf_counter())
    intervals = np.diff([start, *times]) * 1000
    changes = check_images(frames)
    if not any(changes.values()):
        raise RuntimeError("The renderer returned unchanged pixels for the whole trajectory")
    return dict(sets=len(indices), sets_per_second=len(indices) / (times[-1] - start),
                median_ms=float(np.median(intervals)), p95_ms=float(np.percentile(intervals, 95)),
                max_ms=float(intervals.max()), frame_changes=changes)


def measure(backend, args):
    start = time.perf_counter()
    payload = backend.scene()
    backend.reset(args.seed)
    plan = time.perf_counter()
    backend.start_demo()
    if backend.policy is None:
        raise RuntimeError(backend._policy_error)
    started = time.perf_counter()
    sim = backend.env.env.unwrapped.sim
    first = sim.get_physics_step_count()
    worker = backend._worker
    before = backend.env.realtime.counts() if backend.env.realtime else None
    max_steps = int(backend.time_limit / backend.control_dt)
    snapshots, profile_poses = [], []
    last_frames = {}
    actions, elapsed, frame_age, send_times, positions = [], [], [], [], []
    ready_ms, wait_ms, sequences = [], [], []

    def receive(frames, sequence, captured_ns, ready_ns):
        nonlocal last_frames
        if set(frames) != set(backend.cameras):
            raise RuntimeError(f"Incomplete camera set {list(frames)}")
        if sequences and sequence <= sequences[-1]:
            raise RuntimeError(f"Repeated or stale camera set {sequence}")
        sequences.append(sequence)
        last_frames = frames
        if args.check_frames:
            snapshots.append(frames)
        frame_age.append(worker.last_age_ms)
        ready_ms.append(worker.last_ready_ms)
        wait_ms.append(worker.last_wait_ms)
        send_times.append(time.perf_counter() - started)

    if worker:
        backend.set_frame_sink(receive)
    max_lag = 0.0
    for tick in range(max_steps):
        begin = time.perf_counter()
        backend.demo_step()
        state = backend.scene_state()
        backend.frames()
        if args.profile_cameras:
            profile_poses.append(state["bodies"])
        actions.append(backend._action.copy())
        positions.append(state["bodies"]["vessel"][:3])
        now = time.perf_counter()
        elapsed.append(now - begin)
        if args.pace:
            remaining = started + (tick + 1) * backend.control_dt - now
            max_lag = max(max_lag, -remaining)
            if remaining > 0:
                time.sleep(remaining)
        if backend.demo_done():
            break
    wall = time.perf_counter() - started
    if worker:
        worker.drain()
    count = sim.get_physics_step_count() - first
    if count != 8 * len(actions):
        raise RuntimeError(f"Expected {8 * len(actions)} physics steps, observed {count}")
    simulated = count * sim.get_physics_dt()
    ticks = np.array(elapsed)
    report = dict(task=backend.task, seed=args.seed, success=backend._won, done=backend._ended,
                  setup_s=plan - start, plan_s=started - plan, stage_bytes=len(payload),
                  ticks=len(actions), physics_steps=count, wall_s=wall, simulated_s=simulated,
                  realtime_factor=simulated / wall, work_factor=simulated / float(ticks.sum()),
                  **tick_metrics(ticks, backend.control_dt),
                  max_lag_ms=max_lag * 1000 if args.pace else None, renderer=backend.renderer,
                  cameras=backend.cameras, paced=args.pace, last_phase=getattr(backend.policy, "phase", ""),
                  native_ik=all(model._native is not None for model in backend.env.ik.values()))
    if before is not None:
        report["physx_backend"] = backend.env.realtime.backend
        after = backend.env.realtime.counts()
        report.update({k: getattr(after, k) - getattr(before, k) for k in
                       ("mesh", "fused", "stock", "graph_steps", "multi_partition_iterations")})
        report["last_fallback"] = after.last_fallback
    if args.reference_commands:
        check_actions(args.reference_commands, backend.task, args.seed, actions)
        report["commands_equal"] = True
    if args.save_commands:
        np.savez(args.save_commands, task=backend.task, seed=args.seed, actions=actions)
    if args.save_timing:
        np.savez(args.save_timing, tick_s=ticks, vessel=positions, frame_s=send_times, age_ms=frame_age,
                 ready_ms=ready_ms, wait_ms=wait_ms, sequence=sequences)
    if worker:
        if not last_frames:
            raise RuntimeError("The policy finished without any camera frames")
        changes = check_images(snapshots or [last_frames])
        report["frames_checked"] = (len(snapshots) or 1) * len(last_frames)
        if args.check_frames:
            report["frame_changes"] = changes
            if len(snapshots) > 1 and not any(changes.values()):
                raise RuntimeError("All camera feeds stayed constant throughout the policy")
        # Include any final render time in the camera denominator, and
        # account for a slow final render independently of the physics loop.
        camera_wall = max(wall, send_times[-1])
        gaps = np.diff([0., *send_times, camera_wall]) * 1000
        report.update(first_frame_ms=send_times[0] * 1000, max_gap_ms=float(gaps.max()),
                      p95_gap_ms=float(np.percentile(gaps, 95)),
                      p95_ready_ms=float(np.percentile(ready_ms, 95)), p95_wait_ms=float(np.percentile(wait_ms, 95)))
        due = len(actions) if backend.camera_period <= backend.control_dt else int(wall / backend.camera_period)
        report.update(viewer=getattr(worker, "device", "Isaac Sim"), sets=len(frame_age),
                      requested_hz=1 / backend.camera_period, jpeg_quality=backend.jpeg_quality,
                      missed_sets=max(0, max(worker.submitted, due) - len(frame_age)),
                      submitted=worker.submitted, camera_hz=len(frame_age) / camera_wall,
                      camera_tail_ms=(camera_wall - wall) * 1000,
                      p95_age_ms=float(np.percentile(frame_age, 95)), max_age_ms=max(frame_age))
        # Profile only after all counters, timings and validation values have
        # been finalized. These renders are never counted as live exposures.
        if args.profile_cameras:
            report["offline_renderer"] = profile_camera_worker(worker, profile_poses, args.profile_cameras)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, default="lift_tube")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--policy", default=DEFAULT_POLICY)
    add_camera_args(parser)
    parser.add_argument("--pace", action="store_true")
    parser.add_argument("--require-realtime", action="store_true",
                        help="Require the control and camera rates. Allow one tick of lag in paced mode.")
    parser.add_argument("--check-frames", action="store_true",
                        help="Keep all delivered JPEGs in memory, decode and check them after timing")
    parser.add_argument("--profile-cameras", type=int, default=0, metavar="COUNT",
                        help="After the live test, measure independent renderer throughput on distinct saved poses.")
    parser.add_argument("--reference-commands", type=Path,
                        help="Require the live policy to issue exactly the saved commands")
    parser.add_argument("--save-commands", type=Path)
    parser.add_argument("--save-timing", type=Path)
    args = parser.parse_args()
    if args.reference_commands and args.save_commands and args.reference_commands.resolve() == args.save_commands.resolve():
        parser.error("Use a separate file for the new commands")
    check_camera_args(parser, args)
    if args.profile_cameras and (args.profile_cameras < 2 or args.renderer == "isaac"):
        parser.error("--profile-cameras requires at least two poses and an independent renderer")
    if (args.check_frames or args.profile_cameras) and (not args.cameras or not args.camera_hz):
        parser.error("Frame checks require cameras")
    backend = make_backend_class()(args.task, "both", policy=args.policy, cameras=args.cameras,
                                   camera_hz=args.camera_hz, jpeg_quality=args.jpeg_quality, renderer=args.renderer,
                                   render_device=args.render_device)
    status = 1
    try:
        report = measure(backend, args)
        print("EHSBench VR", json.dumps(report, sort_keys=True), flush=True)
        slow = report["max_lag_ms"] > 1000 * backend.control_dt if args.pace else report["realtime_factor"] < 1
        status = int(not report["success"] or (args.require_realtime and (slow or report.get("missed_sets", 0) > 0)))
    except BaseException:
        traceback.print_exc()
    finally:
        backend._close_cameras()
        backend.env.close(exit_code=status)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
