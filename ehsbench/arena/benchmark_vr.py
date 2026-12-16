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
from ..vr_follower import DEFAULT_POLICY, make_backend_class


def measure(backend, args):
    from PIL import Image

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
    last_frames = {}
    actions, elapsed, frame_age, send_times, positions = [], [], [], [], []
    max_lag = 0.0
    for tick in range(max_steps):
        begin = time.perf_counter()
        backend.demo_step()
        state = backend.scene_state()
        frames = backend.frames()
        if frames:
            if set(frames) != set(backend.cameras):
                raise RuntimeError(f"Incomplete camera set {list(frames)}")
            last_frames = frames
            frame_age.append(worker.last_age_ms)
            send_times.append(time.perf_counter() - started)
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
    count = sim.get_physics_step_count() - first
    if count != 8 * len(actions):
        raise RuntimeError(f"Expected {8 * len(actions)} physics steps, observed {count}")
    simulated = count * sim.get_physics_dt()
    ticks = np.array(elapsed)
    report = dict(task=backend.task, seed=args.seed, success=backend._won, done=backend._ended,
                  setup_s=plan - start, plan_s=started - plan, stage_bytes=len(payload),
                  ticks=len(actions), physics_steps=count, wall_s=wall, simulated_s=simulated,
                  realtime_factor=simulated / wall, work_factor=simulated / float(ticks.sum()),
                  mean_ms=float(ticks.mean() * 1000), p95_ms=float(np.percentile(ticks, 95) * 1000),
                  max_ms=float(ticks.max() * 1000), over_budget=int((ticks > backend.control_dt).sum()),
                  max_lag_ms=max_lag * 1000 if args.pace else None, renderer=backend.renderer,
                  cameras=backend.cameras, paced=args.pace, last_phase=getattr(backend.policy, "phase", ""),
                  native_ik=all(model._native is not None for model in backend.env.ik.values()))
    if before is not None:
        report["physx_backend"] = backend.env.realtime.backend
        after = backend.env.realtime.counts()
        report.update({k: getattr(after, k) - getattr(before, k) for k in
                       ("mesh", "fused", "stock", "graph_steps", "multi_partition_iterations")})
        report["last_fallback"] = after.last_fallback
    if args.save_commands:
        np.savez(args.save_commands, task=backend.task, seed=args.seed, actions=actions)
    if args.save_timing:
        np.savez(args.save_timing, tick_s=ticks, vessel=positions, frame_s=send_times, age_ms=frame_age)
    if worker:
        if not last_frames:
            raise RuntimeError("The policy finished without any camera frames")
        for name, jpeg in last_frames.items():
            with Image.open(io.BytesIO(jpeg)) as frame:
                frame.load()
                if frame.size != rig.C270_RESOLUTION or frame.format != "JPEG":
                    raise RuntimeError(f"Unexpected camera format for {name}")
                if np.std(np.asarray(frame)) < 1:
                    raise RuntimeError(f"Blank camera image for {name}")
        # The first snapshot cannot be requested until the first step.
        # The last one may still be rendering when the episode terminates.
        due = int(wall / backend.camera_period)
        report.update(viewer=getattr(worker, "device", "Isaac Sim"), sets=len(frame_age),
                      requested_hz=1 / backend.camera_period, missed_sets=max(0, due - len(frame_age) - 1),
                      submitted=worker.submitted, camera_hz=len(frame_age) / wall,
                      p95_age_ms=float(np.percentile(frame_age, 95)), max_age_ms=max(frame_age))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, default="lift_tube")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--policy", default=DEFAULT_POLICY)
    parser.add_argument("--cameras", nargs="*", choices=rig.CAMERAS, default=rig.CAMERAS)
    parser.add_argument("--renderer", choices=("isaac", "stage"), default="stage")
    parser.add_argument("--render-device", help="EGL index, GPU UUID or PCI address for stage rendering.")
    parser.add_argument("--camera-hz", type=float, default=8.0)
    parser.add_argument("--pace", action="store_true")
    parser.add_argument("--require-realtime", action="store_true",
                        help="Require the control and camera rates. Allow one tick of lag in paced mode.")
    parser.add_argument("--save-commands", type=Path)
    parser.add_argument("--save-timing", type=Path)
    args = parser.parse_args()
    backend = make_backend_class()(args.task, "both", policy=args.policy, cameras=args.cameras,
                                   camera_hz=args.camera_hz, renderer=args.renderer,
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
