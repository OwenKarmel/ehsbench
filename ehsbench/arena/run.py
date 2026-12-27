"""Run an EHSBench task in Isaac Sim without a policy: build it, reset seeds, check the rig, save the cameras.

    python -m ehsbench.arena.run --task lift_tube --seeds 0 1 --out logs/run       # settle each seed, save images
    python -m ehsbench.arena.run --task open_tube --seeds 0 --check-ik             # IK model vs the simulated arms
    python -m ehsbench.arena.run --task lift_tube --seeds 0 --actions plan.npy     # replay joint targets (T x 14)

Writes ``<out>/<task>_seed<k>_<camera>.png`` and ``<out>/<task>.jsonl`` (one line per seed: layout, success,
the final object poses). EHSBench supplies scoring. MrRobo supplies policies and oracles.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np


def check_ik(env, arm: str) -> dict:
    """Move ``arm`` to a pre-grasp pose by ehsbench.kinematics' IK: the pinch point 5 cm back from the vessel's body
    along a hand leaned 35 degrees towards it. Compare where the simulated arm puts its pinch point (from its
    measured joints, and from the simulated gripper body)."""
    from scipy.spatial.transform import Rotation

    from .. import robot
    from .env import arm_slice

    ik = env.ik[arm]
    base = np.asarray(env.ik[arm].links[0].pos)
    point = np.asarray(env.layout.vessel_pos) + (0.0, 0.0, 0.065)
    yaw = math.atan2(point[1] - base[1], point[0] - base[0])
    rot = ik.grasp_rotation(yaw=yaw, tilt=math.radians(35.0))
    target = point - rot[:, 0] * 0.05
    q = ik.reach(target, rot, robot.READY)
    if q is None:
        return {"arm": arm, "reachable": False}
    action = env.targets.copy()
    start = action[arm_slice(arm)][:6].copy()
    steps = 90
    for k in range(1, steps + 1):
        action[arm_slice(arm)][:6] = start + (q - start) * k / steps
        env.step(action)
    for _ in range(30):
        env.step(action)
    state = env.state().arms[arm]
    art = env.arms[arm]
    body = art.find_bodies([env.drives["robot"]["tcp_site"]["body"]])[0][0]
    pose = art.data.body_link_pose_w
    pose = (pose.torch if hasattr(pose, "torch") else pose)[0, body].cpu().numpy()
    offset = np.asarray(env.drives["robot"]["tcp_site"]["pos"])
    sim_pinch = pose[:3] - env.origin + Rotation.from_quat(pose[3:7]).apply(offset)
    return {"arm": arm, "reachable": True, "target": target.round(4).tolist(),
            "fk_of_measured_q_error_mm": round(1000 * float(np.linalg.norm(state.pinch_pos - target)), 2),
            "sim_body_vs_fk_mm": round(1000 * float(np.linalg.norm(sim_pinch - state.pinch_pos)), 2),
            "joint_error_deg": np.degrees(np.abs(state.q - q)).round(2).tolist()}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--task", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--liquid", choices=("none", "clear", "colored"))
    parser.add_argument("--hold-s", type=float, default=1.0, help="seconds to hold the ready pose after reset")
    parser.add_argument("--actions", type=Path, help="joint targets to replay, a (T, 14) .npy")
    parser.add_argument("--check-ik", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("logs/ehsbench_run"))
    parser.add_argument("--no-cameras", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)

    from .env import EHSBenchEnv

    args.out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    env = EHSBenchEnv(args.task, liquid=args.liquid, cameras=not args.no_cameras, device=args.device)
    print(f"[ehsbench] built {args.task} in {time.time() - started:.0f} s", flush=True)
    try:
        for seed in args.seeds:
            started = time.time()
            env.reset(seed)
            result = None
            plan = np.load(args.actions) if args.actions else np.tile(env.targets, (int(args.hold_s * 30), 1))
            for action in plan:
                result = env.step(action)
                if result.done:
                    break
            record = {"task": args.task, "seed": seed, "layout": env.layout.to_json(),
                      "success": bool(result.success) if result else False, "sim_s": round(env.t, 2),
                      "wall_s": round(time.time() - started, 1)}
            record["scoring"] = env.scorer.score.as_dict()
            state = result.state if result else env.state()
            record["objects"] = {k: {"pos": v.pos.round(4).tolist(), "tilt_deg": round(v.tilt_deg(), 2)}
                                 for k, v in state.objects.items()}
            if args.check_ik:
                record["ik"] = [check_ik(env, arm) for arm in ("left", "right")]
            if not args.no_cameras:
                from PIL import Image

                for name, rgb in env.images().items():
                    Image.fromarray(rgb).save(args.out / f"{args.task}_seed{seed}_{name}.png")
            print(json.dumps(record), flush=True)
            with (args.out / f"{args.task}.jsonl").open("a") as log:
                log.write(json.dumps(record) + "\n")
    except BaseException:
        # Print before closing: closing Isaac Sim's app ends the process before Python would print the traceback.
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        env.close()
        return 1
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
