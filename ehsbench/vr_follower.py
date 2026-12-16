"""EHSBench as a vr-leader-bench follower: teleoperate one of the two B601-RS arms from the Quest.

vr-leader-bench's leader (``--robot b601rs``) publishes one arm's joints (joint1..joint6, gripper) as
``sensor_msgs/JointState``; this follower moves the chosen arm of the EHSBench scene to them, holds the other arm
at its home pose, publishes the arm's joints and the rig's cameras back, and runs the episodes (start, finish,
discard) with the task's own success term. Run it with Arena's Python, after sourcing a ROS 2 that matches it, with
vr-leader-bench on PYTHONPATH:

    PYTHONPATH=<vr-leader-bench> python -m ehsbench.vr_follower --task lift_tube --arm right
    python -m vr_leader_bench.ros.leader --robot b601rs \
        --camera /follower/top/image_raw/compressed --camera /follower/right_wrist/image_raw/compressed \
        --camera /follower/side/image_raw/compressed       # in a plain ROS 2 environment

(tools/launch_vr.sh starts both.) A seed picks the layout (tasks.sample_layout); episodes count up from --seed.
"""

from __future__ import annotations

import argparse
import io
import sys
import time
from pathlib import Path

import numpy as np

from . import rig, robot
from .tasks import TASKS, lifted, success

WIRE_JOINTS = robot.ARM_JOINTS + ("gripper",)


def encode_frames(images, quality):
    """Use the shared codec when available, preserving standalone Pillow support."""
    try:
        from isaac_camera_streams import stream
    except ModuleNotFoundError as exc:
        if exc.name != "isaac_camera_streams":
            raise
    else:
        return stream.encode(images, quality)

    from PIL import Image

    out = {}
    for name, rgb in images.items():
        buffer = io.BytesIO()
        Image.fromarray(np.ascontiguousarray(rgb)).save(buffer, format="JPEG", quality=quality)
        out[name] = buffer.getvalue()
    return out


def make_backend_class():
    """The follower Backend (built here so that importing this module does not need vr_leader_bench)."""
    from vr_leader_bench.ros.follower import Backend

    class _Backend(Backend):
        joint_names = WIRE_JOINTS

        def __init__(self, task: str, arm: str, *, liquid=None, headless=True, cameras=rig.CAMERAS, camera_hz=8.0,
                     jpeg_quality=80):
            from .arena.env import EHSBenchEnv, arm_slice

            self.spec = TASKS[task]
            self.arm = arm
            self.slice = arm_slice(arm)
            self.cameras = tuple(cameras)
            self.camera_period = 1.0 / camera_hz if camera_hz > 0 else float("inf")
            self.jpeg_quality = jpeg_quality
            self.env = EHSBenchEnv(task, liquid=liquid, headless=headless, cameras=bool(self.cameras))
            self.control_dt = self.env.control_dt
            self.time_limit = self.spec.episode_length_s
            self._t = 0.0
            self._won = False
            self._ended = False      # the env's episode is over: it must be reset before it can step again
            self._next_frame = 0.0
            self._action = self.env.home.copy()
            self._state = None

        def reset(self, seed: int) -> str:
            self._state = self.env.reset(seed)
            self._action = self.env.home.copy()
            self._won = self._ended = False
            self._next_frame = 0.0
            return self.spec.instruction

        def _arm_joints(self, action: np.ndarray) -> np.ndarray:
            return np.asarray(action[self.slice], float).copy()

        def joint_positions(self) -> np.ndarray:
            arm = self._state.arms[self.arm]
            return np.append(arm.q, arm.gripper)

        def joint_targets(self) -> np.ndarray:
            return self._arm_joints(self._action)

        def step(self, targets: np.ndarray) -> None:
            self._t += self.control_dt
            if self._ended:   # keep the clock running so the node's success settling and time limit still work
                return
            self._action[self.slice] = targets
            result = self.env.step(self._action)
            self._state = result.state
            if result.done:
                self._ended = True
                self._won = result.success

        def sim_time(self) -> float:
            return self._t

        def check(self) -> bool:
            return self._won or success(self._state, self.env.layout, self.spec)

        def hint(self) -> list[str]:
            if self._ended and not self._won:
                return [self.spec.instruction, "Time limit reached: hold B/Y to finish, or the stick to discard"]
            lines = [self.spec.instruction]
            if lifted(self._state, self.env.layout):
                lines.append("Lifted")
            return lines

        def frames(self) -> dict[str, bytes]:
            if not self.cameras or time.perf_counter() < self._next_frame:
                return {}
            self._next_frame = time.perf_counter() + self.camera_period
            return encode_frames(self.env.images(self.cameras), self.jpeg_quality)

        def close(self) -> None:
            self.env.close()

    return _Backend


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=sorted(TASKS), default="lift_tube")
    parser.add_argument("--arm", choices=rig.ARMS, default="right", help="The arm the leader drives; the other holds home.")
    parser.add_argument("--liquid", choices=("none", "clear", "colored"), help="Override the task's liquid.")
    parser.add_argument("--camera-hz", type=float, default=8.0, help="Camera frames per second sent to the headset.")
    parser.add_argument("--cameras", nargs="*", default=list(rig.CAMERAS), choices=rig.CAMERAS,
                        help="Cameras to render and publish (none: --cameras with no names).")
    parser.add_argument("--window", action="store_true", help="Open the Isaac Sim window instead of running headless.")
    from vr_leader_bench.ros.follower import add_follower_args, run_follower

    add_follower_args(parser, record_default=False)
    args = parser.parse_args(argv)
    args.record = False
    args.node_name = f"ehsbench_{args.task}_follower"
    backend = make_backend_class()(args.task, args.arm, liquid=args.liquid, headless=not args.window,
                                   cameras=args.cameras, camera_hz=args.camera_hz)
    return run_follower(backend, args, f"EHSBench {args.task}, {args.arm} arm")


if __name__ == "__main__":
    sys.exit(main())
