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

The bench's menu switches the task (the scene is rebuilt in the running Isaac Sim: a minute or two) and the mode:
teleoperate, or watch a scripted policy (``--policy``; default MrRobo's EHSBench oracle, ehsbench.vr_oracle) drive both
arms, episode after episode. While it plays the headset is a spectator, flying freely through Isaac Sim's own scene:
the follower sends the stage's visible geometry once per task (/follower/scene, ehsbench.isaac_scene) and every
body's pose from the physics each step (/follower/scene_state).

The default policy is MrRobo's EHSBench oracle (ehsbench.vr_oracle wraps it; MrRobo and inspect-robots must be on
the path). The policy contract: ``make_policy(env)`` with the built EHSBenchEnv returns an object with ``reset(state)`` (called
after env.reset(seed)), ``act(state)`` -> the 14 absolute joint targets of EHSBenchEnv.step, ``done`` (the script has
finished) and ``phase`` (what it is doing, shown on the status board).
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import io
import math
import sys
import time

import numpy as np

from . import geometry, rig, robot
from .tasks import TASKS, cap_relative, lifted, success

DEFAULT_POLICY = "ehsbench.vr_oracle:make_policy"   # MrRobo's EHSBench oracle

WIRE_JOINTS = robot.ARM_JOINTS + ("gripper",)


def make_backend_class():
    """The follower Backend (built here so that importing this module does not need vr_leader_bench)."""
    from vr_leader_bench.ros.follower import Backend

    class _Backend(Backend):
        joint_names = WIRE_JOINTS
        tasks = tuple((spec.id, f"{spec.capability.replace('_', ' ')} {spec.variant}".capitalize())
                      for spec in TASKS.values())

        def __init__(self, task: str, arm: str, *, liquid=None, headless=True, cameras=rig.CAMERAS, camera_hz=8.0,
                     jpeg_quality=80, policy: str = DEFAULT_POLICY):
            from .arena.env import arm_slice

            self.arm = arm
            self.slice = arm_slice(arm)
            self.cameras = tuple(cameras)
            self.camera_period = 1.0 / camera_hz if camera_hz > 0 else float("inf")
            self.jpeg_quality = jpeg_quality
            self.liquid, self.headless = liquid, headless
            self.policy_name = policy
            self.policy = None
            self._policy_error = None
            self.env = None
            self._build(task)
            self._t = 0.0
            self._won = False
            self._ended = False      # the env's episode is over: it must be reset before it can step again
            self._next_frame = 0.0
            self._action = self.env.home.copy()
            self._state = None
            self._demo = False

        def _build(self, task: str) -> None:
            """Build ``task``'s scene; a running Isaac Sim (from an earlier task) is reused, its old scene closed."""
            from .arena.env import EHSBenchEnv

            app = None
            if self.env is not None:
                app = self.env.app
                self.env.env.close()   # the Arena env only; EHSBenchEnv.close would also close the app
                self.env = None
            self.spec = TASKS[task]
            self.task = task
            self.env = EHSBenchEnv(task, liquid=self.liquid, headless=self.headless, cameras=bool(self.cameras), app=app)
            self.control_dt = self.env.control_dt
            self.time_limit = self.spec.episode_length_s
            self._cap_yaw = None  # reset establishes the seated orientation for opening tasks
            self.policy = None   # made for the env it drives
            self._stage = None   # Isaac's own scene for the spectator view, read from the new stage on first use

        def select_task(self, task: str) -> None:
            self._build(task)
            self._action = self.env.home.copy()

        # --- the scripted policy ---------------------------------------------------------------------------

        @property
        def has_demo(self) -> bool:
            module = self.policy_name.partition(":")[0]
            try:
                if importlib.util.find_spec(module) is None:
                    return False
            except (ImportError, ValueError):
                return False
            available = getattr(importlib.import_module(module), "available", None)
            return bool(available()) if callable(available) else True

        def _make_policy(self):
            module, _, factory = self.policy_name.partition(":")
            return getattr(importlib.import_module(module), factory or "make_policy")(self.env)

        def start_demo(self) -> None:
            self._demo = True
            try:
                if self.policy is None:
                    self.policy = self._make_policy()
                self.policy.reset(self._state)
                self._policy_error = None
            except Exception as error:  # noqa: BLE001 - shown on the board; the episode is then skipped
                self.policy = None
                self._policy_error = f"{type(error).__name__}: {error}"
                print(f"[ehsbench] the scripted policy failed to start: {self._policy_error}", flush=True)

        def demo_step(self) -> None:
            from vr_leader_bench.ros.follower import SimulationError

            self._t += self.control_dt
            if self._ended or self.policy is None:
                return
            try:
                action = np.asarray(self.policy.act(self._state), float)
            except Exception as error:  # noqa: BLE001
                self._policy_error = f"{type(error).__name__}: {error}"
                print(f"[ehsbench] the scripted policy failed: {self._policy_error}", flush=True)
                raise SimulationError(f"scripted policy: {self._policy_error}") from error
            self._action = action.copy()
            self._advance()

        def demo_done(self) -> bool:
            return self.policy is None or self._ended or bool(getattr(self.policy, "done", False))

        def scene(self) -> bytes | None:
            """Isaac Sim's own stage (every visible mesh, on the body that carries it) for the spectator view."""
            from .isaac_scene import StageExport, spectator_camera

            started = time.time()
            self._stage = StageExport(self.env, label=f"{self.spec.id} (Isaac Sim)", camera=spectator_camera(self.env))
            payload = self._stage.payload()
            print(f"[ehsbench] scene for the headset: {len(self._stage.bodies)} bodies, {len(self._stage.geoms)} "
                  f"shapes, {self._stage.triangles:,} triangles, {len(payload) / 1e6:.1f} MB "
                  f"({time.time() - started:.1f} s)", flush=True)
            return payload

        def scene_state(self) -> dict | None:
            """The stage's body poses, straight from the physics (world frame)."""
            if self._stage is None:
                return None
            return {"bodies": self._stage.poses()}

        def reset(self, seed: int) -> str:
            self._state = self.env.reset(seed)
            self._cap_yaw = cap_relative(self._state, self.spec.vessel)[2] if self.spec.capability == "open" else None
            self._cap_turn = 0.0
            self._action = self.env.home.copy()
            self._won = self._ended = False
            self._next_frame = 0.0
            self._demo = False          # start_demo follows when the scripted policy plays this episode
            self._policy_error = None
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
            self._advance()

        def _advance(self) -> None:
            result = self.env.step(self._action)
            self._state = result.state
            if self._cap_yaw is not None:
                # Release takes more than one turn. Unwrap at every control step, including backtracking.
                _, _, yaw = cap_relative(self._state, self.spec.vessel)
                self._cap_turn += math.remainder(yaw - self._cap_yaw, math.tau)
                self._cap_yaw = yaw
            if result.done:
                self._ended = True
                self._won = result.success

        def metrics(self) -> dict[str, float]:
            if self._cap_yaw is None:
                return {}
            fraction = self._cap_turn / (math.tau * geometry.RELEASE_TURNS)
            return {"unscrewed": 1.0 if self._won else min(1.0, max(0.0, fraction))}

        def sim_time(self) -> float:
            return self._t

        def check(self) -> bool:
            return self._won or success(self._state, self.env.layout, self.spec)

        def hint(self) -> list[str]:
            if self._demo:
                if self._policy_error:
                    return [self.spec.instruction, "Scripted policy failed:", self._policy_error[:70]]
                lines = [self.spec.instruction, f"Scripted policy: {getattr(self.policy, 'phase', '')}"]
                if self._ended:
                    lines.append("Episode over" if not self._won else "Success")
                return lines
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
            from PIL import Image

            out = {}
            for name, rgb in self.env.images(self.cameras).items():
                buffer = io.BytesIO()
                Image.fromarray(np.ascontiguousarray(rgb)).save(buffer, format="JPEG", quality=self.jpeg_quality)
                out[name] = buffer.getvalue()
            return out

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
    parser.add_argument("--policy", default=DEFAULT_POLICY, metavar="MODULE:FACTORY",
                        help="The scripted policy demo mode plays: FACTORY(env) -> reset(state), act(state), done, phase.")
    from vr_leader_bench.ros.follower import add_follower_args, run_follower

    add_follower_args(parser, record_default=False)
    args = parser.parse_args(argv)
    args.record = False
    args.node_name = f"ehsbench_{args.task}_follower"
    backend = make_backend_class()(args.task, args.arm, liquid=args.liquid, headless=not args.window,
                                   cameras=args.cameras, camera_hz=args.camera_hz, policy=args.policy)
    return run_follower(backend, args, f"EHSBench {args.task}, {args.arm} arm")


if __name__ == "__main__":
    sys.exit(main())
