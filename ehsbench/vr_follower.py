"""EHSBench as a vr-leader-bench follower: teleoperate both B601-RS arms from the Quest, one per hand.

The follower tells the leader its rig (/follower/rig): each arm's base pose (rig.MOUNTS, the poses Isaac Sim places
the arms at), the hand that drives it, and where an episode starts it (rig.HOME_Q, grippers closed). vr-leader-bench's
leader (``--robot b601rs``) then shows two leader arms standing as the follower's do and starting where Isaac's
start, and publishes both arms' joints as one ``sensor_msgs/JointState`` (left_joint1..left_joint6, left_gripper,
right_joint1..right_gripper). Move an arm in rig.py and the leader follows. ``--arm left`` or ``--arm right``
teleoperates one arm (joint1..joint6, gripper) and holds the other at home. The follower moves the arms of the
EHSBench scene to the leader's, publishes their joints and the rig's cameras back, and runs the episodes (start,
finish, discard) with the task's own success term. Run it with Arena's Python, after sourcing a ROS 2 that matches it, with
vr-leader-bench on PYTHONPATH:

    PYTHONPATH=<vr-leader-bench> python -m ehsbench.vr_follower --task lift_tube
    python -m vr_leader_bench.ros.leader --require-follower --robot b601rs \
        --camera /follower/top/image_raw/compressed --camera /follower/left_wrist/image_raw/compressed \
        --camera /follower/right_wrist/image_raw/compressed --camera /follower/side/image_raw/compressed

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
import math
import sys
import time

import numpy as np

from . import geometry, rig, robot
from .tasks import TASKS, cap_relative, lifted, success

DEFAULT_CAMERA_HZ = 30.0
DEFAULT_POLICY = "ehsbench.vr_oracle:make_policy"   # MrRobo's EHSBench oracle

WIRE_JOINTS = robot.ARM_JOINTS + ("gripper",)
"""One arm's names on the wire (the leader profile's); with both arms, each is prefixed with the arm's name."""


def wire_joints(arms: tuple[str, ...]) -> tuple[str, ...]:
    """The follower's joint names: one arm's own, or every arm's prefixed (left_joint1, ..., right_gripper)."""
    if len(arms) == 1:
        return WIRE_JOINTS
    return tuple(f"{arm}_{name}" for arm in arms for name in WIRE_JOINTS)


def rig_message(arms: tuple[str, ...], home: np.ndarray) -> dict:
    """The rig for the leader (vr-leader-bench docs/ROS_CONTRACT.md, "The rig"): per arm, its wire names, the hand
    that drives it, its base pose in the table frame (rig.MOUNTS, as Isaac Sim places it) and its start pose
    (``home``, the 14-value action every episode starts at)."""
    from .arena.env import arm_slice

    names = wire_joints(arms)
    out = []
    for i, arm in enumerate(arms):
        mount = rig.MOUNTS[arm]
        out.append({"name": arm, "hand": arm, "joints": list(names[7 * i:7 * i + 7]),
                    "base_pos": [float(v) for v in mount.base_xyz], "base_quat": [float(v) for v in mount.base_quat_wxyz],
                    "home": [float(v) for v in home[arm_slice(arm)]]})
    return {"frame": "table", "arms": out}


def camera_deadline(now: float, due: float, period: float, control_dt: float) -> float | None:
    """Return the next deadline if this control tick should submit a snapshot."""
    # The follower asks once per tick. At the full control rate even a
    # slightly early tick needs a frame. The worker bounds the queue.
    if period <= control_dt:
        return now + period
    if now < due:
        return None
    # Carry the fractional period for rates such as 8 Hz on a 30 Hz
    # controller. After a long pause restart without a catch-up burst.
    if not due or now - due >= period:
        due = now
    return due + period


def make_backend_class():
    """The follower Backend (built here so that importing this module does not need vr_leader_bench)."""
    from vr_leader_bench.ros.follower import Backend

    class _Backend(Backend):
        tasks = tuple((spec.id, f"{spec.capability.replace('_', ' ')} {spec.variant}".capitalize())
                      for spec in TASKS.values())

        def __init__(self, task: str, arm: str, *, liquid=None, headless=True, cameras=rig.CAMERAS, camera_hz=DEFAULT_CAMERA_HZ,
                     jpeg_quality=80, jpeg_mbps=0., policy: str = DEFAULT_POLICY, renderer="stage",
                     render_device=None, rtx_tiled=False, rtx_cuda_pci=None):
            from .arena.env import arm_slice

            self.arm = arm
            self.arms = tuple(rig.ARMS) if arm == "both" else (arm,)
            self.joint_names = wire_joints(self.arms)
            # Where the leader's values go in the 14-value action, in joint_names order.
            self.slice = np.concatenate([np.arange(14)[arm_slice(a)] for a in self.arms])
            self.cameras = tuple(cameras) if camera_hz > 0 else ()
            self.renderer, self.render_device = renderer, render_device
            self.rtx_tiled = rtx_tiled
            self.rtx_cuda_pci = rtx_cuda_pci
            self._worker = self._poses = self._frame_sink = None
            self._frame_sequence = 0
            self.camera_period = 1.0 / camera_hz if camera_hz > 0 else float("inf")
            self.jpeg_quality = jpeg_quality
            self.jpeg_mbps = jpeg_mbps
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

            self._previous_state = None
            app = None
            if self.env is not None:
                import gc

                self._close_cameras()
                self.policy = self._stage = self._state = None
                app = self.env.app
                if getattr(self.env, "realtime", None) is not None:
                    self.env.realtime.close()   # the real-time PhysX path is set up again for the new scene
                self.env.env.close()   # the Arena env only; EHSBenchEnv.close would also close the app
                self.env = None
                # Collect task-local cycles before allocating the new PhysX
                # scene and its contact tensors, never during a control tick.
                gc.collect()
                torch = sys.modules.get("torch")
                if torch is not None and torch.cuda.is_initialized():
                    torch.cuda.empty_cache()
                    free, _ = torch.cuda.mem_get_info()
                    print(f"[ehsbench] GPU free before task {task}: {free / 2**20:.0f} MiB", flush=True)
            self.spec = TASKS[task]
            self.task = task
            native = bool(self.cameras) and self.renderer == "isaac"
            self.env = EHSBenchEnv(task, liquid=self.liquid, headless=self.headless, cameras=native, app=app)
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

            self._poses = None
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

        def _export(self):
            if self._stage is None:
                from .isaac_scene import StageExport, spectator_camera

                self._stage = StageExport(self.env, label=f"{self.spec.id} (Isaac Sim)",
                                          camera=spectator_camera(self.env))
            return self._stage

        def scene(self) -> bytes | None:
            """Isaac Sim's own stage (every visible mesh, on the body that carries it) for the spectator view."""
            started = time.time()
            payload = self._export().payload()
            print(f"[ehsbench] scene for the headset: {len(self._stage.bodies)} bodies, {len(self._stage.geoms)} "
                  f"shapes, {self._stage.triangles:,} triangles, {len(payload) / 1e6:.1f} MB "
                  f"({time.time() - started:.1f} s)", flush=True)
            return payload

        def scene_state(self) -> dict | None:
            """The stage's body poses, straight from the physics (world frame)."""
            if self._stage is None:
                return None
            if self._poses is None:
                self._pose_at = time.perf_counter()
                self._poses = self._stage.poses()
            return {"bodies": self._poses}

        def set_frame_sink(self, sink):
            self._frame_sink = sink
            if self._worker is not None:
                self._worker.set_sink(sink)

        def reset(self, seed: int) -> str:
            if self._worker is not None:
                self._worker.reset()
            self._previous_state = None
            self._state = self.env.reset(seed)
            self._cap_yaw = cap_relative(self._state, self.spec.vessel)[2] if self.spec.capability == "open" else None
            self._cap_turn = 0.0
            self._capture_step, self._last_frame_step = 0, -1
            self._poses = None
            if self._worker is None and self.cameras:
                from .vr_cameras import JpegBudget, LatestFrames, RtxCameras, StageCameras, encode

                quality = self.jpeg_quality
                if self.jpeg_mbps:
                    interval = max(self.camera_period, self.control_dt)
                    quality = JpegBudget(quality, self.jpeg_mbps * 125000 * interval)
                if self.renderer in {"stage", "isaac-worker"}:
                    args = self._export(), self.cameras, quality, self.render_device
                    if self.renderer == "stage":
                        self._worker = StageCameras(*args)
                    else:
                        self._worker = RtxCameras(*args, tiled=self.rtx_tiled, cuda_pci=self.rtx_cuda_pci)
                    print(f"[ehsbench] VR cameras on {self._worker.device}", flush=True)
                else:
                    # Compile RTX shaders during setup, just as the stage
                    # worker does. Do not send a reset image into the episode.
                    self.env.images(self.cameras)
                    self._worker = LatestFrames(lambda images: encode(images, quality))
                if self._frame_sink is not None:
                    self._worker.set_sink(self._frame_sink)
            # Read the simulator's counter only at the episode boundaries.
            # Camera warmup and reset happen before the measured interval.
            sim = getattr(getattr(self.env.env, "unwrapped", None), "sim", None)
            self._initial_physics = int(sim.get_physics_step_count()) if self.cameras and sim is not None else None
            self._action = self.env.home.copy()
            self._won = self._ended = False
            self._next_frame = 0.0
            self._demo = False          # start_demo follows when the scripted policy plays this episode
            self._policy_error = None
            return self.spec.instruction

        def _arm_joints(self, action: np.ndarray) -> np.ndarray:
            return np.asarray(action[self.slice], float).copy()

        def joint_positions(self) -> np.ndarray:
            return np.concatenate([np.append(self._state.arms[a].q, self._state.arms[a].gripper) for a in self.arms])

        def rig(self) -> dict:
            return rig_message(self.arms, self.env.home)

        def joint_targets(self) -> np.ndarray:
            return self._arm_joints(self._action)

        def step(self, targets: np.ndarray) -> None:
            self._poses = None
            self._t += self.control_dt
            if self._ended:   # keep the clock running so the node's success settling and time limit still work
                return
            self._action[self.slice] = targets
            self._advance()

        def _advance(self) -> None:
            result = self.env.step(self._action)
            self._previous_state = self._state
            self._state = result.state
            self._record_pose()
            if self._cap_yaw is not None:
                # Release takes more than one turn. Unwrap at every control step, including backtracking.
                _, _, yaw = cap_relative(self._state, self.spec.vessel)
                self._cap_turn += math.remainder(yaw - self._cap_yaw, math.tau)
                self._cap_yaw = yaw
            if result.done:
                self._ended = True
                self._won = result.success

        def feedback(self) -> dict | None:
            from .feedback import arm_feedback

            if self._ended or self._previous_state is None:
                return None
            arms = []
            for arm in self.arms:
                i = rig.ARMS.index(arm) * 7
                target = self.env.targets[i:i + 7].copy()
                # The physical drive follows the slew-limited target, even if
                # the user's trigger has already reached the end of travel.
                target[6] = self.env.gripper_applied[arm]
                arms.append(arm_feedback(self._state.arms[arm], target, self._previous_state.arms[arm],
                                         self.env.control_dt, self.env.arms[arm].cfg.actuators))
            return {"source": "isaac", "arms": arms}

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

        def _record_pose(self):
            self._capture_step += 1
            self._last_pose_ms = time.time_ns() / 1e6
            if self._capture_step == 1:
                self._first_pose_ms = self._last_pose_ms

        def camera_window(self):
            # The operator's success timer can keep ticking after the final
            # physics step. Count the last pose for one full control period.
            if self._capture_step and self.cameras:
                window = dict(steps=self._capture_step, first_ms=self._first_pose_ms,
                              end_ms=self._last_pose_ms + self.control_dt * 1000,
                              renderer=self.renderer, jpeg_quality=self.jpeg_quality, jpeg_mbps=self.jpeg_mbps,
                              viewer=getattr(self._worker, "device", "Isaac Sim"))
                if self._initial_physics is not None:
                    sim = self.env.env.unwrapped.sim
                    window.update(physics_steps=int(sim.get_physics_step_count()) - self._initial_physics,
                                  physics_dt=float(sim.get_physics_dt()))
                return window
            return None

        def frames(self) -> dict[str, bytes]:
            if self._worker is None:
                return {}
            frames = self._worker.take()
            now = time.perf_counter()
            if self._capture_step == self._last_frame_step:
                # Never turn polling after an episode into extra exposures.
                # Refresh the idle preview for someone joining before start.
                if self._capture_step or now < self._next_preview:
                    return frames
                self._poses = None
            # Consider each completed step once, even at a lower camera
            # rate. A skipped pose must not become a new exposure when
            # the camera deadline passes on a paused result screen.
            self._last_frame_step = self._capture_step
            deadline = camera_deadline(now, self._next_frame, self.camera_period, self.control_dt)
            if deadline is not None:
                self._next_frame = deadline
                self._next_preview = now + 0.5
                if self.renderer in {"stage", "isaac-worker"}:
                    snapshot = self.scene_state()["bodies"]
                    now = self._pose_at
                else:
                    snapshot = self.env.images(self.cameras)
                self._frame_sequence += 1
                self._worker.submit(snapshot, captured_at=now, sequence=self._frame_sequence)
            return frames

        def _close_cameras(self):
            if self._worker is not None:
                self._worker.close()
                self._worker = None
            self._poses = None

        def close(self) -> None:
            self._close_cameras()
            if self.env is not None:
                self.env.close()

    return _Backend


def add_camera_args(parser):
    parser.add_argument("--renderer", choices=("isaac", "stage", "isaac-worker"), default="stage",
                        help="Use Isaac RTX in-process, a separate RTX process, or the OpenGL stage renderer.")
    parser.add_argument("--render-device", help="EGL index, UUID or PCI address for stage. Kit GPU index for isaac-worker.")
    parser.add_argument("--rtx-tiled", action="store_true",
                        help="Use a single render product for the cameras in the independent RTX worker.")
    parser.add_argument("--rtx-cuda-pci", help="Select and verify the independent RTX worker's CUDA readback "
                        "by full PCI address. Set its Kit graphics index separately with --render-device.")
    parser.add_argument("--camera-hz", type=float, default=DEFAULT_CAMERA_HZ,
                        help="Capture rate (default 30, at most once per control tick, zero disables video).")
    parser.add_argument("--jpeg-quality", type=int, default=80, help="JPEG quality, 1 to 100 (default 80).")
    parser.add_argument("--jpeg-mbps", type=float, default=0.,
                        help="Target total JPEG Mbit/s for the larger fixed view and both wrists. "
                             "Adapt quality up to --jpeg-quality. Zero keeps quality fixed.")
    parser.add_argument("--cameras", nargs="*", default=list(rig.CAMERAS), choices=rig.CAMERAS,
                        help="Cameras to render and publish (none: --cameras with no names).")


def check_camera_args(parser, args):
    if args.rtx_tiled and args.renderer != "isaac-worker":
        parser.error("--rtx-tiled requires --renderer isaac-worker")
    if args.rtx_cuda_pci is not None and (args.renderer != "isaac-worker" or not (args.render_device or "").isdecimal()):
        parser.error("--rtx-cuda-pci requires --renderer isaac-worker and a numeric --render-device")
    if len(set(args.cameras)) != len(args.cameras):
        parser.error("Select each camera at most once")
    if not np.isfinite(args.camera_hz) or args.camera_hz < 0:
        parser.error("Camera rate must be finite and nonnegative")
    if not 1 <= args.jpeg_quality <= 100:
        parser.error("JPEG quality must be in [1, 100]")
    if not np.isfinite(args.jpeg_mbps) or args.jpeg_mbps < 0:
        parser.error("JPEG payload rate must be finite and nonnegative")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=sorted(TASKS), default="lift_tube")
    parser.add_argument("--arm", choices=("both",) + tuple(rig.ARMS), default="both",
                        help="The arms the leader drives (both: one per hand); one arm: the other holds home.")
    parser.add_argument("--liquid", choices=("none", "clear", "colored"), help="Override the task's liquid.")
    add_camera_args(parser)
    parser.add_argument("--window", action="store_true", help="Open the Isaac Sim window instead of running headless.")
    parser.add_argument("--policy", default=DEFAULT_POLICY, metavar="MODULE:FACTORY",
                        help="The scripted policy demo mode plays: FACTORY(env) -> reset(state), act(state), done, phase.")
    from vr_leader_bench.ros.follower import add_follower_args, run_follower

    add_follower_args(parser, record_default=False)
    args = parser.parse_args(argv)
    check_camera_args(parser, args)
    args.record = False
    args.node_name = f"ehsbench_{args.task}_follower"
    backend = make_backend_class()(args.task, args.arm, liquid=args.liquid, headless=not args.window,
                                   cameras=args.cameras, camera_hz=args.camera_hz, policy=args.policy,
                                   jpeg_quality=args.jpeg_quality, jpeg_mbps=args.jpeg_mbps,
                                   renderer=args.renderer, render_device=args.render_device, rtx_tiled=args.rtx_tiled,
                                   rtx_cuda_pci=args.rtx_cuda_pci)
    return run_follower(backend, args, f"EHSBench {args.task}, {'both arms' if args.arm == 'both' else args.arm + ' arm'}")


if __name__ == "__main__":
    sys.exit(main())
