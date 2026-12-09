"""Isaac Lab Arena as the follower: the SO-101 pickup from task.json, built as an Arena environment.

The environment is composed the Arena way (embodiment + scene + task, ArenaEnvBuilder) from:
  * robot: assets/robots/so101/so101.xml converted with Isaac Lab's MJCF importer (the exact validated model), base
    pose and joint drives (kp, kv + joint damping, effort limit, armature) from task.json
  * action: absolute joint position targets for the 5 arm joints and the gripper, in wire order
  * scene (--scene bench, the default): table (box, top at 0.824 m), rack (static collider of its 501 boxes), tube (one rigid body, cap welded to
    body), ground and light; USD for the rack and tube is generated from task.json (followers/arena_assets.py)
  * --scene room: the measured bedroom (assets/scenes/measured_room/) in place of the table, ground and light. The
    room is placed so its table top carries the robot, rack and tube at task.json's poses
  * cameras: "rear" (world) and "wrist" (on the gripper), 640x480, from task.json
  * contact sensors on the two jaw bodies, filtered to the tube, for the grasp test
  * one environment, physics at 500 Hz, decimation 10 (50 Hz control); the follower node runs the episodes

Run with Arena's Python after sourcing a ROS 2 that matches it (tools/isaacsim_ros2_env.sh, docs/ARENA.md):

    source tools/isaacsim_ros2_env.sh
    PYTHONPATH=$PWD:$PYTHONPATH <arena>/.venv/bin/python -m vr_leader_bench.followers.isaaclab_arena --no-record
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import queue
import sys
import threading
import time

import numpy as np

from ..robots import ASSETS, ROBOT_NAMES, get_robot
from ..ros.follower import Backend, add_follower_args, run_follower


FABRIC_ONLY_WHEN_RENDERING = os.environ.get("VR_LEADER_FABRIC_ALWAYS") is None
SETTLE_STEPS = 10  # 0.2 s at 50 Hz after placing the tube and arm


def load_task_spec(task: str) -> dict:
    return json.loads((ASSETS / "tasks" / task / "task.json").read_text())


class _Timer:
    """VR_LEADER_PROFILE=1: mean ms per call of the backend's hot spots, printed every 5 s."""

    def __init__(self):
        self.on = bool(os.environ.get("VR_LEADER_PROFILE"))
        self.sums, self.counts, self.next = {}, {}, time.perf_counter() + 5.0

    def __call__(self, name):
        timer = self

        class _Span:
            def __enter__(self):
                self.t = time.perf_counter()

            def __exit__(self, *exc):
                if timer.on:
                    timer.sums[name] = timer.sums.get(name, 0.0) + time.perf_counter() - self.t
                    timer.counts[name] = timer.counts.get(name, 0) + 1
                    if time.perf_counter() > timer.next:
                        timer.next = time.perf_counter() + 5.0
                        print("[profile] " + ", ".join(f"{k} {1e3 * v / timer.counts[k]:.1f} ms x{timer.counts[k]}"
                                                       for k, v in timer.sums.items()), flush=True)
                        timer.sums.clear(), timer.counts.clear()
        return _Span()


class ArenaBackend(Backend):
    cameras = ("rear", "wrist")

    def __init__(self, robot: str, task: str, headless: bool = True, cameras: bool = True, scene: str = "bench"):
        self.profile = get_robot(robot)
        self.joint_names = self.profile.wire_joints
        self.spec = load_task_spec(task)
        self.time_limit = self.spec["success"].get("time_limit_s")
        self.headless = headless
        self.span = _Timer()
        self._encode_queue, self._encode_busy = queue.Queue(), threading.Semaphore(1)
        self._frames_lock, self._frames_ready = threading.Lock(), {}
        threading.Thread(target=self._encode_loop, name="jpeg-encode", daemon=True).start()
        self.env = self.make_env(robot, task, headless, cameras, scene)
        scene = self.env.unwrapped.scene
        self.robot = scene["robot"]
        self.tube = scene["tube"]
        self.jaw_contacts = [scene[name] for name in ("contact_fixed_jaw", "contact_moving_jaw")]
        self.camera_sensors = {name: scene.sensors[f"{name}_camera"] for name in ArenaBackend.cameras
                               if f"{name}_camera" in scene.sensors}
        self.cameras = tuple(self.camera_sensors)
        indices, _ = self.robot.find_joints(list(self.profile.model_joints), preserve_order=True)
        self._joint_index = list(indices)
        lows = [joint["range"][0] for joint in self.spec["robot"]["joints"]]
        highs = [joint["range"][1] for joint in self.spec["robot"]["joints"]]
        self._limits = (np.array(lows[:len(self.profile.ready)]), np.array(highs[:len(self.profile.ready)]))
        self.control_dt = float(self.env.unwrapped.step_dt)
        self._origin = scene.env_origins[0].detach().cpu().numpy()
        self._targets = None
        self._time = 0.0
        self._recording = None
        self._frame_period = 1.0 / 15.0
        self._next_frame = 0.0
        self.slot = (0, 0)
        self._initial_gap = 0.0
        # A gripper with a max_speed in task.json (the B601-RS) moves its target toward the command at that speed, the
        # way a position-mode motor with a speed limit does; the drive then holds it with its effort limit. Capping the
        # joint velocity in PhysX instead lets the fingers slip on the cap.
        gripper = next(j for j in self.spec["robot"]["joints"] if j["name"] == self.profile.gripper_joint)
        self._gripper_speed = gripper["actuator"].get("max_speed")
        self._gripper_applied = self.profile.gripper_open

    # ----- The Arena environment -----

    def make_env(self, robot: str, task: str, headless: bool, cameras: bool, scene: str = "bench"):
        """Start Isaac Sim, then build the Arena environment (one env) that matches task.json, in ``scene``."""
        from isaaclab.app import AppLauncher

        kit_args = []
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if visible.isdigit():  # render on the GPU the job was pinned to, not on every GPU
            kit_args = [f"--/renderer/activeGpu={visible}", "--/renderer/multiGpu/enabled=false"]
        self._app = AppLauncher(headless=headless, enable_cameras=cameras, kit_args=" ".join(kit_args)).app
        from .arena_env import build_arena_env

        return build_arena_env(self.spec, task, self.profile, cameras=cameras, scene_name=scene)

    # ----- Backend -----

    def reset(self, seed: int) -> str:
        rng = np.random.default_rng(seed)
        slots = self.spec["rack"]["slots"]["positions"]
        row, col = int(rng.integers(5)), int(rng.integers(5))
        perturb = self.spec["robot"]["ready_perturbation"] if self.profile.name == "so101" else None
        ready = np.asarray(self.profile.ready, float)
        if perturb is not None:
            ready = np.clip(ready + rng.uniform(perturb["low"], perturb["high"]), *self._limits)
        self.env.reset(seed=seed)
        # The tube's body origin is its bottom centre: put it on the slot, upright, then let the scene settle.
        self._targets = np.append(ready, self.profile.gripper_open)
        self._gripper_applied = self.profile.gripper_open
        self._write_joints(self._targets)
        self._write_tube(np.asarray(slots[row][col], float))
        for _ in range(SETTLE_STEPS):
            self._step_env(self._targets)
        self._time = 0.0
        self._next_frame = 0.0
        self.slot = (row, col)
        self._initial_gap = self._lift_needed()
        return self.spec["prompt"]

    def joint_positions(self) -> np.ndarray:
        joints = self.robot.data.joint_pos.torch[0, self._joint_index].cpu().numpy()
        return self._to_wire(joints)

    def joint_targets(self) -> np.ndarray:
        return self._targets.copy()

    def step(self, targets: np.ndarray) -> None:
        self._targets = np.asarray(targets, float).copy()
        self._step_env(self._slew_gripper(self._targets))
        self._time += self.control_dt
        if self._recording is not None:
            self._recording["joints"].append(self.joint_positions().tolist())
            self._recording["targets"].append(self._targets.tolist())

    def sim_time(self) -> float:
        return self._time

    def check(self) -> bool:
        return self._lift_needed() < 0.0 and self._jaws_on_tube() == 2

    def hint(self) -> list[str]:
        jaws = self._jaws_on_tube()
        needed = self._lift_needed()
        lifted = max(self._initial_gap - needed, 0.0)
        return [
            "Goal: grasp the tube and lift it clear of the rack",
            "Grasp: OK, both jaws on the tube" if jaws == 2 else f"Grasp: {jaws} of 2 jaws on the tube",
            "Lift: OK, clear of the rack" if needed < 0.0 else f"Lift: {lifted * 100:.1f} of {self._initial_gap * 100:.1f} cm",
        ]

    def frames(self) -> dict[str, bytes]:
        with self.span("frames"):
            return self._frames()

    def _frames(self) -> dict[str, bytes]:
        """Read the rendered images back on the control thread (CUDA calls from another thread collide with Isaac Lab's
        stream capture); a worker JPEG-encodes them, so the 50 Hz loop does not wait for that. Returns the frames the
        worker has finished."""
        now = time.perf_counter()
        if not self.camera_sensors:
            return {}
        if now >= self._next_frame and self._encode_busy.acquire(blocking=False):
            self._next_frame = now + self._frame_period
            if not self.headless:
                self.env.unwrapped.sim.render()  # keep the window live between episodes, when nothing steps
            with self.span("frames.grab"):
                grabbed = {name: camera.data.output["rgb"].torch[0, ..., :3].cpu().numpy()  # (H, W, 3) RGB uint8
                           for name, camera in self.camera_sensors.items()}
            self._encode_queue.put(grabbed)
        with self._frames_lock:
            ready, self._frames_ready = self._frames_ready, {}
        return ready

    def _encode_loop(self) -> None:
        import cv2

        while True:
            grabbed = self._encode_queue.get()
            try:
                frames = {}
                for name, rgb in grabbed.items():
                    image = np.ascontiguousarray(rgb[..., ::-1])  # RGB -> BGR
                    ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    if ok:
                        frames[name] = jpeg.tobytes()
                with self._frames_lock:
                    self._frames_ready.update(frames)
            finally:
                self._encode_busy.release()

    def begin_recording(self, directory: Path) -> None:
        self._recording = {"directory": directory, "joints": [], "targets": [], "slot": None}

    def end_recording(self, meta: dict) -> Path | None:
        if self._recording is None:
            return None
        directory = Path(self._recording.pop("directory"))
        directory.mkdir(parents=True, exist_ok=True)
        np.savez(directory / "trajectory.npz", joints=np.array(self._recording["joints"]),
                 targets=np.array(self._recording["targets"]), dt=self.control_dt)
        (directory / "teleop.json").write_text(json.dumps({**meta, "slot": list(self.slot)}, indent=2))
        self._recording = None
        return directory

    def drop_recording(self) -> None:
        self._recording = None

    def close(self) -> None:
        self.env.close()
        self._app.close()

    # ----- Helpers -----

    def _step_env(self, wire: np.ndarray) -> None:
        import torch

        env = self.env.unwrapped
        action = torch.as_tensor(self._from_wire(wire), dtype=torch.float32, device=env.device)
        if self.camera_sensors and FABRIC_ONLY_WHEN_RENDERING:
            # With RTX cameras Isaac Lab keeps PhysX writing every substep's transforms to Fabric (about 1 ms each,
            # 10 per control step), though the cameras render only every render_interval-th substep. Write them
            # only on the control steps that contain a render.
            counter, interval = env._sim_step_counter, env.cfg.sim.render_interval
            renders = any((counter + i) % interval == 0 for i in range(1, env.cfg.decimation + 1))
            env.sim.set_setting("/physics/fabricUpdateTransformations", renders)
        with torch.inference_mode(), self.span("env.step"):
            self.env.step(action.unsqueeze(0))  # the env's one action term: joint positions in wire order

    def _slew_gripper(self, wire: np.ndarray) -> np.ndarray:
        """``wire`` with its gripper target moved from the last applied one by at most max_speed * control_dt."""
        if self._gripper_speed is None:
            return wire
        limit = self._gripper_speed * self.control_dt
        self._gripper_applied += float(np.clip(wire[-1] - self._gripper_applied, -limit, limit))
        applied = wire.copy()
        applied[-1] = self._gripper_applied
        return applied

    def _to_wire(self, model_order: np.ndarray) -> np.ndarray:
        """Articulation joint values (profile model_joints order) to wire units. Same order; the SO-101 and
        B601 profiles use the model's own units on the wire."""
        return np.asarray(model_order, float)

    def _from_wire(self, wire: np.ndarray) -> np.ndarray:
        values = np.asarray(wire, float)
        mimic = [factor * values[-1] for _, factor in self.profile.gripper_mimic]  # B601: finger_right = -finger_left
        return np.append(values, mimic)

    def _lift_needed(self) -> float:
        rack = self.spec["rack"]
        rack_top = rack["pos"][2] + rack["top_above_base"]
        bottom = float(self.tube.data.root_pos_w.torch[0, 2]) - self._origin[2]  # root = the body's bottom centre
        return rack_top + self.spec["success"]["lift_clearance"] - bottom

    def _jaws_on_tube(self) -> int:
        # Filtered to the tube: force_matrix_w is (envs, bodies, filters, 3).
        return sum(int(sensor.data.force_matrix_w.torch[0].norm(dim=-1).max() > 1e-3) for sensor in self.jaw_contacts)

    def _write_joints(self, wire: np.ndarray) -> None:
        import torch

        device = self.env.unwrapped.device
        values = torch.as_tensor(self._from_wire(wire), dtype=torch.float32, device=device).unsqueeze(0)
        joint_ids = self._joint_index + self._mimic_index()
        env_ids = torch.tensor([0], device=device)
        self.robot.write_joint_position_to_sim_index(position=values, joint_ids=joint_ids, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(values), joint_ids=joint_ids, env_ids=env_ids)
        self.robot.set_joint_position_target_index(target=values, joint_ids=joint_ids, env_ids=env_ids)

    def _mimic_index(self) -> list[int]:
        names = [name for name, _ in self.profile.gripper_mimic]
        return list(self.robot.find_joints(names, preserve_order=True)[0]) if names else []

    def _write_tube(self, t_E: np.ndarray) -> None:
        """Put the tube upright with its body origin at ``t_E`` (env frame)."""
        import torch

        device = self.env.unwrapped.device
        t_W = t_E + self._origin
        root_pose = torch.tensor([[*t_W, 0.0, 0.0, 0.0, 1.0]], dtype=torch.float32, device=device)  # x y z, qx qy qz qw
        env_ids = torch.tensor([0], device=device)
        self.tube.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=env_ids)
        self.tube.write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6, device=device), env_ids=env_ids)

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robot", choices=ROBOT_NAMES, default="so101")
    parser.add_argument("--task", help="A directory under assets/tasks/ with a task.json. Default: <robot>_pickup.")
    parser.add_argument("--scene", choices=("bench", "room"), default="bench",
                        help="bench: task.json's table on a ground plane. room: the measured bedroom, task on its table.")
    parser.add_argument("--gui", action="store_true", help="Show the Isaac Sim window.")
    parser.add_argument("--no-cameras", dest="cameras", action="store_false", help="No camera panel (faster).")
    add_follower_args(parser)
    args = parser.parse_args(argv)
    args.task = args.task or f"{args.robot}_pickup"
    args.node_name = f"{args.robot}_arena_follower"
    args.log_root = args.log_root or Path("logs/teleop") / f"{args.task}_{args.robot}_arena_{args.scene}"
    backend = ArenaBackend(args.robot, args.task, headless=not args.gui, cameras=args.cameras, scene=args.scene)
    return run_follower(backend, args, f"Isaac Lab Arena follower ({args.task}, {args.robot})")


if __name__ == "__main__":
    sys.exit(main())
