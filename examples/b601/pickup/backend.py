"""Isaac Lab Arena runner for the single-arm pickup regression."""

import json
import os
from dataclasses import dataclass

import numpy as np

from ehsbench.paths import ASSETS
from ehsbench.robot import GRIPPER_MIMIC


@dataclass(frozen=True)
class Profile:
    name: str
    ready: tuple
    model_joints: tuple
    gripper_open: float
    gripper_mimic: tuple

    @property
    def gripper_joint(self):
        return self.model_joints[-1]


def profile_for(robot):
    mimic = {"b601": (("finger_right", -1.0),), "b601rs": GRIPPER_MIMIC}[robot["name"]]
    names = tuple(j["name"] for j in robot["joints"])
    if names[7:] != tuple(name for name, _ in mimic):
        raise ValueError("Finger joints disagree with the robot model")
    return Profile(robot["name"], tuple(robot["ready"]), names[:7], robot["gripper_at_reset"], mimic)


FABRIC_ONLY_WHEN_RENDERING = os.environ.get("EHS_PICKUP_FABRIC_ALWAYS") is None
SETTLE_STEPS = 10  # 0.2 s at 50 Hz after placing the tube and arm


def load_task_spec(task: str) -> dict:
    return json.loads((ASSETS / "tasks" / task / "task.json").read_text())


class ArenaBackend:
    cameras = ("rear", "wrist")

    def __init__(self, robot, task, headless=True, cameras=True, scene="bench"):
        self.spec = load_task_spec(task)
        self.profile = profile_for(self.spec["robot"])
        if self.profile.name != robot:
            raise ValueError("Robot and task must match")
        self.env = self.make_env(task, headless, cameras, scene)
        scene = self.env.unwrapped.scene
        self.robot = scene["robot"]
        self.tube = scene["tube"]
        self.jaw_contacts = [scene[name] for name in ("contact_fixed_jaw", "contact_moving_jaw")]
        self.camera_sensors = {name: scene.sensors[f"{name}_camera"] for name in ArenaBackend.cameras
                               if f"{name}_camera" in scene.sensors}
        self.cameras = tuple(self.camera_sensors)
        indices, _ = self.robot.find_joints(list(self.profile.model_joints), preserve_order=True)
        self._joint_index = list(indices)
        self.control_dt = float(self.env.unwrapped.step_dt)
        self._origin = scene.env_origins[0].detach().cpu().numpy()
        self._targets = None
        # A gripper with a max_speed in task.json (the B601-RS) moves its target toward the command at that speed, the
        # way a position-mode motor with a speed limit does; the drive then holds it with its effort limit. Capping the
        # joint velocity in PhysX instead lets the fingers slip on the cap.
        gripper = next(j for j in self.spec["robot"]["joints"] if j["name"] == self.profile.gripper_joint)
        self._gripper_speed = gripper["actuator"].get("max_speed")
        self._gripper_applied = self.profile.gripper_open

    # ----- The Arena environment -----

    def make_env(self, task: str, headless: bool, cameras: bool, scene: str = "bench"):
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

    def reset(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        slots = self.spec["rack"]["slots"]["positions"]
        row, col = int(rng.integers(5)), int(rng.integers(5))
        ready = np.asarray(self.profile.ready, float)
        self.env.reset(seed=seed)
        # The tube's body origin is its bottom centre: put it on the slot, upright, then let the scene settle.
        self._targets = np.append(ready, self.profile.gripper_open)
        self._gripper_applied = self.profile.gripper_open
        self._write_joints(self._targets)
        self._write_tube(np.asarray(slots[row][col], float))
        for _ in range(SETTLE_STEPS):
            self._step_env(self._targets)
        self.slot = (row, col)

    def joint_targets(self) -> np.ndarray:
        return self._targets.copy()

    def step(self, targets: np.ndarray) -> None:
        self._targets = np.asarray(targets, float).copy()
        self._step_env(self._slew_gripper(self._targets))

    def check(self) -> bool:
        return self._lift_needed() < 0.0 and self._jaws_on_tube() == 2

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
        with torch.inference_mode():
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
