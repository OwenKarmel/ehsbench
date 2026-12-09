"""The EHSBench scene in Isaac Lab Arena: the reBot B601-RS at the measured room's table, with one episode's vessel.

    sim = EHSBenchSim(vessel_spec, headless=True)    # starts Isaac Sim (once per process), builds the env
    sim.reset()                                       # arm at ready, every object at its start pose, settled
    sim.step(arm_q, gripper)                          # one 30 Hz control step
    sim.snapshot()                                    # monitor.Snapshot of the vessel, cap, beaker, contacts
    sim.image("scene"), sim.camera_view("wrist")      # RGB (H, W, 3) uint8; monitor.CameraView

The arm is the B601-RS embodiment of followers/arena_env.py (its MJCF converted by Isaac Lab, drives from
b601rs_pickup task.json) and the room is placed by arena_env.room_objects, so the bench top is at z = 0.824 and the
base at (-0.30, 0, 0.824), facing the window (+x). PhysX runs at 240 Hz (TGS, the SDF thread's iteration counts,
tools/check_cap_thread_isaac.py) with 30 Hz control. Cameras render only when an image is asked for.
"""

from __future__ import annotations

import math
import os

import numpy as np

from .. import geometry as geo
from ..catalog import CONTAINERS, VesselSpec
from ..monitor import CameraView, Snapshot

PHYSICS_DT = 1.0 / 240.0
CONTROL_HZ = 30.0
SETTLE_S = 0.5
IMAGE_SIZE = (640, 480)
SCENE_CAMERA = {"pos": (-0.90, -0.85, 1.45), "look_at": (0.08, 0.32, 1.02), "fovy_deg": 55.0}
TASK = "b601rs_pickup"   # the robot's drives, base pose and wrist camera come from this task.json


def _t(value):
    return value.torch if hasattr(value, "torch") else value


def look_at_xyzw(pos, target) -> tuple[float, float, float, float]:
    """OpenGL camera orientation (looks along -z, +y up) at ``pos`` facing ``target``, as (x, y, z, w)."""
    from scipy.spatial.transform import Rotation

    forward = np.subtract(target, pos, dtype=float)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    return tuple(float(v) for v in Rotation.from_matrix(np.stack([right, up, -forward], axis=1)).as_quat())


def initial_poses(vessel: VesselSpec) -> dict[str, tuple[tuple, tuple]]:
    """Start poses (position, quaternion x y z w) of the vessel and its cap in the env frame."""
    from scipy.spatial.transform import Rotation

    g = geo.VESSELS[vessel.container]
    start = np.array(geo.vessel_start(vessel.container, vessel.stand))
    yaw = math.pi if vessel.label.facing == "away" else 0.0
    q_vessel = Rotation.from_euler("z", yaw)
    poses = {"vessel": (tuple(start), tuple(q_vessel.as_quat()))}
    if vessel.cap in ("tight", "loose"):
        # Seated: the cap mesh is phased for zero relative yaw. Loose: half a turn back up the thread.
        turn = math.pi if vessel.cap == "loose" else 0.0
        rise = geo.threads.PITCH * turn / (2 * math.pi)
        poses["cap"] = (tuple(start + (0.0, 0.0, g.seated_cap_z + rise)),
                        tuple((q_vessel * Rotation.from_euler("z", turn)).as_quat()))
    elif vessel.cap == "off":   # standing on its rim beside the vessel, top up
        poses["cap"] = ((*geo.CAP_REST, geo.BENCH_Z + geo.threads.CAP_H + 0.0005), (0.0, 0.0, 0.0, 1.0))
    return {name: (tuple(float(v) for v in pos), tuple(float(v) for v in quat)) for name, (pos, quat) in poses.items()}


class EHSBenchSim:
    def __init__(self, vessel: VesselSpec, headless: bool = True, cameras: bool = True, app=None,
                 debug_cameras: dict | None = None):
        """``debug_cameras``: extra world cameras {name: (pos, look_at, fovy_deg)}, for reviewing the scene."""
        self.vessel = vessel
        self.debug_cameras = debug_cameras or {}
        self.cameras_on = cameras
        if app is None:
            from isaaclab.app import AppLauncher

            kit_args = []
            visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
            if visible.isdigit():   # render on the pinned GPU only
                kit_args = [f"--/renderer/activeGpu={visible}", "--/renderer/multiGpu/enabled=false"]
            app = AppLauncher(headless=headless, enable_cameras=cameras, kit_args=" ".join(kit_args)).app
        self.app = app
        import carb

        carb.settings.get_settings().set("/rtx/translucency/enabled", True)   # glass, plastic and liquids
        self.env = self._build()
        base = self.env.unwrapped
        self.scene = base.scene
        self.robot = self.scene["robot"]
        self.origin = _t(self.scene.env_origins)[0].detach().cpu().numpy()
        self.control_dt = float(base.step_dt)
        self.t = 0.0
        from ..ik import READY
        from ...robots import get_robot

        self.profile = get_robot("b601rs")
        indices, _ = self.robot.find_joints(list(self.profile.model_joints), preserve_order=True)
        mimic, _ = self.robot.find_joints([name for name, _ in self.profile.gripper_mimic], preserve_order=True)
        self.joint_ids = list(indices) + list(mimic)
        self.ready = np.asarray(READY, float)
        gripper = next(j for j in self.spec["robot"]["joints"] if j["name"] == "joint7")
        self.gripper_speed = gripper["actuator"]["max_speed"]
        self.gripper_applied = 0.05
        self.targets = np.append(self.ready, 0.05)

    # --- build ----------------------------------------------------------------------------------------------------

    def _build(self):
        import isaaclab.sim as sim_utils
        from isaaclab.sensors import CameraCfg, ContactSensorCfg
        from isaaclab.utils import configclass
        from isaaclab_arena.assets.object import Object
        from isaaclab_arena.assets.object_type import ObjectType
        from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
        from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg
        from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
        from isaaclab_arena.scene.scene import Scene
        from isaaclab_arena.utils.pose import Pose

        from ...followers import arena_env
        from ...followers.arena_assets import robot_usd
        from ...followers.isaaclab_arena import load_task_spec
        from ...robots import ASSETS, get_robot
        from .usd_assets import scene_usds

        self.spec = spec = load_task_spec(TASK)
        profile = get_robot("b601rs")
        usd = str(robot_usd(ASSETS / "robots" / "b601rs" / "b601rs.xml"))
        embodiment = arena_env.TeleopEmbodiment(spec, profile, usd)
        fixed_jaw, moving_jaw = spec["robot"]["jaw_bodies"]
        bodies = arena_env.body_prim_paths(usd, {fixed_jaw, moving_jaw, spec["cameras"]["wrist"]["parent"]})

        paths = scene_usds(self.vessel)
        poses = initial_poses(self.vessel)
        identity = (0.0, 0.0, 0.0, 1.0)
        assets = list(arena_env.room_objects(spec))
        assets.append(Object(name="vessel", usd_path=str(paths["vessel"]), object_type=ObjectType.RIGID,
                             initial_pose=Pose(position_xyz=poses["vessel"][0], rotation_xyzw=poses["vessel"][1])))
        if "cap" in poses:
            assets.append(Object(name="cap", usd_path=str(paths["cap"]), object_type=ObjectType.RIGID,
                                 initial_pose=Pose(position_xyz=poses["cap"][0], rotation_xyzw=poses["cap"][1])))
        if paths["rack"] is not None:   # the pickup task's rack, turned as in that task
            w, x_, y_, z_ = geo.rack_spec()["quat_wxyz"]
            for name, (x, y) in (("left_rack", geo.LEFT), ("right_rack", geo.RIGHT)):
                assets.append(Object(name=name, usd_path=str(paths["rack"]), object_type=ObjectType.BASE,
                                     initial_pose=Pose(position_xyz=(float(x), float(y), geo.BENCH_Z),
                                                       rotation_xyzw=(x_, y_, z_, w))))
        if paths["holder"] is not None:
            assets.append(Object(name="tube_holder", usd_path=str(paths["holder"]), object_type=ObjectType.BASE,
                                 initial_pose=Pose(position_xyz=(*geo.HOLDER, geo.BENCH_Z), rotation_xyzw=identity)))
        assets.append(Object(name="beaker", usd_path=str(paths["beaker"]), object_type=ObjectType.RIGID,
                             initial_pose=Pose(position_xyz=(*geo.BEAKER, geo.BENCH_Z), rotation_xyzw=identity)))
        assets.append(Object(name="props", usd_path=str(paths["props"]), object_type=ObjectType.BASE,
                             initial_pose=Pose(position_xyz=(0.0, 0.0, 0.0), rotation_xyzw=identity)))
        self.has_cap = "cap" in poses
        scene = Scene(assets=assets)

        filters = ["{ENV_REGEX_NS}/vessel"] + (["{ENV_REGEX_NS}/cap"] if self.has_cap else [])
        sensors = {"contact_left": ContactSensorCfg(prim_path=bodies[fixed_jaw], filter_prim_paths_expr=filters),
                   "contact_right": ContactSensorCfg(prim_path=bodies[moving_jaw], filter_prim_paths_expr=filters)}
        if self.cameras_on:
            width, height = IMAGE_SIZE
            focal = 24.0
            vertical = 2 * focal * math.tan(math.radians(SCENE_CAMERA["fovy_deg"]) / 2)
            sensors["scene_camera"] = CameraCfg(
                prim_path="{ENV_REGEX_NS}/scene_camera", width=width, height=height, data_types=["rgb"],
                update_period=0.0,
                offset=CameraCfg.OffsetCfg(pos=SCENE_CAMERA["pos"],
                                           rot=look_at_xyzw(SCENE_CAMERA["pos"], SCENE_CAMERA["look_at"]),
                                           convention="opengl"),
                spawn=sim_utils.PinholeCameraCfg(focal_length=focal, horizontal_aperture=vertical * width / height,
                                                 clipping_range=(0.01, 10.0)))
            for name, (pos, target, fovy) in self.debug_cameras.items():
                vertical = 2 * focal * math.tan(math.radians(fovy) / 2)
                sensors[f"{name}_camera"] = CameraCfg(
                    prim_path=f"{{ENV_REGEX_NS}}/{name}_camera", width=width, height=height, data_types=["rgb"],
                    update_period=0.0, offset=CameraCfg.OffsetCfg(pos=tuple(pos), rot=look_at_xyzw(pos, target),
                                                                  convention="opengl"),
                    spawn=sim_utils.PinholeCameraCfg(focal_length=focal, horizontal_aperture=vertical * width / height,
                                                     clipping_range=(0.01, 10.0)))
            wrist = dict(spec["cameras"]["wrist"], resolution=list(IMAGE_SIZE))
            sensors["wrist_camera"] = arena_env.camera_cfg(bodies[wrist["parent"]] + "/wrist_camera", wrist)
            self.wrist_fovy = wrist["fovy_deg"]
        task_scene_cfg = configclass(type("EHSBenchSceneCfg", (), {
            "__annotations__": {name: type(cfg) for name, cfg in sensors.items()}, **sensors}))()
        decimation = round(1.0 / (CONTROL_HZ * PHYSICS_DT))

        def physics(env_cfg):
            from isaaclab.sim.spawners.materials.physics_materials_cfg import RigidBodyMaterialCfg

            env_cfg.sim.dt = PHYSICS_DT
            env_cfg.decimation = decimation
            env_cfg.sim.render_interval = decimation * 100000   # render only on request (render_images)
            env_cfg.episode_length_s = arena_env.EPISODE_LENGTH_S
            env_cfg.sim.physics_material = RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0)
            physx = env_cfg.sim.physics
            physx.solver_type = 1
            physx.max_position_iteration_count = 192
            physx.max_velocity_iteration_count = 1
            physx.bounce_threshold_velocity = 0.2
            physx.friction_offset_threshold = 0.01
            physx.friction_correlation_distance = 0.00625
            physx.gpu_max_rigid_contact_count = 2 ** 23
            physx.gpu_max_rigid_patch_count = 2 ** 23
            physx.gpu_collision_stack_size = 2 ** 28
            physx.gpu_max_num_partitions = 1
            base = spec["robot"]["base"]["pos"]
            env_cfg.viewer.eye = (base[0] - 0.9, base[1] - 0.7, base[2] + 0.6)
            env_cfg.viewer.lookat = (base[0] + 0.3, base[1] + 0.1, base[2])
            return env_cfg

        arena = IsaacLabArenaEnvironment(
            name=f"ehsbench_{CONTAINERS[self.vessel.container].noun}", embodiment=embodiment, scene=scene,
            task=arena_env.TeleopTask(task_scene_cfg, ""), env_cfg_callback=physics)
        builder = ArenaEnvBuilder(arena, ArenaEnvBuilderCfg(num_envs=1, solve_relations=False, device="cuda:0"))
        return builder.make_registered()

    # --- episode ------------------------------------------------------------------------------------------------

    def _write_pose(self, name: str, pos, quat_xyzw) -> None:
        import torch

        asset = self.scene[name]
        device = self.env.unwrapped.device
        pose = torch.tensor([[*(np.asarray(pos) + self.origin), *quat_xyzw]], dtype=torch.float32, device=device)
        ids = torch.tensor([0], device=device)
        asset.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
        asset.write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6, device=device), env_ids=ids)

    def _write_joints(self, q: np.ndarray) -> None:
        import torch

        device = self.env.unwrapped.device
        values = torch.tensor([list(q) + [q[-1]] * len(self.profile.gripper_mimic)], dtype=torch.float32,
                              device=device)
        ids = torch.tensor([0], device=device)
        self.robot.write_joint_position_to_sim_index(position=values, joint_ids=self.joint_ids, env_ids=ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(values), joint_ids=self.joint_ids,
                                                     env_ids=ids)

    def reset(self) -> None:
        import torch

        with torch.inference_mode():
            self.env.reset()
        self.targets = np.append(self.ready, 0.05)
        self.gripper_applied = 0.05
        self._write_joints(self.targets)
        for name, (pos, quat) in initial_poses(self.vessel).items():
            self._write_pose(name, pos, quat)
        self._write_pose("beaker", (*geo.BEAKER, geo.BENCH_Z), (0.0, 0.0, 0.0, 1.0))
        for _ in range(int(SETTLE_S / self.control_dt)):
            self.step(self.targets[:6], self.targets[6])
        self.t = 0.0
        if self.cameras_on and getattr(self, "_t_body_cam", None) is None:
            self._calibrate_wrist_camera()

    def step(self, arm_q, gripper: float) -> None:
        """One control step toward joint targets ``arm_q`` and gripper opening ``gripper`` (m per finger, 0 closed);
        the gripper target slews at the motor's max speed, as on the real arm."""
        import torch

        limit = self.gripper_speed * self.control_dt
        self.gripper_applied += float(np.clip(gripper - self.gripper_applied, -limit, limit))
        self.targets = np.append(np.asarray(arm_q, float), gripper)
        values = list(arm_q) + [self.gripper_applied] + [f * self.gripper_applied for _, f in
                                                         self.profile.gripper_mimic]
        env = self.env.unwrapped
        env.sim.set_setting("/physics/fabricUpdateTransformations", False)
        action = torch.tensor([values], dtype=torch.float32, device=env.device)
        with torch.inference_mode():
            self.env.step(action)
        self.t += self.control_dt

    def joint_positions(self) -> np.ndarray:
        return _t(self.robot.data.joint_pos)[0, self.joint_ids[:7]].cpu().numpy()

    # --- state ------------------------------------------------------------------------------------------------------

    def pose(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """(position, quaternion x y z w) of a rigid object, env frame."""
        data = self.scene[name].data
        return (_t(data.root_pos_w)[0].cpu().numpy() - self.origin, _t(data.root_quat_w)[0].cpu().numpy())

    def finger_forces(self) -> tuple[float, float]:
        """Largest finger contact force on the vessel and on the cap (N)."""
        on_vessel = on_cap = 0.0
        for name in ("contact_left", "contact_right"):
            matrix = _t(self.scene[name].data.force_matrix_w)[0]   # (bodies, filters, 3)
            norms = matrix.norm(dim=-1).max(dim=0).values.cpu().numpy()
            on_vessel = max(on_vessel, float(norms[0]))
            if self.has_cap:
                on_cap = max(on_cap, float(norms[1]))
        return on_vessel, on_cap

    def snapshot(self) -> Snapshot:
        vessel_pos, vessel_quat = self.pose("vessel")
        cap_pos = cap_quat = None
        if self.has_cap:
            cap_pos, cap_quat = self.pose("cap")
        on_vessel, on_cap = self.finger_forces()
        return Snapshot(self.t, vessel_pos, vessel_quat, cap_pos, cap_quat, self.pose("beaker")[0], on_vessel, on_cap)

    def render_images(self) -> dict[str, np.ndarray]:
        """Render now and return each camera's RGB image (H, W, 3) uint8."""
        if not self.cameras_on:
            return {}
        env = self.env.unwrapped
        env.sim.set_setting("/physics/fabricUpdateTransformations", True)
        env.sim.render()
        env.sim.render()   # twice: the first picks up the new transforms, the second the materials (RTX warmup)
        images = {}
        for name in ("scene", "wrist", *self.debug_cameras):
            camera = self.scene.sensors[f"{name}_camera"]
            camera.update(dt=0.0, force_recompute=True)
            images[name] = _t(camera.data.output["rgb"])[0, ..., :3].cpu().numpy()
        return images

    def _wrist_body_pose(self) -> np.ndarray:
        """The wrist camera's link pose (4x4, env frame), live from the articulation."""
        from scipy.spatial.transform import Rotation

        if not hasattr(self, "_wrist_body"):
            ids, _ = self.robot.find_bodies([self.spec["cameras"]["wrist"]["parent"]])
            self._wrist_body = ids[0]
        pose = _t(self.robot.data.body_link_pose_w)[0, self._wrist_body].cpu().numpy()   # x y z, qx qy qz qw
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = Rotation.from_quat(pose[3:7]).as_matrix(), pose[:3] - self.origin
        return T

    def _calibrate_wrist_camera(self) -> None:
        """Record the wrist camera's pose relative to its link, while the sensor's own readout is valid (at reset)."""
        from scipy.spatial.transform import Rotation

        self._t_body_cam = None
        self.render_images()
        view = self.camera_view("wrist")   # the sensor's readout
        T_cam = np.eye(4)
        T_cam[:3, :3], T_cam[:3, 3] = Rotation.from_quat(view.quat).as_matrix(), view.pos
        self._t_body_cam = np.linalg.inv(self._wrist_body_pose()) @ T_cam

    def camera_view(self, name: str) -> CameraView:
        """Where a camera is now. The wrist camera's pose comes from its link's live pose and its mount offset:
        the camera sensor's own pose readout stays at the reset pose while the arm moves (the images do not)."""
        if name == "wrist" and getattr(self, "_t_body_cam", None) is not None:
            T = self._wrist_body_pose() @ self._t_body_cam
            from scipy.spatial.transform import Rotation

            return CameraView(T[:3, 3], Rotation.from_matrix(T[:3, :3]).as_quat(), self.wrist_fovy, *IMAGE_SIZE)
        camera = self.scene.sensors[f"{name}_camera"]
        pos = _t(camera.data.pos_w)[0].cpu().numpy() - self.origin
        quat = _t(camera.data.quat_w_opengl)[0].cpu().numpy()
        fovy = SCENE_CAMERA["fovy_deg"] if name == "scene" else self.wrist_fovy
        return CameraView(pos, quat, fovy, *IMAGE_SIZE)

    def close(self) -> None:
        self.env.close()
        self.app.close()
