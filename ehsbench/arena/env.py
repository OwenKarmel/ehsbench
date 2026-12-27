"""The EHSBench environment in Isaac Lab Arena: one task's scene, the bimanual rig, seeded episodes.

    env = EHSBenchEnv("open_tube", headless=True)     # starts Isaac Sim (once per process), builds the scene
    state = env.reset(seed=3)                          # the seed's layout, arms at rig.HOME_Q, settled
    result = env.step(action)                          # one 30 Hz control step; action: see ACTION below
    result.state, result.success, result.done          # tasks.SceneState (table frame), the task's success term
    result.score, result.reward, result.scoring       # cumulative total, step delta and component snapshot
    env.images()                                       # {camera: RGB (480, 640, 3) uint8} for rig.CAMERAS

ACTION (14): the left arm's robot.JOINTS (joint1..joint6 in rad, then the gripper joint7 as one finger's travel in
m, 0 closed to 0.05 open), then the right arm's. Absolute joint targets, the order and units of a bimanual
B601-RS follower (LeRobot's bi_* robots, vr-leader-bench's leader arms); the gripper target slews at the motor's
top speed, as on the real arm. Cartesian control and IK belong to the harness (ehsbench.kinematics plans for it).

The world frame is the table frame of ehsbench.rig. PhysX runs at 240 Hz (TGS, the SDF thread's iteration counts,
validated by vr-leader-bench's tools/check_cap_thread_isaac.py) under 30 Hz control. Cameras render only when
images are asked for. The Arena task (arena/task.py) ends an episode on success (tasks.success) or at the task's
time limit; after that, call reset before stepping again.
"""

from __future__ import annotations

import os
import weakref
from dataclasses import dataclass

import numpy as np

from .. import geometry as geo
from .. import rig, robot
from ..scoring import EpisodeScore, EpisodeScorer
from ..tasks import TASKS, ArmState, BodyState, Layout, SceneState, TaskSpec, sample_layout, success

PHYSICS_DT = 1.0 / float(os.environ.get("EHSBENCH_PHYSICS_HZ", "240"))
SOLVER_POSITION_ITERATIONS = int(os.environ.get("EHSBENCH_SCENE_SOLVER_ITERS", "192"))
CONTROL_HZ = rig.CONTROL_HZ
SETTLE_S = 0.5
ACTION_SIZE = 2 * len(robot.JOINTS)


def _t(value):
    return value.torch if hasattr(value, "torch") else value


def _np(value) -> np.ndarray:
    return _t(value).detach().cpu().numpy()


@dataclass
class StepResult:
    state: SceneState
    success: bool
    """The task's success term held this step (the episode then ended)."""
    terminated: bool
    truncated: bool
    """The task's time limit ran out."""
    scoring: EpisodeScore | None = None
    reward: float = 0.0
    """Change in score since the preceding control step."""

    @property
    def score(self) -> float:
        return self.scoring.total if self.scoring is not None else float(self.success)

    @property
    def done(self) -> bool:
        return self.terminated or self.truncated


class EHSBenchEnv:
    def __init__(self, task: str | TaskSpec, *, liquid: str | None = None, headless: bool = True,
                 cameras: bool = True, device: str = "cuda:0", app=None, contact_audit: bool = False):
        """``liquid``: none, clear or colored, instead of the task's own. ``app``: a running Isaac Sim app to reuse."""
        self.spec = TASKS[task] if isinstance(task, str) else task
        self.realtime = None
        self.liquid = liquid or self.spec.liquid
        self.cameras_on = cameras
        self.contact_audit = contact_audit
        if app is None:
            from isaaclab.app import AppLauncher

            kit_args = []
            visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
            if visible.isdigit():   # render on the pinned GPU only
                kit_args = [f"--/renderer/activeGpu={visible}", "--/renderer/multiGpu/enabled=false"]
            if os.environ.get("EHSBENCH_REALTIME"):
                # One GPU scene has little CPU physics work. Run it on the
                # submitting thread to avoid a worker handoff on every fetch.
                kit_args.append("--/persistent/physics/numThreads=0")
            app = AppLauncher(headless=headless, enable_cameras=cameras, device=device,
                              kit_args=" ".join(kit_args)).app
            if headless and cameras and os.environ.get("EHSBENCH_REALTIME"):
                try:
                    from isaac_sim_accelerator.control import pause_hidden_viewport
                except ModuleNotFoundError as exc:
                    if exc.name != "isaac_sim_accelerator":
                        raise
                else:
                    pause_hidden_viewport()
        self.app = app
        import carb

        carb.settings.get_settings().set("/rtx/translucency/enabled", True)   # plastic, glass and liquids
        self.layout: Layout = sample_layout(self.spec, 0)
        self._pre_reset_state: SceneState | None = None
        self.env = self._build(device)
        base = self.env.unwrapped
        base._ehsbench = self
        self.scene = base.scene
        self.origin = _np(self.scene.env_origins)[0]
        self.control_dt = float(base.step_dt)
        self.t = 0.0
        self.arms = {arm: self.scene[f"{arm}_arm"] for arm in rig.ARMS}
        self.ik = {arm: rig.arm_ik(arm) for arm in rig.ARMS}
        names = list(robot.JOINTS) + [name for name, _ in robot.GRIPPER_MIMIC]
        self.joint_ids = {arm: list(art.find_joints(names, preserve_order=True)[0]) for arm, art in self.arms.items()}
        self.home = home_action()
        self.targets = self.home.copy()
        self.gripper_applied = {arm: robot.GRIPPER_CLOSED for arm in rig.ARMS}
        self.seal = None
        if self.spec.seal_torque_nm:
            from .tight_cap import Seal
            self.seal = Seal(self)
        if directory := os.environ.get("EHSBENCH_REALTIME"):
            from .realtime import Realtime

            self.realtime = Realtime(self, directory)

    # --- build ----------------------------------------------------------------------------------------------------

    def _objects(self) -> dict[str, str]:
        """Scene name -> the USD key (assets.scene_usds) of every rigid object this task has."""
        objects = {"vessel": "vessel", "cap": "cap", "beaker": "beaker"}
        if self.spec.vessel == "tube_50ml":
            if self.spec.capability == "pick_place":
                objects.update(source_rack="rack", destination_rack="rack")
            else:
                objects["rack"] = "rack"
        elif self.spec.capability == "pick_place":
            objects.update(source_square="tape_square", destination_square="tape_square")
        return objects

    def _build(self, device: str):
        from isaaclab.sensors import ContactSensorCfg
        from isaaclab.utils import configclass
        from isaaclab_arena.assets.object import Object
        from isaaclab_arena.assets.object_type import ObjectType
        from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
        from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg
        from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
        from isaaclab_arena.scene.scene import Scene
        from isaaclab_arena.utils.pose import Pose

        from . import embodiment as emb
        from .assets import scene_usds
        from .robot_assets import load_task_spec, robot_usd
        from .task import EHSBenchTask

        self.drives = drives = load_task_spec(robot.DRIVES_TASK)
        usd = str(robot_usd(robot.MJCF, pads=bool(self.spec.seal_torque_nm)))
        embodiment = emb.BimanualB601RSEmbodiment(drives, usd)
        fixed_jaw, moving_jaw = drives["robot"]["jaw_bodies"]
        wrist = drives["cameras"]["wrist"]

        paths = scene_usds(self.spec, self.liquid)
        assets = list(emb.room_objects())
        poses = self._layout_poses(self.layout)
        for name, key in self._objects().items():
            pos, quat = poses[name]
            assets.append(Object(name=name, usd_path=str(paths[key]), object_type=ObjectType.RIGID,
                                 initial_pose=Pose(position_xyz=pos, rotation_xyzw=quat)))
        assets.append(Object(name="props", usd_path=str(paths["props"]), object_type=ObjectType.BASE,
                             initial_pose=Pose(position_xyz=(0.0, 0.0, 0.0), rotation_xyzw=(0.0, 0.0, 0.0, 1.0))))
        scene = Scene(assets=assets)

        filters = ["{ENV_REGEX_NS}/vessel", "{ENV_REGEX_NS}/cap"]
        sensors = {}
        if self.contact_audit:
            # Separate views leave the two object filters used for control unchanged.
            # Each view observes one body against the opposite arm.
            from .contact_audit import CROSS_LINKS as names
            if (fixed_jaw, moving_jaw) != names[-2:]:
                raise ValueError("The contact audit requires B601-RS jaw bodies in fixed, moving order")
            left = emb.body_prim_paths(usd, names, "left")
            right = emb.body_prim_paths(usd, names, "right")
            for name in names:
                sensors[f"cross_{name}"] = ContactSensorCfg(
                    prim_path=left[name], filter_prim_paths_expr=[right[other] for other in names])
        for arm in rig.ARMS:
            bodies = emb.body_prim_paths(usd, {fixed_jaw, moving_jaw, wrist["parent"]}, arm)
            for jaw, body in (("fixed", fixed_jaw), ("moving", moving_jaw)):
                sensors[f"{arm}_contact_{jaw}"] = ContactSensorCfg(prim_path=bodies[body],
                                                                   filter_prim_paths_expr=filters)
            if self.cameras_on:
                sensors[f"{arm}_wrist_camera"] = emb.wrist_camera_cfg(bodies[wrist["parent"]] + "/c270", wrist)
        if self.cameras_on:
            for camera in rig.FIXED_CAMERAS:
                sensors[f"{camera.name}_camera"] = emb.fixed_camera_cfg(camera)
        task_scene_cfg = configclass(type("EHSBenchSceneCfg", (), {
            "__annotations__": {name: type(cfg) for name, cfg in sensors.items()}, **sensors}))()
        decimation = round(1.0 / (CONTROL_HZ * PHYSICS_DT))

        def physics(env_cfg):
            from isaaclab.sim.spawners.materials.physics_materials_cfg import RigidBodyMaterialCfg

            env_cfg.sim.dt = PHYSICS_DT
            env_cfg.decimation = decimation
            env_cfg.sim.render_interval = decimation * 100000   # render only on request (images)
            env_cfg.sim.physics_material = RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0)
            physx = env_cfg.sim.physics
            physx.solver_type = 1
            physx.max_position_iteration_count = SOLVER_POSITION_ITERATIONS
            physx.max_velocity_iteration_count = 1
            physx.bounce_threshold_velocity = 0.2
            physx.friction_offset_threshold = 0.01
            physx.friction_correlation_distance = 0.00625
            physx.gpu_max_rigid_contact_count = 2 ** 23
            physx.gpu_max_rigid_patch_count = 2 ** 23
            physx.gpu_collision_stack_size = 2 ** 28
            physx.gpu_max_num_partitions = 1
            env_cfg.viewer.eye = (-0.75, -0.85, 0.75)
            env_cfg.viewer.lookat = (0.30, 0.0, 0.05)
            return env_cfg

        # Gym retains registered task configurations even after closing their
        # scenes. A strong reference here keeps that task's GPU views alive.
        owner = weakref.ref(self)

        def success_term(env):
            import torch

            bench = owner()
            if bench is None:
                raise RuntimeError("EHSBench scene has already been released")
            # The streaming control path may already have read this
            # terminal tick. Arena still records the success event itself.
            if bench._success_snapshot is not None:
                return bench._success_snapshot
            return torch.tensor([bench._measure_success()], dtype=torch.bool, device=env.device)

        self._success_snapshot = None
        self._success_term = success_term
        task = EHSBenchTask(self.spec.id, task_scene_cfg, success_term, self.spec.episode_length_s + SETTLE_S,
                            self.spec.instruction)
        arena = IsaacLabArenaEnvironment(name=f"ehsbench_{self.spec.id}", embodiment=embodiment, scene=scene,
                                         task=task, env_cfg_callback=physics)
        builder = ArenaEnvBuilder(arena, ArenaEnvBuilderCfg(num_envs=1, solve_relations=False, device=device))
        return builder.make_registered()

    # --- layout -------------------------------------------------------------------------------------------------

    def _layout_poses(self, layout: Layout) -> dict[str, tuple[tuple, tuple]]:
        """Start poses (position, quaternion x y z w), table frame, of every rigid object for ``layout``."""
        from scipy.spatial.transform import Rotation

        def yaw_quat(yaw):
            return tuple(float(v) for v in Rotation.from_euler("z", yaw).as_quat())

        g = geo.VESSELS[self.spec.vessel]
        start = np.asarray(layout.vessel_pos, float)
        poses = {"vessel": (tuple(start), yaw_quat(layout.vessel_yaw)),
                 # seated: the cap mesh is phased for zero relative yaw
                 "cap": (tuple(start + (0.0, 0.0, g.seated_cap_z)), yaw_quat(layout.vessel_yaw)),
                 "beaker": ((*_prop("beaker"), 0.0), yaw_quat(0.0))}
        for name, rack in layout.racks.items():
            key = "rack" if name == "rack" else f"{name}_rack"
            poses[key] = ((rack.x, rack.y, 0.0), yaw_quat(rack.yaw))
        for name, square in layout.squares.items():
            poses[f"{name}_square"] = ((square.x, square.y, 0.0), yaw_quat(square.yaw))
        return {k: (tuple(map(float, p)), q) for k, (p, q) in poses.items()}

    # --- episode ------------------------------------------------------------------------------------------------

    def _write_pose(self, name: str, pos, quat_xyzw) -> None:
        import torch

        asset = self.scene[name]
        device = self.env.unwrapped.device
        pose = torch.tensor([[*(np.asarray(pos) + self.origin), *quat_xyzw]], dtype=torch.float32, device=device)
        ids = torch.tensor([0], device=device)
        asset.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
        asset.write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6, device=device), env_ids=ids)

    def _write_joints(self, targets: np.ndarray) -> None:
        import torch

        device = self.env.unwrapped.device
        ids = torch.tensor([0], device=device)
        for i, arm in enumerate(rig.ARMS):
            q = targets[7 * i:7 * i + 7]
            values = torch.tensor([list(q) + [q[-1] * f for _, f in robot.GRIPPER_MIMIC]], dtype=torch.float32,
                                  device=device)
            art = self.arms[arm]
            art.write_joint_position_to_sim_index(position=values, joint_ids=self.joint_ids[arm], env_ids=ids)
            art.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(values), joint_ids=self.joint_ids[arm],
                                                  env_ids=ids)

    def reset(self, seed: int = 0, layout: Layout | None = None) -> SceneState:
        """Start episode ``seed``: its layout (tasks.sample_layout, or ``layout``), both arms at rig.HOME_Q with the grippers
        closed, every object at rest."""
        import torch

        self.layout = layout or sample_layout(self.spec, seed)
        with torch.inference_mode():
            self.env.reset()
        self.targets = self.home.copy()
        self.gripper_applied = {arm: robot.GRIPPER_CLOSED for arm in rig.ARMS}
        self._write_joints(self.targets)
        for name, (pos, quat) in self._layout_poses(self.layout).items():
            self._write_pose(name, pos, quat)
        if self.seal:
            self.seal.reset()
        # The settle steps are control steps of the episode (Arena's progress tracker counts every one); the task's
        # time limit includes them (SETTLE_S).
        for _ in range(int(SETTLE_S * CONTROL_HZ)):
            self._step_physics(self.targets)
        self.t = 0.0
        self._pre_reset_state = None
        initial = self.state()
        self.scorer = EpisodeScorer(self.spec, self.layout, initial)
        return initial

    def _step_physics(self, action: np.ndarray, *, control=False):
        if self.seal is None:
            return self._advance(action, control=control)
        # Both Arena and the accelerated loop call sim.step once per physics substep.
        sim = self.env.unwrapped.sim
        step = sim.step
        previous = vars(sim).get("step")

        def advance(*args, **kwargs):
            if self.realtime is None:
                self.seal.update()
            else:
                self.realtime.update_seal(self.seal)
            return step(*args, **kwargs)

        sim.step = advance
        try:
            return self._advance(action, control=control)
        except BaseException:
            if self.realtime is not None:
                self.realtime.finish_readback()
            raise
        finally:
            if previous is None:
                del sim.step
            else:
                sim.step = previous

    def _advance(self, action: np.ndarray, *, control=False):
        import torch

        values = []
        for i, arm in enumerate(rig.ARMS):
            limit = self.arms[arm].cfg.actuators[robot.GRIPPER_JOINT].velocity_limit_sim * self.control_dt
            q = action[7 * i:7 * i + 7]
            grip = self.gripper_applied[arm] + float(np.clip(q[6] - self.gripper_applied[arm], -limit, limit))
            self.gripper_applied[arm] = grip
            values += list(q[:6]) + [grip] + [f * grip for _, f in robot.GRIPPER_MIMIC]
        env = self.env.unwrapped
        env.sim.set_setting("/physics/fabricUpdateTransformations", False)
        with torch.inference_mode():
            command = torch.tensor([values], dtype=torch.float32, device=env.device)
            if self.realtime is not None:
                if control:
                    return self.realtime.control_step(command)
                return self.realtime.step(self.env, command)
            return self.env.step(command)

    def step(self, action) -> StepResult:
        """One control step toward the absolute joint targets ``action`` (ACTION, 14 values)."""
        action = np.asarray(action, float)
        assert action.shape == (ACTION_SIZE,), f"action must have {ACTION_SIZE} values, got {action.shape}"
        # Slew the commanded position too, so the drive does not chase a distant VR target.
        limit = np.array([[self.arms[side].cfg.actuators[name].velocity_limit_sim
                           for name in robot.ARM_JOINTS] for side in rig.ARMS]) * self.control_dt
        applied = self.targets.reshape(-1, 7)
        requested = action.reshape(-1, 7)
        applied[:, :6] += np.clip(requested[:, :6] - applied[:, :6], -limit, limit)
        applied[:, 6] = requested[:, 6]
        _, _, terminated, truncated, _ = self._step_physics(self.targets, control=True)
        self.t += self.control_dt
        terminated = bool(_np(terminated).reshape(-1)[0])
        truncated = bool(_np(truncated).reshape(-1)[0])
        won = False
        if terminated:
            manager = self.env.unwrapped.termination_manager
            won = "success" in manager.active_terms and bool(_np(manager.get_term("success")).reshape(-1)[0])
        # Arena resets a finished episode inside step: report the state it ended in.
        if self.realtime is not None and self._pre_reset_state is not None and not (terminated or truncated):
            # The success term just read the full state, before the control clock advanced.
            state = self._pre_reset_state
            state.t = self.t
        else:
            state = self._pre_reset_state if (terminated or truncated) and self._pre_reset_state else self.state()
        before = self.scorer.score.total
        score = self.scorer.update(state, success=won)
        return StepResult(state, won, terminated, truncated, score, score.total - before)

    # --- state ----------------------------------------------------------------------------------------------------

    def body(self, name: str) -> BodyState:
        data = self.scene[name].data
        return BodyState(_np(data.root_pos_w)[0] - self.origin, _np(data.root_quat_w)[0], _np(data.root_lin_vel_w)[0])

    def _contacts(self, arm: str) -> dict[str, tuple[float, float]]:
        """Per object (vessel, cap), the largest contact force on each finger (N)."""
        forces = []
        for jaw in ("fixed", "moving"):
            matrix = _t(self.scene[f"{arm}_contact_{jaw}"].data.force_matrix_w)[0]   # (bodies, filters, 3)
            forces.append(matrix.norm(dim=-1).max(dim=0).values.cpu().numpy())
        return {name: (float(forces[0][k]), float(forces[1][k])) for k, name in enumerate(("vessel", "cap"))}

    def _measure_success(self) -> bool:
        """Evaluate the task once and keep the final visible state across autoreset."""
        state = self._read_state()
        self._pre_reset_state = state
        return success(state, self.layout, self.spec)

    def _read_state(self) -> SceneState:
        if self.realtime is not None:
            return self.realtime.read(self)
        arms = {}
        for arm, art in self.arms.items():
            q = _np(art.data.joint_pos)[0, self.joint_ids[arm][:7]]
            pos, rot = self.ik[arm].fk(q[:6])
            arms[arm] = ArmState(q=q[:6], gripper=float(q[6]), gripper_target=float(self.targets[7 * rig.ARMS.index(arm) + 6]),
                                 pinch_pos=pos, pinch_rot=rot, contacts=self._contacts(arm))
        objects = {name: self.body(name) for name in self._objects()}
        return SceneState(self.t, arms, objects)

    def state(self) -> SceneState:
        """Where everything is now (table frame), the arms' measured joints and pinch points, the finger contacts."""
        return self._read_state()

    def images(self, cameras=rig.CAMERAS) -> dict[str, np.ndarray]:
        """Return an owned (480, 640, 3) uint8 RGB snapshot for each camera."""
        if not self.cameras_on:
            return {}
        env = self.env.unwrapped
        env.sim.set_setting("/physics/fabricUpdateTransformations", True)
        env.sim.render()
        env.sim.render()   # twice: the first picks up the new transforms, the second the materials (RTX warm-up)
        cameras = tuple(cameras)
        sensors = [self.scene.sensors[f"{name}_camera"] for name in cameras]
        # Prepare all wrist and fixed poses before RTX pumps Kit. All C270
        # views have the same dimensions. Take one owned host snapshot so
        # the JPEG worker can read it while the next tick is in flight.
        batch = sensors and getattr(type(sensors[0]), "update_batch", None)
        if (self.realtime is not None and batch and len(set(cameras)) == len(cameras)
                and all(getattr(c, "supports_batch_update", False) and c.cfg.update_period == 0 for c in sensors)):
            import torch

            batch(sensors, dt=0.0)
            snapshot = _np(torch.stack([_t(c.data.output["rgb"])[0, ..., :3] for c in sensors]))
            return dict(zip(cameras, snapshot))
        images = {}
        for name, camera in zip(cameras, sensors):
            camera.update(dt=0.0, force_recompute=True)
            rgb = _t(camera.data.output["rgb"])[0, ..., :3]
            images[name] = rgb.detach().to("cpu", copy=True).numpy()
        return images

    def close(self, *, exit_code: int = 0) -> None:
        if self.realtime is not None:
            self.realtime.close()
        self.env.close()
        if exit_code:
            self.app.close(exit_code=exit_code)
        else:
            self.app.close()


def _prop(name: str) -> tuple[float, float]:
    from ..tasks import PROPS

    return PROPS[name]


def home_action() -> np.ndarray:
    """Both arms at rig.HOME_Q with the grippers closed."""
    return np.concatenate([np.append(rig.HOME_Q[arm], robot.GRIPPER_CLOSED) for arm in rig.ARMS])


def arm_slice(arm: str) -> slice:
    i = rig.ARMS.index(arm)
    return slice(7 * i, 7 * i + 7)
