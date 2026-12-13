"""The EHSBench rig as a registered Isaac Lab Arena embodiment, ``ehsbench_bimanual_b601rs``: two B601-RS arms and the
four C270 cameras (top, both wrists, side).

Environment YAMLs name it by registry name, as RoboLab's name ``droid_abs_joint_pos``. Constructing it converts the
robot's MJCF (once, then cached), so construct it only after Isaac Sim has started, as Arena's runners do; importing
this module does not need it. The world frame is the table frame of ehsbench.rig. task.json (b601rs_pickup) gives the
drives and the wrist camera's mount; its quaternions are w x y z, Arena's and Isaac Lab's x y z w.
"""

from __future__ import annotations

import math
import os
from dataclasses import MISSING

import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg, SceneEntityCfg
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass
from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

from isaaclab_arena.assets.register import register_asset
from isaaclab_arena.embodiments.embodiment_base import EmbodimentBase
from isaaclab_arena.utils.cameras import ArenaCameraCfg
from isaaclab_arena.utils.pose import Pose

from .. import rig, robot
from .mdp import DRIVEN, B601RSArmActionCfg


def arm_prim(arm: str) -> str:
    return "{ENV_REGEX_NS}/" + f"{arm}_arm"


def xyzw(q_wxyz) -> tuple[float, float, float, float]:
    w, x, y, z = (float(v) for v in q_wxyz)
    return (x, y, z, w)


def body_prim_paths(usd_path: str, names, arm: str) -> dict[str, str]:
    """Paths of the rigid bodies called ``names`` under one arm's prim, read from the robot's USD."""
    from pxr import Usd, UsdPhysics

    stage = Usd.Stage.Open(usd_path)
    root = stage.GetDefaultPrim().GetPath()
    found = {}
    for prim in stage.Traverse():
        if prim.GetName() in names and prim.HasAPI(UsdPhysics.RigidBodyAPI):
            found[prim.GetName()] = arm_prim(arm) + str(prim.GetPath())[len(str(root)):]
    missing = set(names) - set(found)
    assert not missing, f"Bodies {sorted(missing)} are not in {usd_path}"
    return found


# task.json's drives (kp 998, kv 2.7, armature 0.028) are underdamped once PhysX applies the 2.94 N.m effort limit:
# damping ratio ~0.28, 10-20 % overshoot and joint speeds of twice the commanded one. Raise each joint's damping to
# this ratio. 0 keeps task.json's gains exactly (env EHSBENCH_DRIVE_ZETA=0).
DRIVE_DAMPING_RATIO = float(os.environ.get("EHSBENCH_DRIVE_ZETA", "0.9"))
# The arm's links ignore gravity, as under a gravity-compensating controller: the real arm's RobStride motors hold
# their position targets against the arm's weight, while these PD drives (task.json's gains) let the pinch point
# sag ~17 mm at a reach over the rack (joints 3 and 4 ~1.2 degrees low, measured). What the grippers hold still
# weighs on the arm through the contacts. EHSBENCH_ARM_GRAVITY=1 turns gravity back on.
ARM_GRAVITY = os.environ.get("EHSBENCH_ARM_GRAVITY", "0") == "1"
SOLVER_ITERATIONS = int(os.environ.get("EHSBENCH_SOLVER_ITERS", "16"))  # PhysX position iterations of the arm
LINK_INERTIA = 0.007  # kg m^2, the arm links' share of the effective inertia at a joint (the gripper's is ~0)


def drive_damping(joint: dict) -> float:
    """MuJoCo's kv plus the joint's own damping, raised to DRIVE_DAMPING_RATIO if that is lower. Every driven joint,
    the gripper's included, counts LINK_INERTIA: the gripper drive was validated in PhysX with it."""
    actuator = joint["actuator"]
    damping = actuator["kv"] + joint.get("damping", 0.0)
    inertia = joint.get("armature", 0.0) + LINK_INERTIA
    return max(damping, 2.0 * DRIVE_DAMPING_RATIO * math.sqrt(actuator["kp"] * inertia))


def arm_articulation_cfg(arm: str, spec: dict, usd_path: str) -> ArticulationCfg:
    """One B601-RS, fixed base at its mount on the table, with the drives task.json gives."""
    mount = rig.MOUNTS[arm]
    joints = {joint["name"]: joint for joint in spec["robot"]["joints"]}
    actuators = {}
    for name in DRIVEN:
        joint = joints[name]
        actuator = joint["actuator"]
        actuators[name] = ImplicitActuatorCfg(
            joint_names_expr=[name],
            stiffness=actuator["kp"],
            damping=drive_damping(joint),
            effort_limit_sim=max(abs(v) for v in actuator["force_range"]),
            armature=joint.get("armature", 0.0),
        )
    ready = dict(zip(robot.JOINTS, list(rig.HOME_Q[arm]) + [robot.GRIPPER_OPEN]))
    ready.update({name: factor * robot.GRIPPER_OPEN for name, factor in robot.GRIPPER_MIMIC})
    return ArticulationCfg(
        prim_path=arm_prim(arm),
        spawn=sim_utils.UsdFileCfg(
            usd_path=usd_path,
            activate_contact_sensors=True,
            rigid_props=PhysxRigidBodyCfg(disable_gravity=not ARM_GRAVITY, max_depenetration_velocity=1.0),
            articulation_props=[PhysxArticulationCfg(
                enabled_self_collisions=False, solver_position_iteration_count=SOLVER_ITERATIONS,
                solver_velocity_iteration_count=1)],
        ),
        init_state=ArticulationCfg.InitialStateCfg(pos=mount.base_xyz, rot=xyzw(mount.base_quat_wxyz),
                                                   joint_pos=ready),
        actuators=actuators,
        soft_joint_pos_limit_factor=1.0,
    )


@configclass
class BimanualSceneCfg:
    left_arm: ArticulationCfg = MISSING
    right_arm: ArticulationCfg = MISSING


@configclass
class BimanualActionsCfg:
    left_arm_joints: B601RSArmActionCfg = MISSING
    right_arm_joints: B601RSArmActionCfg = MISSING


@configclass
class PolicyObservationsCfg(ObservationGroupCfg):
    left_joint_pos = ObservationTermCfg(func=mdp.joint_pos, params={"asset_cfg": SceneEntityCfg("left_arm")})
    right_joint_pos = ObservationTermCfg(func=mdp.joint_pos, params={"asset_cfg": SceneEntityCfg("right_arm")})

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class ObservationsCfg:
    policy: PolicyObservationsCfg = PolicyObservationsCfg()


@configclass
class C270CamerasCfg(ArenaCameraCfg):
    """The rig's four C270s. Arena observes each as ``camera_obs/<name>_rgb`` when cameras are enabled."""

    top_camera: CameraCfg = MISSING
    left_wrist_camera: CameraCfg = MISSING
    right_wrist_camera: CameraCfg = MISSING
    side_camera: CameraCfg = MISSING


def jaw_and_wrist_prims(usd_path: str, spec: dict) -> dict[str, dict[str, str]]:
    """Per arm, the prim paths of the gripper's two jaw bodies (``fixed``, ``moving``) and the wrist camera's link
    (``wrist``)."""
    fixed_jaw, moving_jaw = spec["robot"]["jaw_bodies"]
    wrist = spec["cameras"]["wrist"]["parent"]
    prims = {}
    for arm in rig.ARMS:
        bodies = body_prim_paths(usd_path, {fixed_jaw, moving_jaw, wrist}, arm)
        prims[arm] = {"fixed": bodies[fixed_jaw], "moving": bodies[moving_jaw], "wrist": bodies[wrist]}
    return prims


def rig_usd_and_drives() -> tuple[str, dict]:
    """The robot's USD (converted from its MJCF on first use) and task.json's drives."""
    from .robot_assets import load_task_spec, robot_usd

    return str(robot_usd(robot.MJCF)), load_task_spec(robot.DRIVES_TASK)


@register_asset
class BimanualB601RSEmbodiment(EmbodimentBase):
    """Two B601-RS arms (``left_arm``, ``right_arm``: rig.MOUNTS), fixed bases, absolute joint-position control, and
    the four C270s.

    Action (14): for the left arm then the right, robot.JOINTS (joint1..joint6 rad, joint7 the gripper as one
    finger's travel in m), absolute targets (mdp.B601RSArmAction: the gripper slews at the motor's top speed, the
    mimic fingers follow it, and the arms hold rig.HOME_Q while an episode settles). Observations: the ``policy``
    group has both arms' joint positions; with cameras, ``camera_obs`` has ``top_camera_rgb``,
    ``left_wrist_camera_rgb``, ``right_wrist_camera_rgb`` and ``side_camera_rgb``. Two independent articulation
    roots, as Arena allows for bimanual embodiments.
    """

    registry_name = "ehsbench_bimanual_b601rs"
    tags = ["embodiment", "ehsbench"]

    def __init__(self, enable_cameras: bool = False, **kwargs):
        super().__init__(enable_cameras=enable_cameras, initial_pose=None, **kwargs)
        usd_path, spec = rig_usd_and_drives()
        self.scene_config = BimanualSceneCfg(left_arm=arm_articulation_cfg("left", spec, usd_path),
                                             right_arm=arm_articulation_cfg("right", spec, usd_path))
        prims = jaw_and_wrist_prims(usd_path, spec)
        mount = spec["cameras"]["wrist"]
        fixed = {camera.name: fixed_camera_cfg(camera) for camera in rig.FIXED_CAMERAS}
        self.camera_config = C270CamerasCfg(
            top_camera=fixed["top"], side_camera=fixed["side"],
            **{f"{arm}_wrist_camera": wrist_camera_cfg(prims[arm]["wrist"] + "/c270", mount) for arm in rig.ARMS})
        gripper = next(j for j in spec["robot"]["joints"] if j["name"] == robot.GRIPPER_JOINT)
        self.action_config = BimanualActionsCfg(**{
            f"{arm}_arm_joints": B601RSArmActionCfg(asset_name=f"{arm}_arm", arm=arm,
                                                    gripper_speed=float(gripper["actuator"]["max_speed"]))
            for arm in rig.ARMS})
        self.observation_config = ObservationsCfg()

    def get_scene_key(self) -> str:
        return "left_arm"

    def get_initial_pose(self) -> Pose:
        return Pose(position_xyz=(0.0, 0.0, 0.0), rotation_xyzw=(0.0, 0.0, 0.0, 1.0))


def pinhole(vfov_deg: float, width: int, height: int):
    focal_length = 24.0
    vertical_aperture = 2.0 * focal_length * math.tan(math.radians(vfov_deg) / 2.0)
    return sim_utils.PinholeCameraCfg(focal_length=focal_length, horizontal_aperture=vertical_aperture * width / height,
                                      vertical_aperture=vertical_aperture, clipping_range=(0.01, 10.0))


def rtx_renderer_cfg():
    """Isaac RTX with translucency, so the glass and the liquid in it render as they do through the real C270s."""
    from isaaclab_physx.renderers.isaac_rtx_renderer_cfg import IsaacRtxRendererCfg, IsaacRtxRendererGlobalSettingsCfg

    return IsaacRtxRendererCfg(global_settings=IsaacRtxRendererGlobalSettingsCfg(enable_translucency=True))


def wrist_camera_cfg(prim_path: str, mount: dict) -> CameraCfg:
    """A C270 on the wrist, at the camera mount task.json gives (its pose in the link frame, OpenGL convention)."""
    width, height = rig.C270_RESOLUTION
    return CameraCfg(
        prim_path=prim_path, update_period=0.0, width=width, height=height, data_types=["rgb"],
        offset=CameraCfg.OffsetCfg(pos=tuple(mount["pos"]), rot=xyzw(mount["quat_wxyz"]), convention="opengl"),
        spawn=pinhole(rig.C270_VFOV_DEG, width, height), renderer_cfg=rtx_renderer_cfg())


def fixed_camera_cfg(camera: rig.FixedCamera) -> CameraCfg:
    """A C270 on a stand, looking from ``camera.pos`` at ``camera.look_at`` (table frame)."""
    from scipy.spatial.transform import Rotation

    width, height = rig.C270_RESOLUTION
    quat = Rotation.from_matrix(rig.look_at_matrix(camera.pos, camera.look_at)).as_quat()
    return CameraCfg(
        prim_path="{ENV_REGEX_NS}/" + f"{camera.name}_camera", update_period=0.0, width=width, height=height,
        data_types=["rgb"],
        offset=CameraCfg.OffsetCfg(pos=tuple(camera.pos), rot=tuple(float(v) for v in quat), convention="opengl"),
        spawn=pinhole(rig.C270_VFOV_DEG, width, height), renderer_cfg=rtx_renderer_cfg())
