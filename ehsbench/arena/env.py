"""Isaac Lab Arena pieces of the EHSBench scene: the B601-RS embodiment, a no-termination task, cameras, the room.

Import only after Isaac Sim has started (arena/sim.py does this). Poses come from task.json, whose world frame is the
environment frame here; task.json quaternions are w x y z, Arena's and Isaac Lab's are x y z w.
"""

from __future__ import annotations

import math
import os
from dataclasses import MISSING

import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass
from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

from isaaclab_arena.assets.object import Object
from isaaclab_arena.assets.object_type import ObjectType
from isaaclab_arena.embodiments.embodiment_base import EmbodimentBase
from isaaclab_arena.tasks.no_task import NoTask
from isaaclab_arena.utils.pose import Pose

from .. import robot
from ..paths import ASSETS

ROBOT_PRIM = "{ENV_REGEX_NS}/Robot"
EPISODE_LENGTH_S = 1.0e6  # the caller ends episodes, never the env


def xyzw(q_wxyz) -> tuple[float, float, float, float]:
    w, x, y, z = (float(v) for v in q_wxyz)
    return (x, y, z, w)


def body_prim_paths(usd_path: str, names) -> dict[str, str]:
    """Paths of the rigid bodies called ``names`` under the robot prim, read from the robot's USD."""
    from pxr import Usd, UsdPhysics

    stage = Usd.Stage.Open(usd_path)
    root = stage.GetDefaultPrim().GetPath()
    found = {}
    for prim in stage.Traverse():
        if prim.GetName() in names and prim.HasAPI(UsdPhysics.RigidBodyAPI):
            found[prim.GetName()] = ROBOT_PRIM + str(prim.GetPath())[len(str(root)):]
    missing = set(names) - set(found)
    assert not missing, f"Bodies {sorted(missing)} are not in {usd_path}"
    return found


@configclass
class RobotSceneCfg:
    robot: ArticulationCfg = MISSING


@configclass
class JointPositionActionsCfg:
    joint_pos: JointPositionActionCfg = MISSING


@configclass
class PolicyObservationsCfg(ObservationGroupCfg):
    joint_pos = ObservationTermCfg(func=mdp.joint_pos)

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class ObservationsCfg:
    policy: PolicyObservationsCfg = PolicyObservationsCfg()


# task.json's drives (kp 998, kv 2.7, armature 0.028) are underdamped once PhysX applies the 2.94 N.m effort limit:
# damping ratio ~0.28, 10-20 % overshoot and joint speeds of twice the commanded one. Raise each joint's damping to
# this ratio. 0 keeps task.json's gains exactly (env EHSBENCH_DRIVE_ZETA=0).
DRIVE_DAMPING_RATIO = float(os.environ.get("EHSBENCH_DRIVE_ZETA", "0.9"))
SOLVER_ITERATIONS = int(os.environ.get("EHSBENCH_SOLVER_ITERS", "16"))  # PhysX position iterations of the arm
LINK_INERTIA = 0.007  # kg m^2, the arm links' share of the effective inertia at a joint (the gripper's is ~0)


def drive_damping(joint: dict, is_gripper: bool) -> float:
    """MuJoCo's kv plus the joint's own damping, raised to DRIVE_DAMPING_RATIO if that is lower."""
    actuator = joint["actuator"]
    damping = actuator["kv"] + joint.get("damping", 0.0)
    inertia = joint.get("armature", 0.0) + (0.0 if is_gripper else LINK_INERTIA)
    return max(damping, 2.0 * DRIVE_DAMPING_RATIO * math.sqrt(actuator["kp"] * inertia))


class B601RSEmbodiment(EmbodimentBase):
    """The B601-RS, fixed base, under absolute joint-position control with the drives task.json gives.

    Action: robot.JOINTS (joint1..joint6 rad, joint7 the gripper in m), then the mimic fingers (robot.GRIPPER_MIMIC).
    """

    registry_name = "ehsbench_b601rs"

    def __init__(self, spec: dict, usd_path: str):
        base = spec["robot"]["base"]
        super().__init__(initial_pose=Pose(position_xyz=tuple(base["pos"]), rotation_xyzw=xyzw(base["quat_wxyz"])))
        joints = {joint["name"]: joint for joint in spec["robot"]["joints"]}
        # The mimic fingers are driven too: the action is robot.JOINTS followed by the mimic joints.
        driven = list(robot.JOINTS) + [name for name, _ in robot.GRIPPER_MIMIC]
        actuators = {}
        for name in driven:
            joint = joints[name]
            actuator = joint["actuator"]
            actuators[name] = ImplicitActuatorCfg(
                joint_names_expr=[name],
                stiffness=actuator["kp"],
                damping=drive_damping(joint, name == "gripper"),  # MuJoCo adds the joint's own damping
                effort_limit_sim=max(abs(v) for v in actuator["force_range"]),
                armature=joint.get("armature", 0.0),
            )
        ready = dict(zip(robot.JOINTS, list(robot.READY) + [robot.GRIPPER_OPEN]))
        ready.update({name: factor * robot.GRIPPER_OPEN for name, factor in robot.GRIPPER_MIMIC})
        self.scene_config = RobotSceneCfg(
            robot=ArticulationCfg(
                prim_path=ROBOT_PRIM,
                spawn=sim_utils.UsdFileCfg(
                    usd_path=usd_path,
                    activate_contact_sensors=True,
                    rigid_props=PhysxRigidBodyCfg(disable_gravity=False, max_depenetration_velocity=1.0),
                    articulation_props=[PhysxArticulationCfg(
                        enabled_self_collisions=False, solver_position_iteration_count=SOLVER_ITERATIONS,
                        solver_velocity_iteration_count=1)],
                ),
                init_state=ArticulationCfg.InitialStateCfg(joint_pos=ready),
                actuators=actuators,
                soft_joint_pos_limit_factor=1.0,
            )
        )
        self.action_config = JointPositionActionsCfg(joint_pos=JointPositionActionCfg(
            asset_name="robot", joint_names=driven, use_default_offset=False, preserve_order=True,
        ))
        self.observation_config = ObservationsCfg()


class SensorsTask(NoTask):
    """No terminations (the caller runs episodes); adds the scene's sensors (jaw contacts, cameras)."""

    name = "ehsbench_sensors"

    def __init__(self, scene_cfg, description: str):
        super().__init__(episode_length_s=EPISODE_LENGTH_S, task_description=description)
        self._scene_cfg = scene_cfg

    def get_scene_cfg(self):
        return self._scene_cfg


def camera_cfg(prim_path: str, camera: dict) -> CameraCfg:
    """A pinhole camera with task.json's vertical field of view, posed in MuJoCo's (OpenGL) camera frame."""
    width, height = camera["resolution"]
    focal_length = 24.0
    vertical_aperture = 2.0 * focal_length * math.tan(math.radians(camera["fovy_deg"]) / 2.0)
    return CameraCfg(
        prim_path=prim_path,
        offset=CameraCfg.OffsetCfg(pos=tuple(camera["pos"]), rot=xyzw(camera["quat_wxyz"]), convention="opengl"),
        spawn=sim_utils.PinholeCameraCfg(focal_length=focal_length, horizontal_aperture=vertical_aperture * width / height,
                                         clipping_range=(0.01, 10.0)),
        width=width,
        height=height,
        data_types=["rgb"],
    )


ROOM_USD = ASSETS / "scenes" / "measured_room" / "measured_room.usda"
"""The measured room (assets/scenes/measured_room/), with the bench on its table."""
# The room table, in room frame R (origin at the room's south-west floor corner, x east, y north, z up). These copy
# TABLE_* in assets/scenes/measured_room/generate_measured_room_usd.py.
ROOM_TABLE_TOP_Z_R = 0.72
ROOM_TABLE_MIN_XY_R = (2.11, 0.66)
ROOM_TABLE_MAX_XY_R = (2.99, 1.54)
ROOM_BASE_INSET = 0.14
"""Distance from the table's west edge (where the chair was) to the robot base: the arm faces east, the window."""
ROOM_CEILING_LIGHT_R = (1.5, 1.45, 2.25)


def room_origin_in_env(spec: dict) -> tuple[float, float, float]:
    """t_E_R: the room origin in the env frame E (task.json's world), so the task sits on the room's table.

    The room is moved, not the task: task.json's poses, slots, cameras and success heights stay as they are. The
    room table's top meets task.json's table top, the robot base is ROOM_BASE_INSET in from the table's west edge,
    and the base is centred on the table in y.
    """
    t_E_base = spec["robot"]["base"]["pos"]
    table_top_z_E = spec["table"]["top_box"]["center"][2] + spec["table"]["top_box"]["half_extents"][2]
    t_R_base = (ROOM_TABLE_MIN_XY_R[0] + ROOM_BASE_INSET, (ROOM_TABLE_MIN_XY_R[1] + ROOM_TABLE_MAX_XY_R[1]) / 2)
    return (t_E_base[0] - t_R_base[0], t_E_base[1] - t_R_base[1], table_top_z_E - ROOM_TABLE_TOP_Z_R)


def room_objects(spec: dict) -> list[Object]:
    """The room (a static collider, its table under the task) and its lights: a ceiling bulb and a dim dome."""
    t_E_R = room_origin_in_env(spec)
    identity = (0.0, 0.0, 0.0, 1.0)
    room = Object(name="room", usd_path=str(ROOM_USD), object_type=ObjectType.BASE,
                  initial_pose=Pose(position_xyz=t_E_R, rotation_xyzw=identity))
    t_E_bulb = tuple(r + o for r, o in zip(ROOM_CEILING_LIGHT_R, t_E_R))
    bulb = Object(name="ceiling_light", object_type=ObjectType.BASE,
                  spawner_cfg=sim_utils.SphereLightCfg(intensity=30000.0, radius=0.15, color=(1.0, 0.95, 0.85)),
                  initial_pose=Pose(position_xyz=t_E_bulb, rotation_xyzw=identity))
    dome = Object(name="light", object_type=ObjectType.BASE,
                  spawner_cfg=sim_utils.DomeLightCfg(intensity=300.0, color=(1.0, 1.0, 1.0)),
                  initial_pose=Pose(position_xyz=(0.0, 0.0, 0.0), rotation_xyzw=identity))
    return [room, bulb, dome]
