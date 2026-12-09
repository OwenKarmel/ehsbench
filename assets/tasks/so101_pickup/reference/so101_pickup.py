"""Pick up centrifuge tube (AutoBio Easy) with a single SO-101 arm.

Port of pickup_centrifuge_tube.py / yam_pickup.py. The labware matches IMG_5120: a 50 mL conical tube with a
clear body and a lime-green screw cap (AutoBio's centrifuge_50ml_screw, recoloured) standing in a 25-place
hexagonal 50 mL rack (tools/build_so101_objects.py). One camera, `rear_cam`, looks over the robot from behind.

Changes forced by the robot:
* The SO-101 is short (cap centre is at shoulder height), so the grasp is tilted 50 degrees instead of
  AutoBio's 30. At 30 degrees the arm cannot lift the tube clear of the rack from the nearer rows.
* The rack sits 0.15-0.30 m from the pan axis, the band where that grasp and an 8 cm lift are reachable.
* Success requires both jaws on the tube (cap or body) and the tube's bottom 10 mm above the rack's well rims,
  instead of AutoBio's fixed world height, because the rack differs. The expert grasps the cap; a teleoperator
  may grasp the body, which is just as much a pick-up.
"""
import numpy as np
import mujoco
mujoco.mj_loadPluginLibrary('./libmjlab.so.3.3.0')

from kinematics import Pose
from pickup_centrifuge_tube import CentrifugeTube
from task import Manager, SCENE_ROOT
from so101 import (SO101Task, SO101Expert, interpolate, radial_quat, grasp_tcp,
                   GRIPPER_OPEN, GRIPPER_CLOSED)

CAP_RADIUS = 0.0177         # outer radius of the cap's knurl
CAP_GRIP_DEPTH = 0.007      # grip this far below the cap top, the middle of the knurled band
GRASP_TILT = np.deg2rad(50)
FIXED_JAW_CLEARANCE = 0.002  # keep the fixed jaw off the cap on the way down; closing takes up the gap
LIFT = 0.08
RACK_TOP = 0.049            # well rim (deck + hex collar) above the rack base, tube_rack_50ml_hex
LIFT_CLEARANCE = 0.01       # success: the tube's bottom this far above the well rims
TUBE_GREEN = (0.50, 0.85, 0.18, 1.0)


class SO101Pickup(SO101Task):
    default_scene = SCENE_ROOT / "so101_pickup.xml"
    default_task = "so101_pickup"

    time_limit = 12.5  # demo horizon (max 8.4 s over 50 seeds) + 50%, the paper's rule
    early_stop = True

    @classmethod
    def prepare(cls, spec: mujoco.MjSpec) -> mujoco.MjSpec:
        for prefix in ("1/", "2/"):  # both attachments carry the tube's materials; the cap uses 1/
            material = spec.material(f"{prefix}centrifuge_50ml_screw_cap")
            if material is not None:
                material.rgba = TUBE_GREEN
        return spec

    def __init__(self, spec: mujoco.MjSpec):
        super().__init__(Manager.from_spec(spec, []))
        self.init_robot()
        self.object = CentrifugeTube(self.model, '1/', '2/')
        self.slots = [[self.model.site(f'/rack:slot_{r}_{c}').id for c in range(5)] for r in range(5)]
        self.rack_body = self.model.body('/rack:tube_rack_50ml_hex').id

    def reset(self, seed: int | None = None):
        super().reset(seed=seed)
        self.reset_robot()
        mujoco.mj_kinematics(self.model, self.data)
        row, col = np.random.randint(5), np.random.randint(5)
        tube_pos = self.data.site_xpos[self.slots[row][col]].copy()
        self.data.qpos[self.object.body_pos_span] = tube_pos
        self.data.qpos[self.object.cap_pos_span] = tube_pos
        mujoco.mj_kinematics(self.model, self.data)
        self._initial_bottom_gap = self._lift_needed()
        self.task_info = self.robot_info('pick up the centrifuge tube on the rack', seed, slot=[row, col])
        return self.task_info

    def _lift_needed(self) -> float:
        """How much further the tube's bottom must rise to count as lifted (m, negative once it is)."""
        tube_bottom = self.object.get_body_pose(self.data).pos[2]
        rack_top = self.data.xpos[self.rack_body][2] + RACK_TOP
        return rack_top + LIFT_CLEARANCE - tube_bottom

    def _tube_bodies(self):
        return (self.object.cap_id, self.object.body_id)

    def check(self):
        return self._lift_needed() < 0.0 and self.arm.jaws_touching(self.data, self._tube_bodies())

    def teleop_hint(self) -> list[str]:
        """Progress toward success, for the teleoperator's status board."""
        jaws = len(self.arm.jaws_in_contact(self.data, self._tube_bodies()))
        grasp = "Grasp: OK, both jaws on the tube" if jaws == 2 else f"Grasp: {jaws} of 2 jaws on the tube"
        needed = self._lift_needed()
        lifted = self._initial_bottom_gap - needed
        if needed < 0.0:
            lift = "Lift: OK, clear of the rack"
        else:
            lift = f"Lift: {max(lifted, 0.0) * 100:.1f} of {self._initial_bottom_gap * 100:.1f} cm"
        return ["Goal: grasp the tube and lift it clear of the rack", grasp, lift]


class SO101PickupExpert(SO101Pickup, SO101Expert):
    def __init__(self, spec: mujoco.MjSpec):
        super().__init__(spec)
        self.init_expert()

    def execute(self):
        self.sync_ik()
        self.gripper_control(GRIPPER_OPEN, 100)
        center = self.object.get_cap_pose(self.data).pos - (0.0, 0.0, CAP_GRIP_DEPTH)
        quat = radial_quat(self.arm.pan_xy(self.data), center, GRASP_TILT)
        grasp = grasp_tcp(center, quat, CAP_RADIUS + FIXED_JAW_CLEARANCE)
        # Descend straight down: backing off along the 50 degree approach axis would pull the pre-grasp
        # inside the arm's minimum reach for the nearest row. The fixed jaw clears the cap tangentially.
        pre_grasp = Pose(grasp.pos + (0.0, 0.0, 0.06), quat)
        self.joint_move(self.arm.ik.seed(pre_grasp.pos, pre_grasp.quat))
        self.path_follow(interpolate(self.pose(), grasp, 8), speed=(0.6, 0.6))
        self.gripper_control(GRIPPER_CLOSED, 250)
        # Lift from the commanded grasp pose; the measured one carries servo sag under the squeeze.
        self.path_follow(interpolate(grasp, Pose(grasp.pos + (0.0, 0.0, LIFT), quat), 10),
                         speed=(0.5, 0.5))
        self.wait(300)
        self.finish()


SO101Pickup.Expert = SO101PickupExpert

if __name__ == "__main__":
    from tqdm import trange
    spec = SO101Pickup.load()
    expert = SO101Pickup.Expert(spec)
    for i in trange(100):
        expert.reset(i)
        expert.set_serializer()
        expert.execute()
