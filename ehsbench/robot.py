"""The Seeed reBot Arm B601-RS (RobStride motors): joints, ready pose and gripper units.

Model: assets/robots/b601rs/b601rs.xml, from Seeed-Projects/reBot-DevArm @ 6a1b736, Rebot_Arm_description/RS
(CERN-OHL-W-2.0; provenance in assets/robots/b601rs/source.json). Isaac Lab converts it to USD
(arena/robot_assets.py); ehsbench/kinematics.py reads the same file. Six revolute joints and a parallel gripper,
driven by a slide joint (joint7) that both fingers copy 1:1. Drives, base pose and the D405 wrist camera come from
assets/tasks/b601rs_pickup/task.json (DRIVES_TASK).

The action is absolute joint positions: joint1..joint6 in rad, then the gripper as one finger's travel in metres,
0 closed to 0.05 open (100 mm between the fingers). These are the URDF's joint names and signs, the ones a real
B601-RS follower or a VR leader publishing ``sensor_msgs/JointState`` uses.

Arm joint limits are the tighter of the upstream model's and MotorBridge Studio's B601-RS limits. They assume the arm
was zeroed the way MotorBridge Studio zeroes it.
"""

from __future__ import annotations

import numpy as np

from .paths import ASSETS

ARM_JOINTS = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")
GRIPPER_JOINT = "joint7"
GRIPPER_MIMIC = (("joint_left", 1.0), ("joint_right", 1.0))
"""Finger joints that copy the gripper joint, as (joint, factor)."""
JOINTS = ARM_JOINTS + (GRIPPER_JOINT,)
"""The action's joints, in order; the mimic fingers follow ``GRIPPER_JOINT``."""

# Secondary IK seed, independent of the calibrated reset pose in rig.HOME_Q.
# Finger pads 0.30 m in front of the base and 0.12 m above it, pointing straight down, fingers closing along y.
READY = np.array([0.0, 1.7467, 1.5104, -1.3345, 0.0, 0.0])
GRIPPER_OPEN = 0.05
GRIPPER_CLOSED = 0.0

MJCF = ASSETS / "robots" / "b601rs" / "b601rs.xml"
DRIVES_TASK = "b601rs_pickup"


def minimum_elbow(wrist_pitch: float, wrist_roll: float) -> float:
    """Planning clearance in radians for joint3 against the green wrist stop.

    Conservative piecewise-linear fit to the link2/link5 collision meshes
    over the scripted approach range. PhysX enforces the actual stop.
    """
    flex = -wrist_pitch
    return min(0.50 * flex, 0.33 * flex + 0.045) + min(0.023, 0.09 * abs(wrist_roll))
