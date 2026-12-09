"""The arms the bench can show as a leader, and how each one talks over ROS 2.

A profile is all the bench needs to know about an arm: its leader model, which of the model's
joints it drives, what those joints are called on the wire, where the operator's hand holds it,
a ready pose, and the gripper's units. Add an arm by writing a module like so101.py and listing
it in ROBOTS.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

ASSETS = Path(__file__).resolve().parents[2] / "assets"


@dataclass(frozen=True)
class RobotProfile:
    name: str                   # registry key, e.g. "so101"
    label: str                  # what the operator sees, e.g. "SO-101"
    leader_model: Path          # MJCF of the arm drawn on the bench (visual only)
    model_joints: tuple[str, ...]   # the leader model's arm joints, then its gripper joint (last)
    wire_joints: tuple[str, ...]    # the same joints as named in sensor_msgs/JointState (same order)
    handle_site: str            # site the operator's controller holds
    ready: np.ndarray           # arm joints (rad) until the follower reports where it is
    gripper_open: float         # published gripper value for an open / closed claw (follower units)
    gripper_closed: float
    # Leader joints that copy the gripper joint, as (joint, factor): a mirrored second finger.
    gripper_mimic: tuple[tuple[str, float], ...] = ()
    # Arms with fewer than six joints: f(model, data) -> ArmSpec.rotation_projector, i.e. a function of a site
    # returning a function that takes a goal (position, 3x3 rotation) of that site to the nearest orientation
    # the arm can hold there. None for 6-DOF arms.
    rotation_projector: Callable | None = None
    # Camera topics shown on the panel by default (the MuJoCo reference follower's cameras).
    default_cameras: tuple[str, ...] = ()
    notes: dict = field(default_factory=dict)

    @property
    def arm_joints(self) -> tuple[str, ...]:
        return self.model_joints[:-1]

    @property
    def gripper_joint(self) -> str:
        return self.model_joints[-1]


def get_robot(name: str) -> RobotProfile:
    from . import b601, b601rs, so101

    robots = {"so101": so101.PROFILE, "b601": b601.PROFILE, "b601rs": b601rs.PROFILE}
    if name not in robots:
        raise KeyError(f"unknown robot {name!r}; choose from {sorted(robots)}")
    return robots[name]


ROBOT_NAMES = ("so101", "b601", "b601rs")
