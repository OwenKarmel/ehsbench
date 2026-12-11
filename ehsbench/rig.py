"""The EHSBench rig: two reBot B601-RS arms and four Logitech C270 cameras at the measured room's table.

Frame: everything EHSBench reports is in the **table frame** T, which is also the simulation's world frame:

    origin  on the tabletop, midway between the two arm bases
    +x      away from the arms, across the table (east, towards the window)
    +y      the arms' left (north)
    +z      up; the tabletop is z = 0

This is the frame MrRobo's bimanual reBot config uses for the real rig (arm bases at y = +-0.30, +x away from the
robots), so a pose means the same thing in simulation and on the rig.

The layout follows a typical bimanual tabletop setup (e.g. i2rt's ABC box): both arms clamped at the near edge of
the table, facing across it, 0.60 m apart; a camera on a stand between them looking down at the workspace; one
camera on each wrist; one on a stand at the side of the table. The table is the measured room's 88 x 88 cm table
(assets/scenes/measured_room/), whose near (west) edge is where the chair was.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# --- the table, in the room frame R of assets/scenes/measured_room (origin at the south-west floor corner) --------
# These copy TABLE_* in assets/scenes/measured_room/generate_measured_room_usd.py.
ROOM_TABLE_TOP_Z_R = 0.72
ROOM_TABLE_MIN_XY_R = (2.11, 0.66)
ROOM_TABLE_MAX_XY_R = (2.99, 1.54)
ROOM_CEILING_LIGHT_R = (1.5, 1.45, 2.25)

BASE_INSET = 0.14
"""Distance from the table's near (west) edge to the arm bases' centres."""
ARM_SPACING = 0.60
"""Distance between the two arm bases (y)."""

T_ORIGIN_R = (ROOM_TABLE_MIN_XY_R[0] + BASE_INSET, (ROOM_TABLE_MIN_XY_R[1] + ROOM_TABLE_MAX_XY_R[1]) / 2,
              ROOM_TABLE_TOP_Z_R)
"""The table frame's origin in the room frame. The room is placed at -T_ORIGIN_R so that T is the world frame."""

TABLE_MIN_XY = (ROOM_TABLE_MIN_XY_R[0] - T_ORIGIN_R[0], ROOM_TABLE_MIN_XY_R[1] - T_ORIGIN_R[1])
TABLE_MAX_XY = (ROOM_TABLE_MAX_XY_R[0] - T_ORIGIN_R[0], ROOM_TABLE_MAX_XY_R[1] - T_ORIGIN_R[1])
FLOOR_Z = -ROOM_TABLE_TOP_Z_R


def room_to_table(p_r) -> tuple[float, float, float]:
    return tuple(float(a - b) for a, b in zip(p_r, T_ORIGIN_R))


# --- arms ----------------------------------------------------------------------------------------------------------

ARMS = ("left", "right")
"""Arm names, as in MrRobo's bimanual reBot config and LeRobot's bi_* robots (left_/right_ key prefixes)."""


@dataclass(frozen=True)
class ArmMount:
    name: str
    base_xyz: tuple[float, float, float]
    base_yaw: float = 0.0

    @property
    def base_quat_wxyz(self) -> tuple[float, float, float, float]:
        return (math.cos(self.base_yaw / 2), 0.0, 0.0, math.sin(self.base_yaw / 2))


MOUNTS = {
    "left": ArmMount("left", (0.0, ARM_SPACING / 2, 0.0)),
    "right": ArmMount("right", (0.0, -ARM_SPACING / 2, 0.0)),
}


HOME_Q = {
    "left": (0.70, 0.05, 0.80, -1.19, 0.0, 0.0),
    "right": (-0.70, 0.05, 0.80, -1.19, 0.0, 0.0),
}
"""Where an episode starts each arm (joint1..joint6, rad), grippers open: the hand up and back (its pinch point
~15 cm from the base, 40 degrees inwards, 25 cm above the table), leaned 65 degrees so the wrist camera looks at
the middle of the workspace, and out of the fixed cameras' way. Mirror images of each other."""


def arm_ik(arm: str):
    """ehsbench.kinematics.ArmIK for one arm, in the table frame."""
    from .kinematics import ArmIK

    mount = MOUNTS[arm]
    return ArmIK(base_pos=mount.base_xyz, base_quat_wxyz=mount.base_quat_wxyz)


# --- cameras -------------------------------------------------------------------------------------------------------

C270_RESOLUTION = (640, 480)
"""What the rig records (the C270's 4:3 mode)."""
C270_DIAGONAL_FOV_DEG = 55.0
"""Logitech's stated diagonal field of view for the C270."""


def _fov_from_diagonal(diagonal_deg: float, width: int, height: int) -> tuple[float, float]:
    half_diag = math.tan(math.radians(diagonal_deg) / 2)
    diag_px = math.hypot(width, height)
    f = (diag_px / 2) / half_diag
    return 2 * math.degrees(math.atan(width / 2 / f)), 2 * math.degrees(math.atan(height / 2 / f))


C270_HFOV_DEG, C270_VFOV_DEG = _fov_from_diagonal(C270_DIAGONAL_FOV_DEG, *C270_RESOLUTION)


@dataclass(frozen=True)
class FixedCamera:
    """A camera on a stand: position and look-at point in the table frame, and the stand it sits on."""

    name: str
    pos: tuple[float, float, float]
    look_at: tuple[float, float, float]
    stand_base: tuple[float, float, float]
    """Where the stand's pole starts (on the tabletop or the floor), table frame."""


@dataclass(frozen=True)
class WristCamera:
    name: str
    arm: str


TOP = FixedCamera("top", pos=(0.02, 0.0, 0.78), look_at=(0.32, 0.0, 0.0), stand_base=(-0.10, 0.0, 0.0))
"""On a stand clamped to the table between the arms, looking down at the workspace."""
SIDE = FixedCamera("side", pos=(0.30, 0.95, 0.30), look_at=(0.30, 0.0, 0.05), stand_base=(0.30, 0.95, FLOOR_Z))
"""On a floor stand at the side of the table (the arms' left, the room's north side), looking across it."""
FIXED_CAMERAS = (TOP, SIDE)
WRIST_CAMERAS = (WristCamera("left_wrist", "left"), WristCamera("right_wrist", "right"))
CAMERAS = ("top", "left_wrist", "right_wrist", "side")
"""The four cameras, in the order observations list them."""


def look_at_matrix(pos, target) -> np.ndarray:
    """Rotation (columns: camera x right, y up, z backward) of an OpenGL camera at ``pos`` looking at ``target``."""
    forward = np.subtract(target, pos, dtype=float)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    return np.stack([right, up, -forward], axis=1)


def project(camera: FixedCamera, points) -> np.ndarray:
    """Pixel coordinates (u right, v down) of table-frame ``points`` in a fixed camera's image; NaN behind it."""
    width, height = C270_RESOLUTION
    f = (height / 2) / math.tan(math.radians(C270_VFOV_DEG) / 2)
    R = look_at_matrix(camera.pos, camera.look_at)
    local = (np.atleast_2d(points) - np.asarray(camera.pos)) @ R
    depth = -local[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = width / 2 + f * local[:, 0] / depth
        v = height / 2 - f * local[:, 1] / depth
    out = np.stack([u, v], axis=1)
    out[depth <= 0] = np.nan
    return out


CONTROL_HZ = 30.0
"""Control rate: the rate LeRobot records reBot datasets at and runs policies trained on them at."""
