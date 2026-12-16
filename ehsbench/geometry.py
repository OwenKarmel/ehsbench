"""EHSBench geometry, simulator-neutral: the vessels and their thread, the rack, the props. Units: metres.

Frames:

  table  the table frame of ehsbench.rig (the simulation's world frame): tabletop at z = 0, +x away from the arms.
  vessel origin at the bottom centre, z up. A label is centred on azimuth 180 degrees (facing -x, towards the arms)
         when the vessel's yaw is 0.
  cap    origin at the cap's top centre (ehsbench/threads.py).
  rack   origin on the tabletop under the rack's centre, axes along its sides (yaw 0: its 230 mm side along y).

Both vessels carry the SDF thread of ehsbench/threads.py (validated under PhysX: the cap screws on and off by
contact), moved down so its lip sits at the vessel's lip_z. The 50 mL tube is the SO-101 pickup task's centrifuge
tube (assets/tasks/so101_pickup/meshes), its thread widened by ``thread_scale`` (radii only; the pitch is unchanged)
to match the real tube's 35 mm cap. Tubes stand in the pickup task's green 5 x 5 rack (50 mL, hexagonal wells); the
200 mL bottle stands on the table.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from . import threads
from .paths import ASSETS


@dataclass(frozen=True)
class VesselGeometry:
    key: str
    thread_scale: float     # radial scale of bottle_threads' neck and cap
    lip_z: float            # top of the neck, vessel frame
    body_radius: float      # outside
    inner_radius: float
    body_top: float         # where the body meets the neck (tube) or the shoulder starts (bottle)
    shoulder_top: float     # where the shoulder meets the neck (== body_top for the tube)
    floor_z: float          # the inside bottom
    glass_mass: float
    cap_mass: float
    cone_height: float = 0.0   # tube: the conical tip's height (0: flat base)

    @property
    def neck_offset(self) -> float:
        """Add to bottle_threads' bottle-frame z to get this vessel's frame."""
        return self.lip_z - threads.Z_LIP

    @property
    def seated_cap_z(self) -> float:
        return threads.SEATED_Z + self.neck_offset

    @property
    def neck_bottom(self) -> float:
        return threads.Z_NECK + self.neck_offset

    @property
    def mouth_radius(self) -> float:
        return threads.NECK_ROOT * self.thread_scale - 0.002   # the neck's bore

    @property
    def cap_radius(self) -> float:
        return threads.CAP_R * self.thread_scale

    def inner_volume_ml(self) -> float:
        return 1e6 * math.pi * self.inner_radius ** 2 * (self.body_top - self.floor_z)

    def fill_height(self, fill_ml: float) -> float:
        """Liquid surface height (vessel frame) for ``fill_ml`` standing upright."""
        return self.floor_z + fill_ml * 1e-6 / (math.pi * self.inner_radius ** 2)


TUBE = VesselGeometry("tube_50ml", thread_scale=17.5 / (1000 * threads.CAP_R), lip_z=0.1147, body_radius=0.0140,
                      inner_radius=0.0130, body_top=0.0947, shoulder_top=0.0947, floor_z=0.012, glass_mass=0.0143,
                      cap_mass=0.0193, cone_height=0.015)
# The bottle's shoulder ends 1 cm below the threaded neck: 13 mm of bare neck under the cap, as on real reagent
# bottles, so fingers gripping the cap (and pressing it) do not reach the shoulder, which is wider than the cap.
BOTTLE = VesselGeometry("bottle_200ml", thread_scale=1.0, lip_z=0.120, body_radius=0.034, inner_radius=0.031,
                        body_top=0.075, shoulder_top=0.090, floor_z=0.005, glass_mass=0.25, cap_mass=0.008)
VESSELS = {TUBE.key: TUBE, BOTTLE.key: BOTTLE}


RELEASE_TURNS = 1.29
"""Turns from seated to free (threads.release_turns(), slow to compute): the cap is loose after this many."""
LIQUID_DENSITY = 1000.0
for _vessel in VESSELS.values():
    assert _vessel.neck_bottom >= _vessel.shoulder_top - 1e-9, f"{_vessel.key}: the neck must start on the shoulder"


def vessel_mass(key: str, fill_ml: float) -> float:
    return VESSELS[key].glass_mass + LIQUID_DENSITY * fill_ml * 1e-6


# --- the rack -------------------------------------------------------------------------------------------------------

PICKUP_TASK = ASSETS / "tasks" / "so101_pickup" / "task.json"
RACK_FLOOR = 0.004
"""A racked tube stands this high above the tabletop (the rack's floor)."""
RACK_HALF_EXTENTS = (0.115, 0.0953)
"""The rack's footprint in its own frame (230 x 190.6 mm); 49 mm tall."""
RACK_HEIGHT = 0.049
RACK_MASS = 0.424652


def rack_spec() -> dict:
    return json.loads(PICKUP_TASK.read_text())["rack"]


def rack_wells_local() -> np.ndarray:
    """The 25 well centres (x, y) in the rack frame, row-major as the pickup task lists them (row 0 was nearest its
    robot). The pickup task's rack is turned -90 degrees about z; its slot positions are world positions."""
    stat = PICKUP_TASK.stat()
    return _local_wells((PICKUP_TASK, stat.st_ino, stat.st_mtime_ns, stat.st_size)).copy()


@lru_cache(maxsize=1)
def _local_wells(_asset_version):
    # Success checks, planning and observation read these static points on
    # every tick. Cache only the rack-frame geometry. The rack in the scene
    # can move, and each caller still gets a distinct writable array.
    rack = rack_spec()
    w, x, y, z = rack["quat_wxyz"]
    yaw = 2 * math.atan2(z, w)
    c, s = math.cos(-yaw), math.sin(-yaw)
    origin = np.asarray(rack["pos"][:2])
    world = np.array([p[:2] for row in rack["slots"]["positions"] for p in row]) - origin
    return world @ np.array([[c, s], [-s, c]])   # rotate by -yaw: world -> rack frame


def to_table(local_xy, origin_xy, yaw: float) -> np.ndarray:
    """Rack- (or square-) frame points (x, y) to the table frame."""
    c, s = math.cos(yaw), math.sin(yaw)
    return np.atleast_2d(local_xy) @ np.array([[c, s], [-s, c]]) + np.asarray(origin_xy)


def rack_wells(origin_xy, yaw: float) -> np.ndarray:
    """Well centres (x, y) in the table frame of a rack at ``origin_xy`` turned ``yaw``."""
    return to_table(rack_wells_local(), origin_xy, yaw)


def rack_corners(origin_xy, yaw: float) -> np.ndarray:
    hx, hy = RACK_HALF_EXTENTS
    return to_table([(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)], origin_xy, yaw)


# --- props ----------------------------------------------------------------------------------------------------------

BEAKER_RADIUS, BEAKER_HEIGHT, BEAKER_WALL = 0.043, 0.12, 0.002
PETRI_RADIUS, PETRI_HEIGHT = 0.045, 0.014
TAPE_ROLL_RADII = (0.019, 0.031)
TAPED_SQUARE_HALF = 0.06
"""Half the inside of a taped section (blue tape on the table), where a bottle is set down."""
TAPE_WIDTH = 0.012


# --- meshes (numpy) -------------------------------------------------------------------------------------------------


def lathe(profile: list[tuple[float, float]], segments: int = 48, close_bottom: bool = True,
          close_top: bool = True, rings: int = 4):
    """Revolve a (radius, z) profile, bottom to top, about z. Flat ends are closed with concentric rings (so SDF
    or hull contacts get interior vertices). Returns (vertices, triangles)."""
    theta = 2 * math.pi * np.arange(segments) / segments
    vertices, faces = [], []
    for r, z in profile:
        vertices.extend((r * math.cos(t), r * math.sin(t), z) for t in theta)
    for i in range(len(profile) - 1):
        for k in range(segments):
            a, b = i * segments + k, i * segments + (k + 1) % segments
            c, d = a + segments, b + segments
            faces += [(a, b, d), (a, d, c)]

    def cap(ring_index: int, up: bool):
        r0, z0 = profile[ring_index]
        outer = ring_index * segments
        for scale in np.linspace(1, 0, rings + 1)[1:-1]:
            inner = len(vertices)
            vertices.extend((r0 * scale * math.cos(t), r0 * scale * math.sin(t), z0) for t in theta)
            for k in range(segments):
                a0, a1 = outer + k, outer + (k + 1) % segments
                b0, b1 = inner + k, inner + (k + 1) % segments
                faces.extend([(a0, a1, b1), (a0, b1, b0)] if up else [(a0, b1, a1), (a0, b0, b1)])
            outer = inner
        centre = len(vertices)
        vertices.append((0.0, 0.0, z0))
        for k in range(segments):
            a, b = outer + k, outer + (k + 1) % segments
            faces.append((centre, a, b) if up else (centre, b, a))

    if close_bottom and profile[0][0] > 0:
        cap(0, up=False)
    if close_top and profile[-1][0] > 0:
        cap(len(profile) - 1, up=True)
    return np.array(vertices, float), np.array(faces, int)


def band(radius: float, z0: float, z1: float, arc_deg: float, centre_deg: float = 180.0, segments: int = 48):
    """A cylindrical label band (outward faces) with UVs: u runs left to right as seen from outside (clockwise
    seen from above), v up. Returns (vertices, triangles, uvs per vertex)."""
    half = math.radians(arc_deg) / 2
    centre = math.radians(centre_deg)
    # Seen from outside, angles increase from right to left: u runs from the left edge (largest angle) rightwards.
    angles = centre + half - np.linspace(0, 2 * half, segments + 1)
    vertices, uvs = [], []
    for z, v in ((z0, 0.0), (z1, 1.0)):
        for i, a in enumerate(angles):
            vertices.append((radius * math.cos(a), radius * math.sin(a), z))
            uvs.append((1.0 - i / segments, v))
    faces = []
    n = segments + 1
    for i in range(segments):
        a, b, c, d = i, i + 1, n + i, n + i + 1
        faces += [(a, d, b), (a, c, d)]   # outward (angles decrease with i)
    return np.array(vertices, float), np.array(faces, int), np.array(uvs, float)


def tube_collision_profile() -> list[tuple[float, float]]:
    """The tube body's convex collision below the neck: the conical tip, then the body."""
    t = TUBE
    return [(0.0045, 0.0), (t.body_radius, t.cone_height), (t.body_radius, t.body_top)]


def bottle_profile() -> list[tuple[float, float]]:
    b = BOTTLE
    return [(b.body_radius - 0.003, 0.0), (b.body_radius, 0.003), (b.body_radius, b.body_top),
            (b.body_radius * 0.75, b.body_top + 0.009), (threads.NECK_ROOT + 0.0025, b.shoulder_top),
            (threads.NECK_ROOT + 0.0006, b.shoulder_top + 0.001), (threads.NECK_ROOT + 0.0006, b.lip_z)]


def cap_profile(scale: float = 1.0) -> list[tuple[float, float]]:
    """The cap's outside, cap frame (top at 0)."""
    r = threads.CAP_R * scale
    return [(r - 0.0008, -threads.CAP_H), (r, -threads.CAP_H + 0.001), (r, -0.001), (r - 0.001, 0.0)]


def liquid_profile(key: str, fill_ml: float) -> list[tuple[float, float]] | None:
    if fill_ml <= 0:
        return None
    v = VESSELS[key]
    top = v.fill_height(fill_ml)
    r = v.inner_radius - 0.0003
    return [(r, v.floor_z + 0.0005), (r, top)]
