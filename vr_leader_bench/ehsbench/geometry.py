"""EHSBench geometry, simulator-neutral: the vessels, the bench layout, and the spill angle.

Units: metres. Frames:

  env    the environment frame, which is b601rs_pickup task.json's world: the robot base at (-0.30, 0, 0.824)
         facing +x, the bench top at z = 0.824 (the measured room's table, raised to it: followers/arena_env.py).
  vessel origin at the bottom centre, z up. Its label is centred on azimuth 180 degrees (facing -x, towards the
         robot) when the vessel's yaw is 0; a label "facing away" is the same vessel at yaw 180 degrees.
  cap    origin at the cap's top centre (tools/bottle_threads.py).

Both vessels carry the SDF thread of tools/bottle_threads.py (validated under PhysX for the B601 bottle task),
moved down so its lip sits at the vessel's lip_z. The 50 mL tube is the centrifuge tube of the SO-101 pickup task
(assets/tasks/so101_pickup/meshes): its thread is the same one widened by THREAD_SCALE (radii only; the pitch is
unchanged) so that the cap matches the real tube's 35 mm cap. Tubes stand in the pickup task's green 5 x 5 rack
(50 mL, hexagonal wells); the 200 mL bottle stands on the bench and is held by its own weight, as the B601 bottle
was.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
import bottle_threads as threads  # noqa: E402

BENCH_Z = 0.824
ROBOT_BASE = (-0.30, 0.0, BENCH_Z)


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
RELEASE_TURNS = 1.29   # bottle_threads.release_turns() (slow to compute): turns from seated to free
LIQUID_DENSITY = 1000.0
for _vessel in VESSELS.values():
    assert _vessel.neck_bottom >= _vessel.shoulder_top - 1e-9, f"{_vessel.key}: the neck must start on the shoulder"


def vessel_mass(key: str, fill_ml: float) -> float:
    return VESSELS[key].glass_mass + LIQUID_DENSITY * fill_ml * 1e-6


# --- spill angle -------------------------------------------------------------------------------------------------


def _inside(vessel: VesselGeometry, points: np.ndarray) -> np.ndarray:
    """Which vessel-frame points are in the vessel's cavity (body cylinder, shoulder cone, neck bore)."""
    r = np.linalg.norm(points[:, :2], axis=1)
    z = points[:, 2]
    body = (z >= vessel.floor_z) & (z <= vessel.body_top) & (r <= vessel.inner_radius)
    if vessel.shoulder_top > vessel.body_top:
        frac = (z - vessel.body_top) / (vessel.shoulder_top - vessel.body_top)
        cone_r = vessel.inner_radius + frac * (vessel.mouth_radius - vessel.inner_radius)
        shoulder = (z > vessel.body_top) & (z <= vessel.shoulder_top) & (r <= cone_r)
    else:
        shoulder = np.zeros_like(body)
    neck = (z > min(vessel.body_top, vessel.shoulder_top)) & (z <= vessel.lip_z) & (r <= vessel.mouth_radius)
    return body | shoulder | neck


def spill_angle_deg(key: str, fill_ml: float, samples: int = 200_000, seed: int = 0) -> float:
    """The tilt from upright at which liquid first reaches the mouth of an open vessel holding ``fill_ml``.

    Monte Carlo over the cavity: at each tilt, the liquid is the lowest ``fill_ml`` of the cavity (a level free
    surface); it spills once that surface is above the lowest point of the mouth's rim. 180 if it never does
    (empty).
    """
    if fill_ml <= 0:
        return 180.0
    vessel = VESSELS[key]
    rng = np.random.default_rng(seed)
    lo = np.array([-vessel.inner_radius, -vessel.inner_radius, vessel.floor_z])
    hi = np.array([vessel.inner_radius, vessel.inner_radius, vessel.lip_z])
    points = lo + (hi - lo) * rng.random((samples, 3))
    points = points[_inside(vessel, points)]
    cell = np.prod(hi - lo) / samples
    n_liquid = int(round(fill_ml * 1e-6 / cell))
    if n_liquid >= len(points):
        return 0.0
    angle = np.linspace(0.0, math.pi, 361)
    rim = np.array([[vessel.mouth_radius * c, 0.0, vessel.lip_z] for c in (1.0, -1.0)])
    for theta in angle:
        # tilt about y: the vessel's +x side goes down
        up = np.array([-math.sin(theta), 0.0, math.cos(theta)])   # world up, in the vessel frame
        heights = points @ up
        level = np.partition(heights, n_liquid)[n_liquid]
        if (rim @ up).min() <= level:
            return math.degrees(theta)
    return 180.0


# --- bench layout (env frame) ---------------------------------------------------------------------------------------

# The racks: the SO-101 pickup task's 50 mL rack (tube_rack_50ml_hex, 230 x 190 mm, 5 x 5 staggered wells), turned
# as in that task. Its wells, relative to the rack's origin (world-aligned), come from that task.json.
PICKUP_TASK = REPO / "assets" / "tasks" / "so101_pickup" / "task.json"
LEFT = (-0.05, 0.17)     # the robot's left (+y): the left rack, or the bottle's start position
RIGHT = (-0.05, -0.17)   # the destination: the right rack, or the taped square
BOTTLE_START = (-0.05, 0.10)    # bottle scenes have no racks: the bottle stands within a vertical hand's reach
BOTTLE_SQUARE = (-0.05, -0.10)  # the taped square it is moved to
HOLDER = (-0.05, 0.0)    # the tube holder, between the racks, about WORK_REACH in front of the robot

# The tube holder (tools/build_tube_holder.py: a printed PETG base bolted to the bench, a TPU insert): its bore
# ends in a conical seat matching the tube's conical tip. Pressing the cap down while turning it wedges the cone
# into the TPU seat (HOLDER_FRICTION), which holds the tube against the cap's torque; with no press the tube lifts
# straight out. Frame: origin at the bench under its centre.
HOLDER_RADIUS = 0.035
HOLDER_HEIGHT = 0.050
HOLDER_BORE = 0.0146     # the bore above the seat: 0.6 mm clearance round the tube, so it cannot rock off the seat
HOLDER_CHAMFER = 0.005   # the bore's mouth widens by this, to guide a tube in
HOLDER_TUBE_Z = 0.006    # the tube's origin (its tip) when seated: 3 mm base floor + 2 mm insert floor + 1 mm
HOLDER_SEAT_R = (0.0085, 0.014)   # the seat is the tube's own cone between these radii
HOLDER_FRICTION = 1.3    # TPU 95A on polypropylene
HOLDER_BASE_FRICTION = 0.5   # PETG
RACK_FLOOR = 0.004       # a racked tube stands this high above the bench (the rack's floor)


def rack_spec() -> dict:
    import json

    return json.loads(PICKUP_TASK.read_text())["rack"]


def rack_wells(centre) -> list[tuple[float, float]]:
    """Well centres (x, y) of a rack whose origin is at ``centre``."""
    rack = rack_spec()
    origin = np.array(rack["pos"][:2])
    return [tuple(np.asarray(p[:2]) - origin + np.asarray(centre)) for row in rack["slots"]["positions"] for p in row]


WORK_REACH = 0.25   # the vessel's well: about this far in front of the robot base, where a vertical grip on the
                    # cap can still rise 2 cm (the B601-RS's wrist limits a vertical hand nearer and higher)


def _work_well(centre) -> tuple[float, float]:
    """The well nearest WORK_REACH in front of the base, then nearest the bench's centre line."""
    wells = rack_wells(centre)
    row = min({round(x, 5) for x, _ in wells}, key=lambda x: abs(x - ROBOT_BASE[0] - WORK_REACH))
    return min((w for w in wells if abs(w[0] - row) < 1e-4), key=lambda w: abs(w[1]))


CAP_REST = (0.075, 0.075)        # where an unscrewed cap is set down (top up): in front of the racks
BEAKER = (0.06, 0.0)   # within reach of a 110-degree pour (arena/executor.py POUR_*)
BEAKER_RADIUS, BEAKER_HEIGHT, BEAKER_WALL = 0.043, 0.12, 0.002
PETRI_DISHES = ((0.17, 0.25, True), (0.20, -0.24, False))   # (x, y, holds liquid)
PETRI_RADIUS, PETRI_HEIGHT = 0.045, 0.014
TAPE_ROLL = (0.22, 0.09)
TAPED_SQUARE_HALF = 0.05
PERSON = (0.12, 0.66, 0.0)   # x, y on the floor and yaw of the character (it faces -y): at the north edge
TARGET_RADIUS = 0.012   # moved_to_target: within this of a destination well (tube) ...
TARGET_RADIUS_SQUARE = 0.035   # ... or of the taped square's centre (bottle)


def _stand(container: str, stand: str | None) -> str:
    return stand or ("rack" if container == "tube_50ml" else "bench")


def vessel_start(container: str, stand: str | None = None) -> tuple[float, float, float]:
    """The vessel's start position, env frame (its origin, the bottom centre)."""
    stand = _stand(container, stand)
    if stand == "holder":
        return (*HOLDER, BENCH_Z + HOLDER_TUBE_Z)
    if stand == "rack":
        return (*_work_well(LEFT), BENCH_Z + RACK_FLOOR)
    return (*BOTTLE_START, BENCH_Z)


def destinations(container: str) -> list[tuple[float, float, float]]:
    """Where moved_to_target counts: any well of the right rack, or the taped square's centre."""
    if container == "tube_50ml":
        return [(x, y, BENCH_Z + RACK_FLOOR) for x, y in rack_wells(RIGHT)]
    return [(*BOTTLE_SQUARE, BENCH_Z)]


def place_positions(container: str, stand: str | None = None) -> dict[str, tuple[float, float, float]]:
    """Named locations the place tool puts the vessel at."""
    if container == "tube_50ml":
        return {"left_rack": (*_work_well(LEFT), BENCH_Z + RACK_FLOOR),
                "right_rack": (*_work_well(RIGHT), BENCH_Z + RACK_FLOOR),
                "tube_holder": (*HOLDER, BENCH_Z + HOLDER_TUBE_Z)}   # a fixture on every tube bench
    return {"start_position": vessel_start(container), "taped_square": destinations(container)[0]}


def tube_cone_radius(z: float) -> float:
    """The tube's outside radius on its conical tip, ``z`` above its origin (tube frame)."""
    return 0.0045 + (TUBE.body_radius - 0.0045) * z / TUBE.cone_height


def holder_profile() -> list[tuple[float, float]]:
    """The holder as a solid of revolution, outside bottom to the centre of the pocket floor (holder frame)."""
    z0 = HOLDER_TUBE_Z
    lo, hi = HOLDER_SEAT_R
    z_lo = z0 + (lo - 0.0045) / (TUBE.body_radius - 0.0045) * TUBE.cone_height
    z_hi = z0 + (hi - 0.0045) / (TUBE.body_radius - 0.0045) * TUBE.cone_height
    seat = [(r, z0 + (r - 0.0045) / (TUBE.body_radius - 0.0045) * TUBE.cone_height)
            for r in np.linspace(hi, lo, 6)]
    return [(HOLDER_RADIUS - 0.002, 0.0), (HOLDER_RADIUS, 0.002), (HOLDER_RADIUS, HOLDER_HEIGHT - 0.002),
            (HOLDER_RADIUS - 0.002, HOLDER_HEIGHT), (HOLDER_BORE + HOLDER_CHAMFER, HOLDER_HEIGHT),
            (HOLDER_BORE, HOLDER_HEIGHT - HOLDER_CHAMFER), (HOLDER_BORE, z_hi + 0.002), (hi + 0.0002, z_hi),
            *seat[1:], (lo, max(z_lo - 0.003, 0.001)), (0.0, max(z_lo - 0.003, 0.001))]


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
