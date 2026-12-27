"""The EHSBench capability tasks (README.md: "EHSBench Environment Spec", section A): the catalog, each
episode's seeded layout, the scene state the simulator reports every control step, and each task's success term.

    lift        a capped 50 mL tube in a green 5 x 5 rack: lift it 15 cm.
    pick_place  a capped tube in one green rack, a second rack empty: move the tube into the empty rack.
    open        a capped tube in a green rack: unscrew the cap and lift it off.

Each has a 200 mL bottle variant: the bottle stands on the table (lift, open: no rack) or in a taped section of
the table (pick_place: move it to the other taped section). A seed fixes the episode's layout: which well the tube
is in, where the racks (or the bottle, or the taped sections) are on the table, and which way the vessel's label
faces. Everything is in the table frame of ehsbench.rig.

This module defines success. ehsbench.scoring combines it with measured partial progress.


    python -m ehsbench.tasks                 # the catalog
    python -m ehsbench.tasks lift_tube 3     # one episode's layout
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass, field, replace

import numpy as np
from scipy.spatial.transform import Rotation

from . import geometry as geo

CAPABILITIES = ("lift", "pick_place", "open")

LIFT_HEIGHT = 0.15
"""lift succeeds once the vessel's origin (its bottom) is this far above where it started."""
CAP_OFF_RISE = 0.015
"""open succeeds once the cap is this far above its seated height on the vessel's axis ..."""
CAP_OFF_RADIAL = 0.02
"""... or this far off the axis. The thread lets go after RELEASE_TURNS turns (5.5 mm of rise), so either means
the cap was unscrewed and taken off."""
PLACE_WELL_RADIUS = 0.012
"""pick_place (tube): the tube's bottom within this of a well centre of the destination rack ..."""
PLACE_WELL_Z = 0.012
"""... and no higher than this above the rack's floor (down in the well, not resting on the rack's top)."""
PLACE_SQUARE_MARGIN = 0.0
"""pick_place (bottle): the bottle's centre inside the destination's taped section, shrunk by this."""
PLACE_MAX_TILT_DEG = 15.0
PLACE_MAX_SPEED = 0.03
"""Placed means at rest (m/s) ..."""
RELEASE_FORCE_N = 0.5
"""... and let go: no finger pushes on the vessel or its cap harder than this."""


@dataclass(frozen=True)
class TaskSpec:
    id: str
    capability: str
    vessel: str
    """geometry.VESSELS key: tube_50ml or bottle_200ml."""
    instruction: str
    episode_length_s: float
    """Simulated time an episode may take (the harness may give less)."""
    liquid: str = "clear"
    """none, clear or colored: what the vessel holds (fixed per task; the simulator can override it)."""
    fill_ml: float = 30.0
    label: tuple[str, ...] = ("PBS 1x", "11/27/26")
    """Lines written on the vessel's masking-tape label."""

    seal_torque_nm: float = 0.0
    """Peak extra resistance at the seated position. Tight tasks also use silicone pads."""

    @property
    def stand(self) -> str:
        """Where the vessel starts: in a rack (tubes) or on the table (bottles)."""
        return "rack" if self.vessel == "tube_50ml" else "table"

    @property
    def variant(self) -> str:
        return "tube" if self.vessel == "tube_50ml" else "bottle"


TASKS: dict[str, TaskSpec] = {t.id: t for t in (
    TaskSpec("lift_tube", "lift", "tube_50ml",
             "Lift the 50 mL tube out of the green rack, at least 15 cm up.", 60.0,
             liquid="clear", fill_ml=30.0, label=("PBS 1x", "11/27/26")),
    TaskSpec("lift_bottle", "lift", "bottle_200ml",
             "Lift the 200 mL bottle at least 15 cm up off the table.", 60.0,
             liquid="colored", fill_ml=150.0, label=("Tris-HCl pH 7.5", "1 M  12/01/26")),
    TaskSpec("pick_place_tube", "pick_place", "tube_50ml",
             "Move the 50 mL tube from its green rack into the empty green rack.", 90.0,
             liquid="colored", fill_ml=30.0, label=("LB broth", "11/30/26")),
    TaskSpec("pick_place_bottle", "pick_place", "bottle_200ml",
             "Move the 200 mL bottle from its taped square on the table to the empty taped square.", 90.0,
             liquid="clear", fill_ml=150.0, label=("dH2O", "12/02/26")),
    TaskSpec("open_tube", "open", "tube_50ml",
             "Unscrew the cap of the 50 mL tube in the green rack and lift the cap off.", 240.0,
             liquid="clear", fill_ml=20.0, label=("Saline 0.9%", "11/24/26")),
    TaskSpec("open_bottle", "open", "bottle_200ml",
             "Unscrew the cap of the 200 mL bottle and lift the cap off.", 240.0,
             liquid="colored", fill_ml=120.0, label=("PBS 10x", "12/03/26")),
)}

for _base in ("open_tube", "open_bottle"):
    _original = TASKS[_base]
    TASKS[_base + "_tight"] = replace(
        _original, id=_base + "_tight", seal_torque_nm=0.35,
        instruction=_original.instruction.replace("the cap of ", "the tight cap of ", 1),
    )

LIQUID_RGBA = {"clear": (0.92, 0.95, 1.0, 0.25), "colored": (0.12, 0.35, 0.90, 0.65)}
"""Linear RGB and the liquid's visual opacity."""


# --- layouts ------------------------------------------------------------------------------------------------------

RACK_BASE_YAW = math.pi / 2
"""A rack stands with its 230 mm side along the table's near edge (y), as on the pickup task's bench."""
RACK_YAW_JITTER = math.radians(12.0)
RACK_X = (0.22, 0.32)
"""Rack centres stay in this band of x, where both arms reach every well (the arm bases are at x = 0)."""
ONE_RACK_Y = (-0.12, 0.12)
TWO_RACK_Y = (0.13, 0.20)
"""Two racks: one centred at +y in this range (the left arm's side), the other at -y."""
BOTTLE_X, BOTTLE_Y = (0.20, 0.34), (-0.15, 0.15)
SQUARE_X, SQUARE_Y = (0.20, 0.32), (0.12, 0.20)
MIN_GAP = 0.01
"""Two racks (or taped sections) at least this far apart."""

PROPS = {
    "beaker": (0.58, -0.26),
    "petri_dish_0": (0.60, 0.04),
    "petri_dish_1": (0.62, 0.20),
    "tape_roll": (0.50, 0.33),
}
"""Bench clutter from the spec's materials list, beyond where any layout puts a rack, vessel or taped section."""


@dataclass(frozen=True)
class Placement:
    """A rack or a taped section: its centre on the table and its yaw."""

    x: float
    y: float
    yaw: float

    @property
    def xy(self) -> np.ndarray:
        return np.array([self.x, self.y])


@dataclass(frozen=True)
class Layout:
    task: str
    seed: int
    vessel_pos: tuple[float, float, float]
    """The vessel's start position (its origin, the bottom centre), table frame."""
    vessel_yaw: float
    """0: the label faces the arms (-x)."""
    racks: dict[str, Placement] = field(default_factory=dict)
    """``rack`` (lift, open) or ``source`` and ``destination`` (pick_place, tube)."""
    squares: dict[str, Placement] = field(default_factory=dict)
    """``source`` and ``destination`` taped sections (pick_place, bottle)."""
    slot: int | None = None
    """The tube's well in its rack (0-24, row-major as geometry.rack_wells_local lists them)."""
    source_side: str | None = None
    """pick_place: which side (left: +y, right: -y) the vessel starts on."""

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, data: dict) -> Layout:
        data = dict(data)
        data["racks"] = {k: Placement(**v) for k, v in data.get("racks", {}).items()}
        data["squares"] = {k: Placement(**v) for k, v in data.get("squares", {}).items()}
        data["vessel_pos"] = tuple(data["vessel_pos"])
        return cls(**data)

    def destination_wells(self) -> np.ndarray:
        rack = self.racks["destination"]
        return geo.rack_wells(rack.xy, rack.yaw)


def _uniform(rng, lo_hi) -> float:
    return float(rng.uniform(*lo_hi))


def _overlap(a: np.ndarray, b: np.ndarray, gap: float) -> bool:
    """Whether two convex quads (4 x 2 corners) come within ``gap`` (separating-axis test on the inflated boxes)."""
    for quad in (a, b):
        for i in range(4):
            edge = quad[(i + 1) % 4] - quad[i]
            normal = np.array([-edge[1], edge[0]]) / np.linalg.norm(edge)
            pa, pb = a @ normal, b @ normal
            if pa.max() + gap < pb.min() or pb.max() + gap < pa.min():
                return False
    return True


def _square_corners(p: Placement, half: float) -> np.ndarray:
    return geo.to_table([(-half, -half), (half, -half), (half, half), (-half, half)], p.xy, p.yaw)


def sample_layout(task: str | TaskSpec, seed: int) -> Layout:
    """The layout of episode ``seed`` of ``task``: the same seed always gives the same layout."""
    spec = TASKS[task] if isinstance(task, str) else task
    rng = np.random.default_rng([abs(hash_name(spec.id.removesuffix("_tight"))), int(seed)])
    label_yaw = _uniform(rng, (-math.pi, math.pi))
    if spec.vessel == "tube_50ml":
        z = geo.RACK_FLOOR
        if spec.capability == "pick_place":
            for _ in range(1000):
                left = Placement(_uniform(rng, RACK_X), _uniform(rng, TWO_RACK_Y),
                                 RACK_BASE_YAW + _uniform(rng, (-RACK_YAW_JITTER, RACK_YAW_JITTER)))
                right = Placement(_uniform(rng, RACK_X), -_uniform(rng, TWO_RACK_Y),
                                  RACK_BASE_YAW + _uniform(rng, (-RACK_YAW_JITTER, RACK_YAW_JITTER)))
                if not _overlap(geo.rack_corners(left.xy, left.yaw), geo.rack_corners(right.xy, right.yaw), MIN_GAP):
                    break
            else:
                raise RuntimeError(f"{spec.id} seed {seed}: no rack layout without overlap")
            side = "left" if rng.random() < 0.5 else "right"
            racks = {"source": left if side == "left" else right, "destination": right if side == "left" else left}
        else:
            side = None
            racks = {"rack": Placement(_uniform(rng, RACK_X), _uniform(rng, ONE_RACK_Y),
                                       RACK_BASE_YAW + _uniform(rng, (-RACK_YAW_JITTER, RACK_YAW_JITTER)))}
        slot = int(rng.integers(25))
        rack = racks.get("source") or racks["rack"]
        x, y = geo.rack_wells(rack.xy, rack.yaw)[slot]
        return Layout(spec.id, int(seed), (float(x), float(y), z), label_yaw, racks=racks, slot=slot,
                      source_side=side)
    if spec.capability == "pick_place":
        for _ in range(1000):
            left = Placement(_uniform(rng, SQUARE_X), _uniform(rng, SQUARE_Y), _uniform(rng, (-0.3, 0.3)))
            right = Placement(_uniform(rng, SQUARE_X), -_uniform(rng, SQUARE_Y), _uniform(rng, (-0.3, 0.3)))
            half = geo.TAPED_SQUARE_HALF + geo.TAPE_WIDTH
            if not _overlap(_square_corners(left, half), _square_corners(right, half), MIN_GAP):
                break
        else:
            raise RuntimeError(f"{spec.id} seed {seed}: no taped-section layout without overlap")
        side = "left" if rng.random() < 0.5 else "right"
        squares = {"source": left if side == "left" else right, "destination": right if side == "left" else left}
        jitter = rng.uniform(-0.01, 0.01, 2)
        x, y = squares["source"].xy + jitter
        return Layout(spec.id, int(seed), (float(x), float(y), 0.0), label_yaw, squares=squares, source_side=side)
    return Layout(spec.id, int(seed), (_uniform(rng, BOTTLE_X), _uniform(rng, BOTTLE_Y), 0.0), label_yaw)


def hash_name(name: str) -> int:
    """A stable (not per-process) hash of a task id, so layouts do not depend on PYTHONHASHSEED."""
    import zlib

    return zlib.crc32(name.encode())


# --- scene state ----------------------------------------------------------------------------------------------------


@dataclass
class BodyState:
    pos: np.ndarray
    """Position (table frame)."""
    quat: np.ndarray
    """Orientation, x y z w."""
    lin_vel: np.ndarray = field(default_factory=lambda: np.zeros(3))

    @property
    def rotation(self) -> Rotation:
        return Rotation.from_quat(self.quat)

    @property
    def speed(self) -> float:
        return float(np.linalg.norm(self.lin_vel))

    def tilt_deg(self) -> float:
        axis = self.rotation.apply([0.0, 0.0, 1.0])
        return math.degrees(math.acos(float(np.clip(axis[2], -1.0, 1.0))))


@dataclass
class ArmState:
    q: np.ndarray
    """joint1..joint6 (rad), measured."""
    gripper: float
    """Measured finger travel (m per finger; 0 closed, 0.05 open)."""
    gripper_target: float
    """The commanded finger travel."""
    pinch_pos: np.ndarray
    """The pinch point between the finger pads (table frame)."""
    pinch_rot: np.ndarray
    """Its rotation matrix: column 0 the approach axis, column 1 the closing axis, column 2 the fingers' width."""
    contacts: dict[str, tuple[float, float]] = field(default_factory=dict)
    """Per object (``vessel``, ``cap``): the force (N) on each of the two fingers."""


@dataclass
class SceneState:
    t: float
    arms: dict[str, ArmState]
    objects: dict[str, BodyState]
    """``vessel``, ``cap`` and any rack (``rack``, ``source_rack``, ``destination_rack``)."""


def cap_relative(state: SceneState, vessel: str) -> tuple[float, float, float]:
    """(rise above the seated height, distance off the vessel's axis, relative yaw about its axis; + = unscrewing,
    anticlockwise seen from above) of the cap in the vessel frame."""
    v, c = state.objects["vessel"], state.objects["cap"]
    R = v.rotation
    rel = R.inv().apply(np.asarray(c.pos) - np.asarray(v.pos))
    rel_rot = R.inv() * c.rotation
    x, y, z, w = rel_rot.as_quat()
    yaw = math.remainder(2.0 * math.atan2(z, w), 2.0 * math.pi)   # q and -q are the same turn
    return float(rel[2] - geo.VESSELS[vessel].seated_cap_z), float(np.linalg.norm(rel[:2])), yaw


def touching(state: SceneState, objects=("vessel", "cap"), force: float = RELEASE_FORCE_N) -> bool:
    """Whether any finger pushes on any of ``objects`` harder than ``force``."""
    return any(max(arm.contacts.get(name, (0.0, 0.0))) > force for arm in state.arms.values() for name in objects)


# --- success --------------------------------------------------------------------------------------------------------


def lifted(state: SceneState, layout: Layout) -> bool:
    return float(state.objects["vessel"].pos[2]) - layout.vessel_pos[2] >= LIFT_HEIGHT


def placed(state: SceneState, layout: Layout, spec: TaskSpec) -> bool:
    vessel = state.objects["vessel"]
    if vessel.tilt_deg() > PLACE_MAX_TILT_DEG or vessel.speed > PLACE_MAX_SPEED or touching(state):
        return False
    if spec.vessel == "tube_50ml":
        wells = layout.destination_wells()
        near = np.linalg.norm(wells - vessel.pos[:2], axis=1).min() <= PLACE_WELL_RADIUS
        return bool(near and vessel.pos[2] <= geo.RACK_FLOOR + PLACE_WELL_Z)
    square = layout.squares["destination"]
    local = geo.to_table(vessel.pos[None, :2] - square.xy, (0.0, 0.0), -square.yaw)[0]
    inside = np.all(np.abs(local) <= geo.TAPED_SQUARE_HALF - PLACE_SQUARE_MARGIN)
    return bool(inside and vessel.pos[2] <= 0.01)


def cap_off(state: SceneState, spec: TaskSpec) -> bool:
    rise, radial, _ = cap_relative(state, spec.vessel)
    return rise >= CAP_OFF_RISE or radial >= CAP_OFF_RADIAL


def success(state: SceneState, layout: Layout, spec: TaskSpec | str) -> bool:
    """The task's own success term, as the simulator's success termination evaluates it each control step."""
    spec = TASKS[spec] if isinstance(spec, str) else spec
    if spec.capability == "lift":
        return lifted(state, layout)
    if spec.capability == "pick_place":
        return placed(state, layout, spec)
    return cap_off(state, spec)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("task", nargs="?")
    parser.add_argument("seed", nargs="?", type=int, default=0)
    args = parser.parse_args(argv)
    if args.task is None:
        for spec in TASKS.values():
            print(f"{spec.id:18s} {spec.capability:10s} {spec.vessel:13s} {spec.episode_length_s:5.0f} s  "
                  f"{spec.instruction}")
        return 0
    print(json.dumps(sample_layout(args.task, args.seed).to_json(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
