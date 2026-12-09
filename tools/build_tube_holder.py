"""The EHSBench tube holder as a printable CAD model: STEP for printing/editing, STL meshes for the simulation.

A single 50 mL conical tube (Falcon-type, 28 mm body, 15 mm conical tip) stands in it upright while a one-armed
robot unscrews its cap. Two printed parts:

  base    PETG. A 100 mm flange with four M6 counterbored holes on a 50 mm square (a 25 mm optical breadboard's
          grid) and a 56 mm boss, 50 mm tall, with a 29.2 mm bore (0.6 mm clearance round the tube) chamfered at
          the top, and a D-shaped pocket at the bottom for the insert.
  insert  TPU 95A (rubber-like). A D-shaped plug pressed into the pocket (the flat stops it turning). Its bore ends
          in a conical seat that is the tube's own cone: pressing the cap down while turning it wedges the tip in
          the rubber, which holds the tube against the cap's torque; lifted, the tube comes straight out.
  A 6 mm drain runs through both, for spills and so the press fit can let its air out.

Dimensions come from vr_leader_bench/ehsbench/geometry.py (HOLDER_*, TUBE), so the printed part and the simulated
one are the same. Run with a Python that has CadQuery (it is not a dependency of the package):

    uv venv .cache/cad-venv --python 3.12 && VIRTUAL_ENV=.cache/cad-venv uv pip install cadquery
    .cache/cad-venv/bin/python tools/build_tube_holder.py

Writes assets/props/tube_holder/: tube_holder.step (both parts, as an assembly), tube_holder_base.step,
tube_holder_insert.step, and tube_holder_base.stl / tube_holder_insert.stl (metres, z up, origin at the centre of
the underside), which the simulation loads.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import cadquery as cq

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from vr_leader_bench.ehsbench import geometry as geo  # noqa: E402

OUT = REPO / "assets" / "props" / "tube_holder"
MM = 1000.0

# All in millimetres here.
FLANGE_D, FLANGE_T = 100.0, 6.0
BOSS_D = 56.0
HEIGHT = geo.HOLDER_HEIGHT * MM                   # 50
BORE_D = 2 * geo.HOLDER_BORE * MM                 # 29.2
CHAMFER = geo.HOLDER_CHAMFER * MM                 # 5
FLOOR_T = 3.0                                     # base floor under the insert
INSERT_D = 40.0
INSERT_H = 24.0
INSERT_FLOOR_T = 2.0
FLAT = 17.0                                       # the D-flat: this far from the axis
PRESS_FIT = 0.15                                  # the insert is this much larger than its pocket (radius)
DRAIN_D = 6.0
HOLE_SQUARE = 50.0                                # M6 holes on this square: 2 x 25 mm breadboard pitch
M6_CLEAR, M6_CBORE_D, M6_CBORE_DEPTH = 6.6, 11.0, 3.0
TUBE_Z = geo.HOLDER_TUBE_Z * MM                   # the tube's tip above the underside when seated
assert abs(TUBE_Z - (FLOOR_T + INSERT_FLOOR_T + 1.0)) < 1e-6, "the tube's tip must sit 1 mm above the insert floor"


def tube_cone_r(z_mm: float) -> float:
    """The tube's outside radius at height z (mm) above the holder's underside, on its conical tip."""
    return geo.tube_cone_radius((z_mm - TUBE_Z) / MM) * MM


def _d_shape(diameter: float, height: float, z0: float) -> cq.Workplane:
    """A disc with one flat: everything beyond x = FLAT is cut off."""
    disc = cq.Workplane("XY").workplane(offset=z0).circle(diameter / 2).extrude(height)
    left = -diameter / 2 - 1.0
    keep = cq.Workplane("XY").workplane(offset=z0).center((left + FLAT) / 2, 0.0) \
        .rect(FLAT - left, diameter + 2.0).extrude(height)
    return disc.intersect(keep)


def seat_cavity() -> list[tuple[float, float]]:
    """The insert's cavity, as an (r, z) outline from the axis: tip pocket, conical seat, bore up to its top."""
    lo, hi = geo.HOLDER_SEAT_R[0] * MM, geo.HOLDER_SEAT_R[1] * MM
    z_lo = TUBE_Z + (lo - 4.5) / (geo.TUBE.body_radius * MM - 4.5) * geo.TUBE.cone_height * MM
    z_hi = TUBE_Z + (hi - 4.5) / (geo.TUBE.body_radius * MM - 4.5) * geo.TUBE.cone_height * MM
    floor = FLOOR_T + INSERT_FLOOR_T
    seat = [(r, TUBE_Z + (r - 4.5) / (geo.TUBE.body_radius * MM - 4.5) * geo.TUBE.cone_height * MM)
            for r in (lo + (hi - lo) * k / 8 for k in range(9))]
    top = FLOOR_T + INSERT_H
    return [(0.0, floor), (lo, floor), *seat, (hi + 0.2, z_hi + 0.3), (BORE_D / 2, z_hi + 1.5),
            (BORE_D / 2, top + 1.0), (0.0, top + 1.0)], (z_lo, z_hi)


def cavity_solid() -> cq.Workplane:
    """The insert's cavity from exact primitives (a revolved outline gave a stray ring): the tip pocket, the
    conical seat (the tube's own cone), a short lead from the seat to the bore, and the bore up past the top."""
    _, (z_lo, z_hi) = seat_cavity()
    lo, hi = geo.HOLDER_SEAT_R[0] * MM, geo.HOLDER_SEAT_R[1] * MM
    floor = FLOOR_T + INSERT_FLOOR_T
    top = FLOOR_T + INSERT_H + 1.0
    bore = BORE_D / 2
    lead = 1.5
    parts = [cq.Solid.makeCylinder(lo, z_lo - floor, cq.Vector(0, 0, floor)),
             cq.Solid.makeCone(lo, hi, z_hi - z_lo, cq.Vector(0, 0, z_lo)),
             cq.Solid.makeCone(hi, bore, lead, cq.Vector(0, 0, z_hi)),
             cq.Solid.makeCylinder(bore, top - z_hi - lead, cq.Vector(0, 0, z_hi + lead))]
    cavity = cq.Workplane("XY").add(parts[0])
    for part in parts[1:]:
        cavity = cavity.union(cq.Workplane("XY").add(part))
    return cavity


def build_insert() -> cq.Workplane:
    body = _d_shape(INSERT_D + 2 * PRESS_FIT, INSERT_H, FLOOR_T)
    body = body.cut(cavity_solid())
    drain = cq.Workplane("XY").circle(DRAIN_D / 2).extrude(HEIGHT)
    body = body.cut(drain)
    try:   # a lead-in on the insert's bottom edge, so it presses in straight
        body = body.faces("<Z").edges().chamfer(0.6)
    except Exception:
        pass
    return body


def build_base() -> cq.Workplane:
    flange = cq.Workplane("XY").circle(FLANGE_D / 2).extrude(FLANGE_T)
    boss = cq.Workplane("XY").circle(BOSS_D / 2).extrude(HEIGHT)
    base = flange.union(boss)
    try:
        base = base.faces(">Z[1]").edges(cq.selectors.RadiusNthSelector(0)).fillet(3.0)   # boss into flange
    except Exception:
        pass
    try:
        base = base.faces(">Z").edges().fillet(1.5)
    except Exception:
        pass
    # The bore, chamfered at the top; the D pocket for the insert below it; the drain.
    z0 = FLOOR_T + INSERT_H - 0.5
    bore = cq.Workplane("XY").add(cq.Solid.makeCylinder(BORE_D / 2, HEIGHT - CHAMFER - z0, cq.Vector(0, 0, z0)))
    bore = bore.union(cq.Workplane("XY").add(
        cq.Solid.makeCone(BORE_D / 2, BORE_D / 2 + CHAMFER + 0.01, CHAMFER + 0.01, cq.Vector(0, 0, HEIGHT - CHAMFER))))
    base = base.cut(bore)
    base = base.cut(_d_shape(INSERT_D, INSERT_H + 0.01, FLOOR_T))
    base = base.cut(cq.Workplane("XY").circle(DRAIN_D / 2).extrude(FLOOR_T + 0.01))
    # M6 counterbored holes on the 50 mm square (clear of the boss: on the flange's diagonal).
    corner = HOLE_SQUARE / 2
    assert math.hypot(corner, corner) > BOSS_D / 2 + M6_CBORE_D / 2 + 1.0, "the M6 counterbores must clear the boss"
    for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        x, y = sx * corner, sy * corner
        hole = cq.Workplane("XY").center(x, y).circle(M6_CLEAR / 2).extrude(FLANGE_T + 0.01)
        cbore = cq.Workplane("XY").workplane(offset=FLANGE_T - M6_CBORE_DEPTH).center(x, y) \
            .circle(M6_CBORE_D / 2).extrude(M6_CBORE_DEPTH + 0.01)
        base = base.cut(hole).cut(cbore)
    try:   # elephant's-foot relief on the first layer
        base = base.faces("<Z").edges(cq.selectors.RadiusNthSelector(-1)).chamfer(0.5)
    except Exception:
        pass
    return base


def export_stl(shape: cq.Workplane, path: Path) -> None:
    """STL in metres (the simulation's unit), fine enough for contact on the seat."""
    scaled = shape.val().scale(1.0 / MM)
    cq.exporters.export(cq.Workplane().add(scaled), str(path), tolerance=0.00005, angularTolerance=0.15)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    base, insert = build_base(), build_insert()
    assembly = cq.Assembly(name="ehsbench_tube_holder")
    assembly.add(base, name="base_PETG", color=cq.Color(0.85, 0.45, 0.10))
    assembly.add(insert, name="insert_TPU95A", color=cq.Color(0.08, 0.08, 0.09))
    assembly.export(str(OUT / "tube_holder.step"))
    cq.exporters.export(base, str(OUT / "tube_holder_base.step"))
    cq.exporters.export(insert, str(OUT / "tube_holder_insert.step"))
    export_stl(base, OUT / "tube_holder_base.stl")
    export_stl(insert, OUT / "tube_holder_insert.stl")
    for name, part in (("base", base), ("insert", insert)):
        bb = part.val().BoundingBox()
        print(f"{name}: {bb.xlen:.1f} x {bb.ylen:.1f} x {bb.zlen:.1f} mm, volume {part.val().Volume() / 1000:.1f} cm3, "
              f"valid {part.val().isValid()}")
    print(f"wrote {OUT.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
