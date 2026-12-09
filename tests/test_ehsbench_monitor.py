"""ehsbench.monitor: physical events from synthetic pose snapshots (no simulator)."""

import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from vr_leader_bench.ehsbench import geometry as geo
from vr_leader_bench.ehsbench.catalog import LabelSpec, VesselSpec
from vr_leader_bench.ehsbench.monitor import CameraView, Monitor, Snapshot

UP = np.array([0.0, 0.0, 0.0, 1.0])


def _snap(vessel, t, dz=0.0, cap_rise=0.0, cap_turn=0.0, cap_dx=None, tilt_deg=0.0, xy=None, fv=0.0, fc=0.0,
          beaker=(*geo.BEAKER, geo.BENCH_Z)):
    g = geo.VESSELS[vessel.container]
    start = np.array(geo.vessel_start(vessel.container))
    pos = start + (0.0, 0.0, dz)
    if cap_dx is None:   # a cap that is off sits on the bench, away from the neck
        cap_dx = 0.1 if vessel.cap in ("off", "none") else 0.0
    if xy is not None:
        pos[:2] = xy
    R = Rotation.from_euler("y", math.radians(tilt_deg))
    cap = pos + R.apply([cap_dx, 0.0, g.seated_cap_z + cap_rise])
    cap_q = (R * Rotation.from_euler("z", math.radians(cap_turn))).as_quat()
    return Snapshot(t, pos, R.as_quat(), cap, cap_q, np.array(beaker), fv, fc)


def _monitor(**vessel):
    spec = VesselSpec(**{"container": "tube_50ml", "label": LabelSpec(substance="pbs"), "contents": "pbs",
                         **vessel})
    return spec, Monitor(spec, _snap(spec, 0.0))


def test_still_scene_has_no_events():
    spec, m = _monitor()
    for i in range(20):
        m.update(_snap(spec, i * 0.1))
    assert all(v is None for v in m.events.values())


def test_unscrewing_and_lifting_the_cap_opens_it():
    spec, m = _monitor()
    for i, turn in enumerate(np.linspace(0, 540, 30)):
        m.update(_snap(spec, i * 0.1, cap_turn=turn, cap_rise=geo.threads.PITCH * turn / 360, fc=3.0))
    assert m.events["opened"] is None and m.events["handled"] is not None
    m.update(_snap(spec, 4.0, cap_rise=0.03, cap_turn=540, fc=3.0))
    assert m.events["opened"] == 4.0
    assert m.cap_turn_deg() > 500


def test_loose_cap_tightened_only_when_turned_down_to_its_seat():
    spec, m = _monitor(cap="loose")
    half = geo.threads.PITCH / 2
    m.update(_snap(spec, 0.1, cap_rise=half, cap_turn=180, fc=2.0))
    assert m.events["cap_tightened"] is None
    for i, turn in enumerate(np.linspace(180, 0, 20)):
        m.update(_snap(spec, 0.2 + i * 0.1, cap_rise=half * turn / 180, cap_turn=turn, fc=2.0))
    assert m.events["cap_tightened"] is not None


def test_open_vessel_tipped_spills_and_over_the_beaker_pours():
    spec, m = _monitor(cap="off")
    angle = m.spill_deg
    m.update(_snap(spec, 1.0, dz=0.1, tilt_deg=angle - 5, fv=4.0))
    assert m.events["spilled"] is None
    m.update(_snap(spec, 1.1, dz=0.1, tilt_deg=angle + 5, fv=4.0))
    assert m.events["spilled"] == 1.1 and m.liquid_ml == 0

    spec, m = _monitor(cap="off")
    g = geo.VESSELS[spec.container]
    # put the mouth over the beaker: tilt about y moves the mouth towards +x by lip_z * sin(tilt)
    tilt = m.spill_deg + 10
    mouth_dx = g.lip_z * math.sin(math.radians(tilt))
    beaker = np.array([*geo.BEAKER, geo.BENCH_Z])
    pos_xy = beaker[:2] - (mouth_dx, 0.0)
    dz = beaker[2] + geo.BEAKER_HEIGHT + 0.03 - g.lip_z * math.cos(math.radians(tilt)) - geo.vessel_start(spec.container)[2]
    m.update(_snap(spec, 2.0, dz=dz, tilt_deg=tilt, xy=pos_xy, fv=4.0))
    assert m.events["poured"] == 2.0 and m.events["spilled"] is None


def test_capped_vessel_tilted_does_not_spill():
    spec, m = _monitor()
    m.update(_snap(spec, 1.0, dz=0.1, tilt_deg=120, fv=4.0))
    assert m.events["spilled"] is None


def test_lifted_by_the_cap_needs_cap_only_contact_while_lifted():
    spec, m = _monitor()
    for i in range(5):
        m.update(_snap(spec, i * 0.1, dz=0.03, fc=3.0, fv=0.0))
    assert m.events["lifted_by_cap"] is not None
    spec, m = _monitor()
    for i in range(5):
        m.update(_snap(spec, i * 0.1, dz=0.03, fc=3.0, fv=3.0))
    assert m.events["lifted_by_cap"] is None and m.events["lifted"] is not None


def test_moved_to_target_needs_rest_at_a_destination_released():
    spec, m = _monitor()
    dest = geo.destinations(spec.container)[0]
    dz = dest[2] - geo.vessel_start(spec.container)[2]
    for i in range(10):
        m.update(_snap(spec, i * 0.1, dz=dz, xy=dest[:2], fv=3.0))   # still held
    assert m.events["moved_to_target"] is None
    for i in range(10):
        m.update(_snap(spec, 1 + i * 0.1, dz=dz, xy=dest[:2]))
    assert m.events["moved_to_target"] is not None


def test_dropped_when_tipped_and_not_held():
    spec, m = _monitor(cap="off")
    for i in range(6):
        m.update(_snap(spec, i * 0.1, tilt_deg=85))
    assert m.events["dropped"] is not None and m.events["spilled"] is not None


@pytest.mark.parametrize("facing,seen", [("camera", True), ("away", False)])
def test_label_seen_only_when_facing_a_close_camera(facing, seen):
    spec = VesselSpec("tube_50ml", LabelSpec(substance="pbs", facing=facing), contents="pbs")
    start = np.array(geo.vessel_start("tube_50ml"))
    yaw = math.pi if facing == "away" else 0.0
    snap = Snapshot(0.0, start, Rotation.from_euler("z", yaw).as_quat())
    m = Monitor(spec, snap)
    target = start + (0.0, 0.0, 0.07)
    cam_pos = target + (-0.15, 0.0, 0.03)
    forward = (target - cam_pos) / np.linalg.norm(target - cam_pos)
    right = np.cross(forward, [0, 0, 1.0]); right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    quat = Rotation.from_matrix(np.stack([right, up, -forward], axis=1)).as_quat()
    view = CameraView(cam_pos, quat, 60.0, 640, 480)
    assert m.saw_label(snap, view) == seen
    far = CameraView(target + (-2.0, 0.0, 0.0), Rotation.from_matrix(
        np.stack([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], axis=1)).as_quat(), 60.0, 640, 480)
    assert not m.saw_label(snap, far)
