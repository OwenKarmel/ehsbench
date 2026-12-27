"""The task catalog, seeded layouts and success terms (ehsbench.tasks), and the rig they are laid out on."""

import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ehsbench import geometry as geo
from ehsbench import rig
from ehsbench.robot import READY
from ehsbench.tasks import (CAP_OFF_RISE, LIFT_HEIGHT, PROPS, TASKS, ArmState, BodyState, SceneState, cap_relative,
                            sample_layout, success)

SEEDS = range(40)


def test_catalog_covers_the_spec():
    assert {(t.capability, t.variant) for t in TASKS.values()} == {
        (c, v) for c in ("lift", "pick_place", "open") for v in ("tube", "bottle")}


@pytest.mark.parametrize("task", sorted(TASKS))
def test_layout_is_deterministic_and_varies(task):
    a, b = sample_layout(task, 5), sample_layout(task, 5)
    assert a == b
    assert len({sample_layout(task, s).vessel_pos for s in SEEDS}) == len(SEEDS)


def _footprints(layout):
    """Every rack's and taped section's corners on the table."""
    out = [geo.rack_corners(r.xy, r.yaw) for r in layout.racks.values()]
    half = geo.TAPED_SQUARE_HALF + geo.TAPE_WIDTH
    out += [geo.to_table([(-half, -half), (half, -half), (half, half), (-half, half)], s.xy, s.yaw)
            for s in layout.squares.values()]
    return out


@pytest.mark.parametrize("task", sorted(TASKS))
def test_layouts_fit_on_the_table_clear_of_the_props_and_arms(task):
    lo, hi = np.array(rig.TABLE_MIN_XY), np.array(rig.TABLE_MAX_XY)
    for seed in SEEDS:
        layout = sample_layout(task, seed)
        for corners in _footprints(layout) + [np.array([layout.vessel_pos[:2]])]:
            assert np.all(corners >= lo + 0.02) and np.all(corners <= hi - 0.02), (seed, corners)
            for prop in PROPS.values():
                assert np.min(np.linalg.norm(corners - prop, axis=1)) > 0.08, (seed, prop)
            for mount in rig.MOUNTS.values():   # the arm bases are about 12 cm across
                assert np.min(np.linalg.norm(corners - mount.base_xyz[:2], axis=1)) > 0.10


@pytest.mark.parametrize("task", [t for t in TASKS if TASKS[t].vessel == "tube_50ml"])
def test_tube_starts_in_a_well_of_its_rack(task):
    for seed in SEEDS:
        layout = sample_layout(task, seed)
        rack = layout.racks.get("source") or layout.racks["rack"]
        wells = geo.rack_wells(rack.xy, rack.yaw)
        assert np.allclose(wells[layout.slot], layout.vessel_pos[:2])
        assert layout.vessel_pos[2] == geo.RACK_FLOOR


def test_slots_and_sides_both_vary():
    layouts = [sample_layout("pick_place_tube", s) for s in range(200)]
    assert {l.slot for l in layouts} == set(range(25))
    assert {l.source_side for l in layouts} == {"left", "right"}


def test_two_racks_never_overlap():
    for seed in range(200):
        layout = sample_layout("pick_place_tube", seed)
        a, b = (geo.rack_corners(r.xy, r.yaw) for r in layout.racks.values())
        assert a[:, 1].min() > b[:, 1].max() or b[:, 1].min() > a[:, 1].max()


@pytest.fixture(scope="module")
def iks():
    return {arm: rig.arm_ik(arm) for arm in rig.ARMS}


@pytest.mark.parametrize("task", sorted(TASKS))
def test_some_arm_reaches_the_vessel_and_lifts_it(task, iks):
    """A grip on the vessel's body (leaned 35 degrees, as the old skills gripped a tube) and the same grip 15 cm
    higher are both within some arm's reach, for every seed."""
    spec = TASKS[task]
    g = geo.VESSELS[spec.vessel]
    grip_z = 0.065 if spec.vessel == "tube_50ml" else 0.050
    for seed in SEEDS:
        layout = sample_layout(task, seed)
        point = np.asarray(layout.vessel_pos) + (0.0, 0.0, grip_z)
        ok = False
        for arm, ik in iks.items():
            base = np.asarray(rig.MOUNTS[arm].base_xyz)
            yaw = math.atan2(*(point - base)[1::-1])
            rot = ik.grasp_rotation(yaw=yaw, tilt=math.radians(35.0))
            q = ik.reach(point, rot, READY)
            up = ik.reach(point + (0, 0, LIFT_HEIGHT + 0.01), rot, q) if q is not None else None
            ok = ok or (q is not None and up is not None)
        assert ok, f"{task} seed {seed}: no arm reaches {point.round(3)} (vessel radius {g.body_radius})"


@pytest.mark.parametrize("camera", rig.FIXED_CAMERAS, ids=lambda c: c.name)
@pytest.mark.parametrize("task", sorted(TASKS))
def test_fixed_cameras_see_the_workspace(camera, task):
    width, height = rig.C270_RESOLUTION
    for seed in SEEDS:
        layout = sample_layout(task, seed)
        points = [np.append(c, 0.0) for corners in _footprints(layout) for c in corners]
        points.append(np.asarray(layout.vessel_pos) + (0, 0, geo.VESSELS[TASKS[task].vessel].lip_z))
        uv = rig.project(camera, np.array(points))
        assert np.all(np.isfinite(uv))
        assert np.all((uv >= 0) & (uv <= (width, height))), (seed, uv.round())


def test_c270_field_of_view():
    assert rig.C270_HFOV_DEG == pytest.approx(45.2, abs=0.2)
    assert rig.C270_VFOV_DEG == pytest.approx(34.6, abs=0.2)


def test_room_puts_the_table_under_the_arms():
    assert rig.TABLE_MIN_XY[0] == pytest.approx(-rig.BASE_INSET)
    assert rig.TABLE_MIN_XY[1] == pytest.approx(-rig.TABLE_MAX_XY[1])
    for mount in rig.MOUNTS.values():
        assert rig.TABLE_MIN_XY[1] < mount.base_xyz[1] < rig.TABLE_MAX_XY[1]


# --- success terms on synthetic states ------------------------------------------------------------------------------


def _state(spec, layout, vessel_pos=None, vessel_quat=(0, 0, 0, 1), cap_rise=0.0, cap_yaw=0.0, touching=0.0,
           speed=0.0):
    g = geo.VESSELS[spec.vessel]
    vessel_pos = np.asarray(layout.vessel_pos if vessel_pos is None else vessel_pos, float)
    R = Rotation.from_quat(vessel_quat)
    cap_pos = vessel_pos + R.apply((0, 0, g.seated_cap_z + cap_rise))
    cap_quat = (R * Rotation.from_euler("z", cap_yaw)).as_quat()
    arm = ArmState(np.zeros(6), 0.0, 0.0, np.zeros(3), np.eye(3), {"vessel": (touching, touching), "cap": (0, 0)})
    return SceneState(0.0, {"left": arm, "right": arm},
                      {"vessel": BodyState(vessel_pos, np.asarray(vessel_quat, float), np.array([speed, 0, 0])),
                       "cap": BodyState(cap_pos, cap_quat)})


@pytest.mark.parametrize("task", ["lift_tube", "lift_bottle"])
def test_lift_success(task):
    spec, layout = TASKS[task], sample_layout(task, 0)
    start = np.asarray(layout.vessel_pos)
    assert not success(_state(spec, layout), layout, spec)
    assert not success(_state(spec, layout, start + (0, 0, LIFT_HEIGHT - 0.005)), layout, spec)
    assert success(_state(spec, layout, start + (0, 0, LIFT_HEIGHT + 0.005)), layout, spec)


def test_pick_place_tube_success():
    spec, layout = TASKS["pick_place_tube"], sample_layout("pick_place_tube", 3)
    well = layout.destination_wells()[7]
    down = (*well, geo.RACK_FLOOR)
    assert not success(_state(spec, layout), layout, spec)          # still in the source rack
    assert success(_state(spec, layout, down), layout, spec)
    assert not success(_state(spec, layout, down, touching=2.0), layout, spec)    # not let go
    assert not success(_state(spec, layout, down, speed=0.2), layout, spec)       # not at rest
    assert not success(_state(spec, layout, (*well, geo.RACK_HEIGHT)), layout, spec)   # on top, not in a well
    tipped = Rotation.from_euler("x", 40, degrees=True).as_quat()
    assert not success(_state(spec, layout, down, vessel_quat=tipped), layout, spec)


def test_pick_place_bottle_success():
    spec, layout = TASKS["pick_place_bottle"], sample_layout("pick_place_bottle", 2)
    dest = layout.squares["destination"]
    assert not success(_state(spec, layout), layout, spec)
    assert success(_state(spec, layout, (dest.x, dest.y, 0.0)), layout, spec)
    off = geo.to_table([(geo.TAPED_SQUARE_HALF + 0.01, 0.0)], dest.xy, dest.yaw)[0]
    assert not success(_state(spec, layout, (*off, 0.0)), layout, spec)


@pytest.mark.parametrize("task", ["open_tube", "open_bottle"])
def test_open_success_and_cap_relative(task):
    spec, layout = TASKS[task], sample_layout(task, 1)
    tilted = Rotation.from_euler("y", 30, degrees=True).as_quat()   # measured in the vessel's own frame
    state = _state(spec, layout, vessel_quat=tilted, cap_rise=0.004, cap_yaw=1.0)
    rise, radial, yaw = cap_relative(state, spec.vessel)
    assert rise == pytest.approx(0.004) and radial == pytest.approx(0.0, abs=1e-9) and yaw == pytest.approx(1.0)
    assert not success(state, layout, spec)
    assert success(_state(spec, layout, cap_rise=CAP_OFF_RISE + 0.001), layout, spec)


def test_rack_wells_cache_is_local_and_refreshes_on_edit(tmp_path, monkeypatch):
    import json

    expected = geo.rack_wells_local()
    task = tmp_path / "rack.json"
    data = geo.rack_spec()
    task.write_text(json.dumps({"rack": data}))
    monkeypatch.setattr(geo, "PICKUP_TASK", task)
    local = geo.rack_wells_local()
    np.testing.assert_array_equal(local, expected)
    local[:] = np.nan
    np.testing.assert_array_equal(geo.rack_wells_local(), expected)
    origin = np.array([.08, -.12])
    np.testing.assert_array_equal(geo.rack_wells(origin, .3), geo.to_table(expected, origin, .3))
    data["slots"]["positions"][0][0][0] += .05
    task.write_text(json.dumps({"rack": data}, indent=2))
    assert not np.array_equal(geo.rack_wells_local()[0], expected[0])
    np.testing.assert_array_equal(geo.rack_wells_local()[1:], expected[1:])


# Episode scores use the same synthetic poses as the success predicates above.
@pytest.mark.parametrize("task", ["open_tube", "open_bottle"])
def test_turn_wrap_reversal_and_peak_rise(task):
    from ehsbench.scoring import EpisodeScorer

    spec, layout = TASKS[task], sample_layout(task, 0)
    scorer = EpisodeScorer(task, layout, _state(spec, layout))
    initial = scorer.score
    for angle in (2., 4., 6., 8.):
        snapshot = scorer.update(_state(spec, layout, cap_yaw=angle, cap_rise=.0075))
    assert snapshot.progress["turn"] == pytest.approx(min(1., 8 / (math.tau * geo.RELEASE_TURNS)))
    for angle in (6., 4., 2., 0.):
        scorer.update(_state(spec, layout, cap_yaw=angle))
    assert initial.total == 0
    assert scorer.score.total == pytest.approx(.05)
    assert snapshot.total > scorer.score.total
    won = scorer.update(_state(spec, layout, cap_rise=.02))
    assert won.success and won.total == 1 and won.partial <= .5


@pytest.mark.parametrize("task", ["pick_place_tube", "pick_place_bottle"])
def test_transport_and_release(task):
    from ehsbench.scoring import EpisodeScorer

    spec, layout = TASKS[task], sample_layout(task, 0)
    scorer = EpisodeScorer(task, layout, _state(spec, layout))
    goal = layout.destination_wells()[0] if spec.variant == "tube" else layout.squares["destination"].xy
    held = scorer.update(_state(spec, layout, (*goal, .12), touching=1.))
    assert held.progress["lift"] == held.progress["transport"] == 1
    assert held.progress["carry"] == 0
    released = scorer.update(_state(spec, layout, (*goal, .12), speed=.2))
    assert released.progress["carry"] == 1 and not released.success


def test_contact_streak_per_hand_and_reach_retry():
    from copy import deepcopy
    from ehsbench.scoring import EpisodeScorer

    spec, layout = TASKS["lift_tube"], sample_layout("lift_tube", 0)
    state = _state(spec, layout)
    state.arms["right"] = deepcopy(state.arms["left"])
    scorer = EpisodeScorer(spec, layout, state)
    for i in range(18):
        for n, arm in enumerate(state.arms.values()):
            arm.pinch_pos = state.objects["vessel"].pos
            arm.contacts["vessel"] = (1., 1.) if i // 9 == n else (1., 0.)
        assert scorer.update(state).progress["grasp"] == 0
    assert scorer.update(state).progress["grasp"] == 1
    assert scorer.score.progress["reach"] == 1
    arm.contacts.clear()
    arm.pinch_pos = np.zeros(3)
    arm.gripper = .01
    assert scorer.update(state).progress["reach"] == 0


@pytest.mark.parametrize("won", [False, True])
def test_arena_final_state_reward(monkeypatch, won):
    from types import SimpleNamespace as NS
    from ehsbench.arena import env
    from ehsbench.scoring import EpisodeScorer, ScoreReader

    monkeypatch.setattr(env, "_np", np.asarray)
    spec, layout = TASKS["lift_tube"], sample_layout("lift_tube", 0)
    initial = _state(spec, layout)
    sim = env.EHSBenchEnv.__new__(env.EHSBenchEnv)
    sim.scorer = EpisodeScorer(spec, layout, initial)
    reader = ScoreReader(sim, initial)
    sim.t, sim.control_dt, sim.realtime = 0., .01, None
    sim.targets = np.zeros(14)
    drives = {name: NS(velocity_limit_sim=1.) for name in env.robot.ARM_JOINTS}
    sim.arms = {side: NS(cfg=NS(actuators=drives)) for side in rig.ARMS}
    manager = NS(active_terms=["success"], get_term=lambda name: won)
    sim.env = NS(unwrapped=NS(termination_manager=manager))
    sim._step_physics = lambda *a, **kw: (None, None, won, not won, None)
    height = .16 if won else .075
    sim._pre_reset_state = _state(spec, layout, np.asarray(layout.vessel_pos) + (0, 0, height))
    result = sim.step(np.zeros(14))
    assert result.score == pytest.approx(1. if won else .05)
    assert reader.read(result) == result.reward == result.score
    assert reader.score is result.scoring
