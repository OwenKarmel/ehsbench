"""CPU fixtures for cross-arm contact evidence."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ehsbench.arena.contact_audit import CROSS_LINKS, coverage, covered, relative_motion
from tools.realtime.contact_probe import finger_press, forearm_press, nested_fingers, press, rapid_fingers, turn_window


def fixture():
    n = 160
    t = np.arange(n)
    # A rotating and tilting vessel tests relative twist, including quaternion signs.
    world = Rotation.from_euler("xy", np.column_stack([t * .003, t * .01]))
    cap = world * Rotation.from_rotvec(np.column_stack([t * 0., t * 0., t * .004]))
    q = cap.as_quat()
    q[::3] *= -1
    trace = {
        "actions": np.zeros((n // 8, 14)),
        "physics.cap.transform": np.column_stack([world.apply([0., 0., .1]), q]),
        "physics.vessel.transform": np.column_stack([np.zeros((n, 3)), world.as_quat()]),
    }
    for link in CROSS_LINKS:
        trace[f"physics.cross_{link}.pair_normal"] = np.zeros((n, 1, len(CROSS_LINKS), 3))
    for side in ("left", "right"):
        for jaw in ("fixed", "moving"):
            trace[f"physics.{side}_contact_{jaw}.pair_normal"] = np.zeros((n, 1, 2, 3))
        for obj in ("vessel", "cap"):
            trace[f"{side}.{obj}.forces"] = np.zeros((n // 8 + 1, 2))
    trace["left.cap.forces"][1:, 0] = 2.
    trace["right.vessel.forces"][1:, 1] = 2.
    return trace


@pytest.mark.parametrize("holder", ["left", "right"])
def test_finger_turn_needs_four_jaw_loads_and_direct_contact_on_the_same_fetch(holder):
    trace = fixture()
    for side in ("left", "right"):
        obj = 0 if side == holder else 1
        for jaw in ("fixed", "moving"):
            trace[f"physics.{side}_contact_{jaw}.pair_normal"][10:26, 0, obj, 0] = 2.
    hits = np.zeros(160, dtype=int)
    hits[12:16] = 1
    # The palm collision alone does not meet the stricter condition.
    trace["physics.cross_gripper_end.pair_normal"][10:26, 0, -1, 0] = 1.
    fingers = trace["physics.cross_gripper_left.pair_normal"][:, 0, CROSS_LINKS.index("gripper_right"), 1]
    fingers[9:16] = .5
    fingers[26:33] = 1.
    value = coverage(trace, hits)
    assert covered(value, "turning", True) and not covered(value, "finger_turn", False)
    fingers[11:17] = 1.
    value = coverage(trace, hits)
    assert value["finger_pinch"] == value["finger_turning"] == 6
    assert value["finger_pinch_fused"] == value["finger_turning_fused"] == 4
    assert value["finger_net_rad"] == pytest.approx(.024)
    assert value["finger_fused_net_rad"] == pytest.approx(.016)
    assert covered(value, "finger_turn", False) and covered(value, "finger_turn", True)
    hits[12] = 0
    assert not covered(coverage(trace, hits), "finger_turn", True)
    trace["physics.left_contact_moving.pair_normal"].fill(0)
    assert not covered(coverage(trace, hits), "finger_turn", False)


def test_finger_turn_does_not_drop_unaccelerated_slip_or_turns_after_release():
    trace = fixture()
    for side, obj in (("left", 0), ("right", 1)):
        for jaw in ("fixed", "moving"):
            trace[f"physics.{side}_contact_{jaw}.pair_normal"][3:70, 0, obj, 1] = 2.
    trace["physics.cross_gripper_end.pair_normal"][3:70, 0, -2, 1] = 1.
    trace["physics.cross_gripper_right.pair_normal"][12:17, 0, -1, 2] = 2.
    hits = np.ones(160, dtype=int)
    hits[16] = 0
    cap = trace["physics.cap.transform"]
    world = Rotation.from_quat(trace["physics.vessel.transform"][16, 3:])
    cap[16, 3:] = (world * Rotation.from_rotvec([0., 0., .04])).as_quat()
    stats = coverage(trace, hits)
    assert stats["finger_fused_net_rad"] > .01 and stats["finger_net_rad"] < .01
    assert covered(stats, "turning", True) and not covered(stats, "finger_turn", True)
    cap[12:17, 2] += .009
    assert coverage(trace, hits)["finger_pinch"] == 0


@pytest.mark.parametrize("side,jaw", [("left", "fixed"), ("left", "moving"),
                                      ("right", "fixed"), ("right", "moving")])
def test_three_way_requires_the_colliding_jaw_to_load_both_objects(side, jaw):
    trace = fixture()
    for hand, obj in (("left", 0), ("right", 1)):
        for pad in ("fixed", "moving"):
            trace[f"physics.{hand}_contact_{pad}.pair_normal"][10:20, 0, obj, 0] = 3.
    other = 1 if side == "left" else 0
    trace[f"physics.{side}_contact_{jaw}.pair_normal"][12:18, 0, other, 1] = 4.

    def connect(physical, force):
        a, b = ("left", "right") if physical == "fixed" else ("right", "left")
        if side == "right":
            a, b = b, a
        trace[f"physics.cross_gripper_{a}.pair_normal"][10:20, 0, CROSS_LINKS.index(f"gripper_{b}"), 2] = force

    connect("moving" if jaw == "fixed" else "fixed", 2.)
    connect(jaw, .5)
    val = coverage(trace)
    assert covered(val, "finger_turn", False) and not covered(val, "three_way", False)
    connect(jaw, 5.)
    fused = np.zeros(160, dtype=int)
    fused[11:16] = 1
    val = coverage(trace, fused)
    assert val["three_way_steps"] == val["three_way_turning"] == 6
    assert val["three_way_steps_fused"] == val["three_way_turning_fused"] == 4
    assert val["three_way_net_rad"] == pytest.approx(.024)
    assert val["three_way_fused_net_rad"] == pytest.approx(.016)
    assert val["three_way_jaws"] == [dict(side=side, jaw=jaw, steps=6, first=12, last=17,
                                         peak_vessel_N=4. if other == 0 else 3.,
                                         peak_cap_N=4. if other == 1 else 3., peak_opposing_jaw_N=5.)]
    assert covered(val, "three_way", False) and covered(val, "three_way", True)
    fused[12] = 0
    assert not covered(coverage(trace, fused), "three_way", True)


def test_three_way_seal_requires_the_same_steps_and_both_solver_paths():
    trace = fixture()
    for side, obj in (("left", 0), ("right", 1)):
        for jaw in ("fixed", "moving"):
            trace[f"physics.{side}_contact_{jaw}.pair_normal"][5:21, 0, obj, 0] = 3.
    trace["physics.left_contact_fixed.pair_normal"][5:21, 0, 1, 0] = 2.
    trace["physics.cross_gripper_right.pair_normal"][5:21, 0, -2, 0] = 3.
    direct = trace["physics.cross_gripper_left.pair_normal"][:, 0, -1, 2]
    direct[13:21] = 5.
    assert not covered(coverage(trace), "braked_three_way", False)
    limit = trace["physics.seal.limit_Nm"] = np.where(np.arange(160) < 13, .35, 0.)
    # The seal and the three loads occur on disjoint sets of steps.
    stats = coverage(trace)
    assert covered(stats, "jam", False) and covered(stats, "three_way", False)
    assert not covered(stats, "braked_three_way", False)
    limit[13:19] = .35
    cross = np.zeros(160, dtype=bool)
    drive = cross.copy()
    cross[13:18] = True
    drive[15:21] = True
    stats = coverage(trace, cross, drive)
    assert covered(stats, "braked_three_way", False) and not covered(stats, "braked_three_way", True)
    assert stats["braked_three_way_steps"] == stats["braked_three_way_turning"] == 6
    assert stats["braked_three_way_steps_fused"] == stats["braked_three_way_turning_fused"] == 3
    assert stats["braked_three_way_net_rad"] == pytest.approx(.024)
    assert stats["braked_three_way_fused_net_rad"] == pytest.approx(.012)
    drive[14] = True
    stats = coverage(trace, cross, drive)
    assert covered(stats, "braked_three_way", True)
    assert stats["braked_three_way_fused_net_rad"] == pytest.approx(.016)
    # Neither flag alone proves accelerated coverage.
    assert not covered(coverage(trace, cross), "braked_three_way", True)
    assert not covered(coverage(trace, ~cross, drive), "braked_three_way", True)


def test_two_three_way_contacts_count_one_step_and_a_free_cap_does_not_count():
    trace = fixture()
    for side in ("left", "right"):
        for jaw in ("fixed", "moving"):
            trace[f"physics.{side}_contact_{jaw}.pair_normal"][5:9, 0, :, 1] = 3.
    trace["physics.cross_gripper_left.pair_normal"][5:9, 0, -1, 2] = 2.
    trace["physics.cross_gripper_right.pair_normal"][10:15, 0, -2, 2] = 2.
    val = coverage(trace)
    assert len(val["three_way_jaws"]) == 2 and val["three_way_steps"] == 4
    assert val["three_way_net_rad"] == pytest.approx(.016)
    assert covered(val, "three_way", False)
    trace["physics.cap.transform"][5:9, :3] += [0., 0., .03]
    assert not coverage(trace)["three_way_steps"]


def test_simultaneous_contacts_and_fused_coverage():
    s = fixture()
    yaw, height = relative_motion(s["physics.vessel.transform"], s["physics.cap.transform"])
    np.testing.assert_allclose(yaw - yaw[0], np.arange(160) * .004, atol=1e-12)
    np.testing.assert_allclose(height, .1)
    assert turn_window(s) == (0, 19)
    s["physics.cross_gripper_end.pair_normal"][11:16, 0, CROSS_LINKS.index("gripper_end"), 2] = 1.
    s["physics.left_contact_fixed.pair_normal"][12:17, 0, 1, 0] = 2.
    s["physics.right_contact_moving.pair_normal"][16:, 0, 0, 1] = 2.
    assert coverage(s)["mixed"] == 0
    s["physics.right_contact_moving.pair_normal"][14:, 0, 0, 1] = 2.
    result = coverage(s, np.arange(160) == 15)
    assert result["cross"] == 5 and result["mixed"] == 2
    assert result["pairs"] == [dict(left="gripper_end", right="gripper_end",
                                    steps=5, first=11, last=15, peak_step=11, peak_N=1.)]
    assert result["loaded_fused"] == 1 and result["pinch_fused"] == 0
    assert result["mixed_fused"] == 1
    assert result["mixed_fused_rad"] == pytest.approx(.004)
    assert coverage(s, np.zeros(160))["mixed_fused"] == 0
    with pytest.raises(ValueError):
        coverage(s, np.zeros(20))
    s["physics.cap.transform"][:, 3:] = s["physics.vessel.transform"][:, 3:]
    assert coverage(s)["mixed"] == 0


def test_contact_reports_keep_filter_order_and_reject_multiple_scenes():
    samples = fixture()
    key = "physics.cross_link3.pair_normal"
    samples[key][4:9, 0, 1, 1] = 1.
    samples[key][21, 0, 1, 2] = 2.
    samples[key][20, 0, 2, 0] = .5
    result = coverage(samples)
    assert result["pairs"] == [dict(left="link3", right="link2", steps=6,
                                    first=4, last=21, peak_step=21, peak_N=2.)]
    samples[key] = np.repeat(samples[key], 2, axis=1)
    with pytest.raises(ValueError, match="Incomplete cross_link3"):
        coverage(samples)


def test_release_and_missing_force_cannot_pass():
    s = fixture()
    s["physics.cross_link5.pair_normal"][20:40, 0, 0, 0] = 2.
    s["physics.left_contact_fixed.pair_normal"][:, 0, 0, 0] = 2.
    s["physics.right_contact_fixed.pair_normal"][:, 0, 1, 0] = 2.
    s["physics.cap.transform"][20:40, 2] += .02
    assert coverage(s)["mixed"] == 0
    s["physics.cross_link5.pair_normal"][0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        coverage(s)


def test_forearm_probe_separates_the_arms_between_impacts():
    q = forearm_press()
    np.testing.assert_array_equal(q[[0, -1]], 0.)
    np.testing.assert_array_equal(q[:, :7] * [-1, 1, 1, 1, -1, 1, 1], q[:, 7:])
    assert np.all(q[176:246, 0] < .36)
    assert q[120, 3] < 0 < q[290, 3]
    assert np.max(np.abs(np.diff(q, axis=0))) * 30 < 1.05


def test_forearms_require_separate_link_contacts_and_accelerated_steps():
    s = fixture()
    for link, offset in (("link4", 1), ("link5", 90)):
        i = CROSS_LINKS.index(link)
        s[f"physics.cross_{link}.pair_normal"][offset:offset+8, 0, i, 0] = 1.
    hit = np.ones(160)
    assert covered(coverage(s, hit), "forearms", True)
    hit[92] = 0
    assert not covered(coverage(s, hit), "forearms", True)
    assert covered(coverage(s, hit), "forearms", False)
    s["physics.cross_gripper_end.pair_normal"][1, 0, -1, 1] = 1.
    assert not covered(coverage(s), "forearms", False)


def test_nested_and_saturating_finger_passes():
    q = nested_fingers()
    np.testing.assert_array_equal(q[[0, -1]], 0.)
    np.testing.assert_allclose(q[178:323, [6, 13]], q[482:627, [13, 6]])
    assert 30 * np.abs(np.diff(q[:, [6, 13]], axis=0)).max() <= .008349
    fast = rapid_fingers()
    assert 30 * np.abs(np.diff(fast[:, [6, 13]], axis=0)).max() > .008349
    np.testing.assert_array_equal(fast[[0, -1]], 0.)


def test_nested_requires_measured_jaw_separation_and_load_in_both_directions():
    s = fixture()
    for a, b in (("left", "right"), ("right", "left")):
        x = s[f"physics.cross_gripper_{a}.pair_normal"]
        x[:, 0, CROSS_LINKS.index("gripper_" + b), 2] = 2.
    assert not covered(coverage(s), "nested", False)
    left = s["physics.left.joints"] = np.zeros((160, 1, 9))
    right = s["physics.right.joints"] = left.copy()
    left[:8, :, 7:] = .02
    right[60:68, :, 7] = .02
    assert not covered(coverage(s), "nested", False)
    right[60:68, :, 8] = .02
    result = coverage(s, np.arange(160) != 60)
    assert result["left_outside"] == result["right_outside"] == 8
    assert covered(result, "nested", False) and not covered(result, "nested", True)
    assert covered(coverage(s, np.ones(160)), "nested", True)
    x[60] = 0.
    assert not covered(coverage(s), "nested", False)
    s["physics.right.joints"] = right[:, :, :8]
    with pytest.raises(ValueError, match="Incomplete right"):
        coverage(s)


def test_finger_press_is_mirrored_and_respects_gripper_slew():
    q = finger_press()
    np.testing.assert_array_equal(q[[0, -1]], 0.)
    np.testing.assert_array_equal(q[:, :7] * [-1, 1, 1, 1, -1, 1, 1], q[:, 7:])
    assert 30 * np.abs(np.diff(q[:, 6])).max() <= .008349
    np.testing.assert_allclose(np.minimum(q[79:197, 0], .283) - q[79:197, 4], np.pi / 2)
    assert np.ptp(q[120:153, 4]) == 0


def test_two_finger_pairs_need_four_distinct_jaws_at_the_same_fetch():
    s = fixture()
    a, b = (CROSS_LINKS.index("gripper_" + side) for side in ("left", "right"))
    x = s["physics.cross_gripper_left.pair_normal"]
    y = s["physics.cross_gripper_right.pair_normal"]
    x[:24, 0, [a, b], 2] = 2.
    y[24:48, 0, a, 2] = 2.
    assert covered(coverage(s), "cross", False)
    assert not covered(coverage(s), "fingers", False)
    y[16:24, 0, a, 2] = 1.
    hits = np.arange(160) >= 17
    result = coverage(s, hits)
    assert result["finger_pairs"] == 8 and result["finger_pairs_fused"] == 7
    assert covered(result, "fingers", False) and not covered(result, "fingers", True)
    y[15, 0, b, 2] = 1.
    assert covered(coverage(s, np.ones(160)), "fingers", True)


def test_press_is_symmetric_with_a_second_offset_pass():
    q = press()
    assert q.shape == (361, 14)
    np.testing.assert_array_equal(q[[0, -1]], 0.)
    np.testing.assert_array_equal(q[:, 0], -q[:, 7])
    assert q[130, 0] > .6 and q[230, 12] > .4
    assert 30 * np.abs(np.diff(q[:, 6])).max() <= .008349


def test_press_seed_changes_only_the_reset_and_cannot_overwrite(tmp_path, monkeypatch):
    from tools.realtime.contact_probe import main

    output = tmp_path / "probe.npz"
    monkeypatch.setattr("sys.argv", ["contact_probe", str(output), "--seed", "2"])
    main()
    with np.load(output, allow_pickle=False) as probe:
        assert probe["task"].item() == "lift_tube" and probe["seed"].item() == 2
        np.testing.assert_array_equal(probe["actions"], press())
    with pytest.raises(FileExistsError):
        main()


@pytest.mark.parametrize("task,rim", [
    ("open_tube", False), ("open_tube_tight", False), ("open_tube_tight", True),
    ("open_bottle", False), ("open_bottle_tight", False),
])
def test_pinch_reaches_the_sampled_layout_and_lifts_on_the_same_ik_branch(task, rim):
    from ehsbench.rig import arm_ik
    from ehsbench.tasks import sample_layout
    from tools.realtime.contact_probe import _PINCHES, _TUBE_RIM_GRIP, pinch_opening

    grip, repeat = _TUBE_RIM_GRIP if rim else _PINCHES[task]
    actions, seed = pinch_opening(task, regrip=True, rim_grip=rim)
    assert seed == grip.seed
    prefix = 640 if grip.raised else 580
    assert actions.shape == (prefix + 270 * repeat.count + 100, 14)
    assert np.isfinite(actions).all()
    assert np.abs(np.diff(actions, axis=0)).max() < .1
    openings = actions[:, [6, 13]]
    assert np.min(openings) >= 0 and np.max(openings) <= .026
    assert np.abs(np.diff(openings, axis=0)).max() < .002
    np.testing.assert_array_equal(openings[[0, -1]], 0.)

    left, right = arm_ik("left"), arm_ik("right")
    layout = sample_layout(task.removesuffix("_tight"), seed)
    center = np.array([*layout.vessel_pos[:2], 0.])
    direction = Rotation.from_euler("ZY", [-92., grip.roll], degrees=True).as_matrix()[:, 0]
    neck = center + grip.offset * direction + [0., 0., grip.height]
    cap = center + [0., 0., grip.cap]
    np.testing.assert_allclose(left.fk(actions[330, :6])[0], neck, atol=.0005)
    np.testing.assert_allclose(right.fk(actions[462, 7:13])[0], cap, atol=.0005)
    np.testing.assert_allclose(left.fk(actions[-1, :6])[0], neck - [0., 0., repeat.drop], atol=.0005)
    lift = right.fk(actions[-1, 7:13])[0] - right.fk(actions[-100, 7:13])[0]
    np.testing.assert_allclose(lift, [0., 0., .045], atol=.0005)


def test_higher_tube_grip_changes_first_height_and_returns_to_the_same_hold(tmp_path, monkeypatch):
    from ehsbench.rig import arm_ik
    from tools.realtime.contact_probe import main, pinch_opening

    standard, seed = pinch_opening("open_tube_tight", regrip=True)
    output = tmp_path / "higher.npz"
    monkeypatch.setattr("sys.argv", ["contact_probe", str(output), "--tube-pinch", "--tight",
                                      "--higher-grip", "--regrip", "--limit", "790"])
    main()
    with np.load(output, allow_pickle=False) as d:
        assert d["task"].item() == "open_tube_tight" and d["seed"].item() == seed == 0
        higher = d["actions"]
    assert higher.shape == (790, 14)
    np.testing.assert_array_equal(higher[:, 6:], standard[:790, 6:])
    hand = arm_ik("left")
    for t, difference in [(330, .001), (789, 0.)]:
        shift = hand.fk(higher[t, :6])[0] - hand.fk(standard[t, :6])[0]
        np.testing.assert_allclose(shift, [0., 0., difference], atol=1e-5)


def test_tube_rim_regrip_preserves_first_stroke_and_exact_stop(tmp_path, monkeypatch):
    from tools.realtime.contact_probe import main, pinch_opening

    target = tmp_path / "rim.npz"
    monkeypatch.setattr("sys.argv", ["contact_probe", str(target), "--tube-pinch", "--tight",
                                     "--rim-grip", "--regrip", "--limit", "2234"])
    main()
    initial, seed = pinch_opening("open_tube_tight", rim_grip=True)
    with np.load(target, allow_pickle=False) as d:
        assert d["task"].item() == "open_tube_tight" and d["seed"].item() == seed == 0
        assert d["actions"].shape == (2234, 14)
        assert initial.shape == (580, 14)
        np.testing.assert_array_equal(d["actions"][:580], initial)


def test_first_stroke_matches_command_prefix(tmp_path, monkeypatch):
    from tools.realtime.contact_probe import main, pinch_opening

    output = tmp_path / "neck.npz"
    monkeypatch.setattr("sys.argv", ["contact_probe", str(output), "--neck-pinch", "--tight"])
    main()
    with np.load(output, allow_pickle=False) as d:
        assert d["task"].item() == "open_bottle_tight"
        expected, seed = pinch_opening("open_bottle_tight", regrip=True)
        assert d["seed"].item() == seed
        np.testing.assert_array_equal(d["actions"], expected[:640])


@pytest.mark.parametrize("options", [
    ["--tube-pinch", "--neck-pinch"],
    ["--neck-pinch", "--seed", "3"],
    ["--higher-grip"],
    ["--neck-pinch", "--higher-grip"],
    ["--tube-pinch", "--rim-grip"],
    ["--neck-pinch", "--tight", "--rim-grip"],
    ["--tube-pinch", "--tight", "--higher-grip", "--rim-grip"],
    ["--tube-pinch", "--tilt-at", "100"],
    ["--tube-pinch", "--tight", "--approach-yaw", "0", "--limit", "22"],
    ["--neck-pinch", "--catch-rim"],
])
def test_invalid_pinch_options_do_not_write(tmp_path, monkeypatch, options):
    from tools.realtime.contact_probe import main

    output = tmp_path / "invalid.npz"
    monkeypatch.setattr("sys.argv", ["contact_probe", str(output), *options])
    with pytest.raises(SystemExit):
        main()
    assert not output.exists()


def test_coverage_rejects_an_isolated_spike_or_fallback():
    counts = dict(cross=12, mixed=7, mixed_rad=.05, cross_fused=0, mixed_fused=0, mixed_fused_rad=0.)
    assert covered(counts, "mixed", False)
    assert not covered(counts, "cross", True)
    assert not covered(counts, "mixed", True)
    assert not covered(dict(counts, mixed=1), "mixed", False)
    assert not covered(dict(counts, mixed_rad=.0001), "mixed", False)


def test_tight_replay_keeps_the_same_targets_and_seed_before_truncation(tmp_path, monkeypatch):
    from tools.realtime.contact_probe import main

    commands = np.zeros((21, 14))
    commands[:, 7:13] = [-1.030746, 2.147359, .414566, 1.470989, .002792, .000745]
    source = tmp_path / "open.npz"
    np.savez(source, actions=commands, task="open_bottle", seed=2)
    regular, tight = tmp_path / "regular.npz", tmp_path / "tight.npz"
    tilt = ["--opening", str(source), "--tilt-at", "10", "--radius", "8", "--degrees", "9"]
    monkeypatch.setattr("sys.argv", ["contact_probe", str(regular), *tilt])
    main()
    monkeypatch.setattr("sys.argv", ["contact_probe", str(tight), *tilt, "--tight", "--limit", "13"])
    main()
    with np.load(regular, allow_pickle=False) as a, np.load(tight, allow_pickle=False) as b:
        assert a["task"].item() == "open_bottle" and b["task"].item() == "open_bottle_tight"
        assert b["seed"].item() == a["seed"].item() == 2
        np.testing.assert_array_equal(b["actions"], a["actions"][:13])


@pytest.mark.parametrize("option", [["--holder", "left"], ["--tight"], ["--catch-rim"], ["--regrip"], ["--limit", "0"], ["--limit", "362"]])
def test_invalid_probe_options_do_not_write(tmp_path, monkeypatch, option):
    from tools.realtime.contact_probe import main

    output = tmp_path / "bad.npz"
    monkeypatch.setattr("sys.argv", ["contact_probe", str(output), *option])
    with pytest.raises(SystemExit):
        main()
    assert not output.exists()


def test_left_holder_does_not_perturb_the_turning_hand(tmp_path, monkeypatch):
    from ehsbench.rig import arm_ik
    from tools.realtime.contact_probe import main

    q = np.zeros((21, 14))
    q[:, :6] = [1.131327, 2.132196, .449211, 1.373678, .554315, .166644]
    q[:, 6:] = np.arange(8) * .005
    source, target = tmp_path / "right.npz", tmp_path / "tilt.npz"
    np.savez(source, task="open_bottle", actions=q, seed=3)
    monkeypatch.setattr("sys.argv", ["contact_probe", str(target), "--opening", str(source), "--tilt-at", "10",
                                      "--radius", "8", "--degrees", "8", "--holder", "left"])
    main()
    with np.load(target, allow_pickle=False) as d:
        tilted = d["actions"]
        assert d["seed"].item() == 3
    np.testing.assert_array_equal(tilted[:, 6:], q[:, 6:])
    np.testing.assert_array_equal(tilted[[0, 2, 18, 20]], q[[0, 2, 18, 20]])
    arm = arm_ik("left")
    pos, rot = arm.fk(q[10, :6])
    p, r = arm.fk(tilted[10, :6])
    np.testing.assert_allclose(p, pos, atol=1e-5)
    np.testing.assert_allclose(rot.T @ r, Rotation.from_euler("y", 8, degrees=True).as_matrix(), atol=1e-4)


def test_tilt_preserves_pinch_center_and_gripper_targets():
    from ehsbench.rig import arm_ik
    from tools.realtime.contact_probe import tilt_vessel_hand

    commands = np.zeros((21, 14))
    commands[:, 7:13] = [-1.030746, 2.147359, .414566, 1.470989, .002792, .000745]
    original = commands.copy()
    tilted = tilt_vessel_hand(commands, 10, 8, np.deg2rad(9))
    np.testing.assert_array_equal(commands, original)
    np.testing.assert_array_equal(tilted[:, :7], commands[:, :7])
    np.testing.assert_array_equal(tilted[:, 13], commands[:, 13])
    np.testing.assert_array_equal(tilted[[0, 2, 18, 20]], commands[[0, 2, 18, 20]])
    arm = arm_ik("right")
    pos, rot = arm.fk(commands[10, 7:13])
    p, r = arm.fk(tilted[10, 7:13])
    np.testing.assert_allclose(p, pos, atol=1e-5)
    np.testing.assert_allclose(rot.T @ r, Rotation.from_euler("y", 9, degrees=True).as_matrix(), atol=1e-4)
    with pytest.raises(ValueError):
        tilt_vessel_hand(commands, 5, 10, .1)


def test_archived_parity_checks_storage_and_signed_zero():
    from ehsbench.arena.contact_audit import compare_archives

    stock = dict(task=np.array("open_bottle"), motion=np.zeros((3, 2), dtype=np.float32))
    replay = {k: v.copy() for k, v in reversed(list(stock.items()))}
    assert compare_archives(stock, replay) == {}
    replay["motion"][1, 1] = -0.
    assert compare_archives(stock, replay) == {"motion": "first difference at sample 1"}
    replay["motion"] = stock["motion"].astype(np.float64)
    assert "motion" in compare_archives(stock, replay)
    with pytest.raises(ValueError):
        compare_archives(stock, {})


def test_positive_motion_is_separate_from_signed_loaded_rotation():
    s = fixture()
    s["physics.cross_gripper_end.pair_normal"][20:40, 0, 3, 0] = 2.
    s["physics.left_contact_fixed.pair_normal"][:, 0, 0, 0] = 2.
    s["physics.right_contact_fixed.pair_normal"][:, 0, 1, 0] = 2.
    cap = s["physics.cap.transform"]
    cap[30:, 3:] = (Rotation.from_quat(cap[30:, 3:]) * Rotation.from_euler("z", -.1)).as_quat()
    report = coverage(s, np.ones(160))
    assert report["mixed"] == 19 and report["loaded_steps"] == 20
    assert report["mixed_rad"] == pytest.approx(.076)
    assert report["loaded_net_rad"] == pytest.approx(-.02)
    assert report["loaded_fused_net_rad"] == report["loaded_net_rad"]


def test_turning_requires_four_loaded_jaws_and_signed_progress():
    s = fixture()
    s["physics.cross_gripper_end.pair_normal"][20:40, 0, 3, 0] = 2.
    s["physics.left_contact_fixed.pair_normal"][:, 0, 0, 0] = 2.
    s["physics.right_contact_fixed.pair_normal"][:, 0, 1, 0] = 2.
    one_jaw = coverage(s)
    assert covered(one_jaw, "mixed", False)
    assert not covered(one_jaw, "turning", False)
    for side in ("left", "right"):
        s[f"physics.{side}_contact_moving.pair_normal"][:] = s[f"physics.{side}_contact_fixed.pair_normal"]
    result = coverage(s, np.ones(160))
    assert result["pinch_steps"] == result["pinch_turning_fused"] == 20
    assert result["pinch_net_rad"] == pytest.approx(.08)
    assert covered(result, "turning", True) and covered(result, "turning", False)
    assert not covered(coverage(s, np.arange(160) < 23), "turning", True)
    # A backward jump during a fallback with a loose jaw must still count.
    s["physics.left_contact_moving.pair_normal"][30, ...] = 0.
    cap = s["physics.cap.transform"]
    cap[30:, 3:] = (Rotation.from_quat(cap[30:, 3:]) * Rotation.from_euler("z", -.1)).as_quat()
    slip = coverage(s, np.arange(160) != 30)
    assert slip["pinch_net_rad"] > .01 and slip["loaded_fused_net_rad"] > .01
    assert not covered(slip, "turning", True) and not covered(slip, "turning", False)


def test_two_times_gate_rejects_missing_commands_stalls_and_slow_tails():
    from ehsbench.arena.benchmark import rate_check

    def check(costs, wall=None):
        return rate_check(costs, 100, 1 / 30, sum(costs) if wall is None else wall, 2)

    metrics, passed = check([.015] * 100)
    assert passed and metrics["budget_ms"] == pytest.approx(1000 / 60)
    assert not check([.015] * 99)[1]
    assert not check([.015] * 100, wall=1.7)[1]
    metrics, passed = check([.010] * 98 + [.026] * 2)
    assert metrics["p95_ms"] < 16 and metrics["max_backlog_ms"] > 17 and not passed
    metrics, passed = check([.010, .018] * 50)
    assert metrics["max_backlog_ms"] < 2 and metrics["p95_ms"] > 17 and not passed


@pytest.mark.parametrize("dtype", ["<f4", ">f4", "<f8", ">f8"])
def test_scalar_channel_reports_sample_index_for_signed_zero(dtype):
    from ehsbench.arena.contact_audit import compare_archives

    values = np.zeros(12, dtype=dtype)
    replay = values.copy()
    replay[9] = -0.
    assert compare_archives({"seal": values}, {"seal": replay}) == {"seal": "first difference at sample 9"}


def test_live_comparison_uses_the_same_exact_payload_rule_as_saved_archives():
    from ehsbench.arena.benchmark import compare
    from ehsbench.arena.contact_audit import first_payload_difference

    stock = np.zeros((8, 3), dtype=np.float32)
    replay = np.zeros((3, 8), dtype=stock.dtype).T
    assert compare({"motion": replay}, {"motion": stock}) == {}
    replay[4, 1] = -0.
    assert compare({"motion": replay}, {"motion": stock}) == {"motion": {"first": 4, "max_abs": 0.}}
    changed = stock.astype(np.float64)
    assert compare({"motion": changed}, {"motion": stock})["motion"]["actual_dtype"] == changed.dtype.str
    assert first_payload_difference(np.array(-0.), np.array(0.)) == 0
    assert first_payload_difference(stock[:0], replay[:0]) is None


def test_breakaway_requires_simultaneous_torque_limit_four_jaws_and_both_solver_paths():
    s = fixture()
    s["physics.cross_gripper_end.pair_normal"][10:40, 0, 3, 0] = 2.
    for index, side in enumerate(("left", "right")):
        for jaw in ("fixed", "moving"):
            s[f"physics.{side}_contact_{jaw}.pair_normal"][:, 0, index, 0] = 2.
    cross = np.arange(160) < 30
    drive = np.arange(160) >= 20
    assert not covered(coverage(s), "breakaway", False)
    s["physics.seal.limit_Nm"] = np.where(np.arange(160) < 28, .35, 0.)
    result = coverage(s, cross, drive)
    assert result["braked_pinch"] == 18 and result["braked_turning_fused"] == 8
    assert result["braked_fused_net_rad"] == pytest.approx(.032)
    assert result["braked_peak_limit_Nm"] == .35
    assert covered(result, "breakaway", True) and covered(result, "breakaway", False)
    assert not covered(result, "jam", True) and not covered(result, "jam", False)
    # The same jaw must also press on the other object during the loaded
    # turn. A force before either solver path engages does not qualify.
    other = s["physics.left_contact_fixed.pair_normal"][:, 0, 1, 0]
    other[:19] = 3.
    caught = coverage(s, cross, drive)
    assert covered(caught, "jam", False) and not covered(caught, "jam", True)
    other[19:28] = 4.
    caught = coverage(s, cross, drive)
    assert covered(caught, "jam", True)
    assert caught["jam_steps"] == 18 and caught["jam_steps_fused"] == 8
    assert caught["jam_peak_vessel_N"] == 2. and caught["jam_peak_cap_N"] == 4.
    assert caught["jam_jaws"] == [dict(side="left", jaw="fixed", steps=18, first=10, last=27,
                                      peak_vessel_N=2., peak_cap_N=4.)]
    assert caught["jam_fused_net_rad"] == pytest.approx(.032)
    other[:] = 0.
    assert not covered(coverage(s, cross, ~cross), "breakaway", True)
    s["physics.left_contact_moving.pair_normal"][:28] = 0.
    assert not covered(coverage(s), "breakaway", False)
    s["physics.seal.limit_Nm"][0] = -1.
    with pytest.raises(ValueError, match="seal torque"):
        coverage(s, cross, drive)


def test_breakaway_approach_changes_azimuth_without_moving_the_seated_pinch():
    from ehsbench.rig import arm_ik
    from tools.realtime.contact_probe import approach_cap

    targets = np.zeros((690, 14))
    targets[:, :6] = [.455, 1.629, 1.242, -1.073, -.513, -1.349]
    reached = approach_cap(targets, 8.)
    np.testing.assert_array_equal(reached[:, 6:], targets[:, 6:])
    np.testing.assert_array_equal(reached[:490], targets[:490])
    arm = arm_ik("left")
    p0, r0 = arm.fk(targets[680, :6])
    p1, r1 = arm.fk(reached[680, :6])
    np.testing.assert_allclose(p1, p0, atol=1.e-5)
    np.testing.assert_allclose(r1 @ r0.T, Rotation.from_euler("z", 8, degrees=True).as_matrix(), atol=1.e-4)
    with pytest.raises(ValueError):
        approach_cap(targets[:670], 8.)


def test_regrip_releases_before_return_and_rejoins_unchanged_opening():
    from tools.realtime.contact_probe import approach_cap, regrip_cap

    opening = np.zeros((850, 14))
    opening[:, :6] = [.455, 1.629, 1.242, -1.073, -.513, -1.349]
    opening[:680, 6] = .0198
    opening[:, 7] = -1.03
    prefix = approach_cap(opening[:800], 8.)
    before = prefix.copy()
    result = regrip_cap(prefix, opening)
    np.testing.assert_array_equal(prefix, before)
    np.testing.assert_array_equal(result[:800], prefix)
    np.testing.assert_array_equal(result[948:], opening[665:])
    np.testing.assert_array_equal(result[800:812, 6], 0.)
    np.testing.assert_array_equal(result[812:948, 6], .0198)
    np.testing.assert_array_equal(result[800:948, 7:], np.tile(opening[665, 7:], (148, 1)))
    assert np.max(np.abs(np.diff(result[799:949, :6], axis=0))) < .1
    with pytest.raises(ValueError):
        regrip_cap(prefix[:665], opening)
    prefix[-1, 7] += .1
    with pytest.raises(ValueError):
        regrip_cap(prefix, opening)


@pytest.mark.parametrize("version,width", [(2, 6), (3, 8), (4, 10)])
def test_contact_counts_use_the_matching_native_abi(monkeypatch, version, width):
    import ctypes
    from types import SimpleNamespace
    from ehsbench.arena.benchmark import cross_reader

    def report(data):
        assert len(data) == width
        for i in range(width):
            data[i] = 42 + i

    symbols = SimpleNamespace(**{f"ehsContactStatsV{version}": report})
    monkeypatch.setattr(ctypes, "CDLL", lambda _: symbols)
    assert cross_reader()() == tuple(range(42, 42 + width))


def test_raw_intervals_reproduce_the_rate_check(monkeypatch):
    import sys
    from types import SimpleNamespace

    from ehsbench.arena import benchmark

    ticks = iter((0, 16))
    sim = SimpleNamespace(get_physics_step_count=lambda: next(ticks), get_physics_dt=lambda: 1 / 240)
    env = SimpleNamespace(env=SimpleNamespace(unwrapped=SimpleNamespace(sim=sim)), reset=lambda _: None,
                          realtime=None, control_dt=1 / 30,
                          step=lambda x: SimpleNamespace(state=None, success=False, done=False))
    args = SimpleNamespace(task="lift_tube", seed=0, scripted=False, commands=np.zeros((2, 14)),
                           save=None, physics_trace=False, trace_forces=False, pace=False, report_ticks=True,
                           target_rate=2)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda: None)))
    clock = iter([0., .001, .01, .011, .021, .022])
    monkeypatch.setattr(benchmark, "time", SimpleNamespace(perf_counter=lambda: next(clock)))
    report = benchmark.run(env, args)
    assert report["tick_s"] == pytest.approx([.009, .010])
    assert report["target_pass"]
    assert benchmark.rate_check(report["tick_s"], 2, 1 / 30, report["wall_s"], 2) == (report["target"], True)


def test_offline_contact_audit_counts_only_observed_steps(tmp_path, monkeypatch, capsys):
    import json
    import sys
    from ehsbench.arena.contact_audit import main, save_inspections

    s = fixture()
    s["physics.cross_gripper_end.pair_normal"][40:48, 0, 3, 0] = 1.
    output = tmp_path / "motion.npz"
    stats = tmp_path / "counters.npz"
    np.savez(output, **s)
    monkeypatch.setattr(sys, "argv", ["audit", str(output), str(output), "--require-contact", "cross",
                                      "--solver-stats", str(stats)])
    flags = np.zeros((160, 10), dtype=int)
    flags[:, 0] = 1
    flags[41:49, 1] = 1
    save_inspections(stats, flags, s)
    assert main() == 1
    result = json.loads(capsys.readouterr().out)
    assert result["solver"]["cross_fused"] == 8 and result["contacts"]["cross_fused"] == 7
    flags[40, 1], flags[48, 1] = 1, 0
    save_inspections(stats, flags, s)
    assert main() == 0
    assert json.loads(capsys.readouterr().out)["contacts"]["cross_fused"] == 8


def continuous_fixture():
    trace = fixture()
    for side, obj in (("left", 1), ("right", 0)):
        for jaw in ("fixed", "moving"):
            trace[f"physics.{side}_contact_{jaw}.pair_normal"][10:26, 0, obj, 0] = 2.
    trace["physics.cross_gripper_left.pair_normal"][10:26, 0, -1, 1] = 1.2
    return trace


def test_continuous_turns_require_constant_pair_and_cap_holder():
    trace = continuous_fixture()
    trace["physics.cross_gripper_left.pair_normal"][18:26, 0, -1, 1] = 0.
    trace["physics.cross_gripper_right.pair_normal"][18:26, 0, -2, 1] = 1.2
    result = coverage(trace)
    assert result["finger_turning"] == 16
    runs = result["continuous_turns"]
    assert runs["three_way"] is None and "braked_three_way" not in runs
    # Equal lengths on two pairs select the earlier interval.
    assert runs["finger"] == dict(first=10, last=17, steps=8, left="fixed", right="moving",
                                  cap_hand="left", net_rad=pytest.approx(.032), min_force_N=1.2)
    for side, obj in (("left", 1), ("right", 0)):
        for jaw in ("fixed", "moving"):
            forces = trace[f"physics.{side}_contact_{jaw}.pair_normal"]
            forces[14:21, 0, obj, 0] = 0.
            forces[14:21, 0, 1 - obj, 0] = 2.
    result = coverage(trace)
    assert result["finger_turning"] == 16
    assert result["continuous_turns"]["finger"] == dict(first=21, last=25, steps=5, left="moving", right="fixed",
                                                       cap_hand="left", net_rad=pytest.approx(.020), min_force_N=1.2)


def test_continuous_turns_require_same_shared_jaw_and_uninterrupted_positive_limit():
    trace = continuous_fixture()
    trace["physics.left_contact_fixed.pair_normal"][10:16, 0, 0, 0] = .8
    trace["physics.right_contact_moving.pair_normal"][16:26, 0, 1, 0] = .7
    trace["physics.seal.limit_Nm"] = np.full(160, .18)
    trace["physics.seal.limit_Nm"][10:17] = 0.
    trace["physics.seal.limit_Nm"][21] = 0.
    trace["physics.seal.limit_Nm"][18] = .13
    runs = coverage(trace)["continuous_turns"]
    assert runs["finger"]["steps"] == 16
    assert runs["three_way"]["steps"] == 10
    assert runs["braked_three_way"] == dict(first=17, last=20, steps=4, left="fixed", right="moving",
                                            cap_hand="left", shared_hand="right", min_force_N=.7,
                                            net_rad=pytest.approx(.016), min_limit_Nm=.13)


@pytest.mark.parametrize("gap", ["grip", "collision", "axial", "radial", "reverse"])
def test_continuous_turns_end_on_each_kind_of_interruption(gap):
    trace = continuous_fixture()
    cap = trace["physics.cap.transform"]
    world = Rotation.from_quat(trace["physics.vessel.transform"][17, 3:])
    if gap == "grip":
        trace["physics.right_contact_fixed.pair_normal"][17, 0, 0, 0] = .5
    if gap == "collision":
        trace["physics.cross_gripper_left.pair_normal"][17, 0, -1, 1] = .5
    if gap == "axial":
        cap[17, :3] += world.apply([0., 0., .006])
    if gap == "radial":
        cap[17, :3] += world.apply([.0031, 0., 0.])
    if gap == "reverse":
        cap[17, 3:] = (world * Rotation.from_rotvec([0., 0., .060])).as_quat()
    run = coverage(trace)["continuous_turns"]["finger"]
    assert (run["first"], run["last"], run["steps"]) == (18, 25, 8)
    assert run["net_rad"] == pytest.approx(.040 if gap == "reverse" else .032)
