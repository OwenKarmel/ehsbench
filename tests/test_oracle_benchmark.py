import numpy as np
import pytest

from ehsbench.arena.benchmark_oracle import check_clock, check_trace


def test_oracle_clock():
    assert check_clock(144, 1152, 1 / 120, 8, 15) == 9.6
    with pytest.raises(RuntimeError):
        check_clock(144, 1151, 1 / 120, 8, 15)
    with pytest.raises(RuntimeError):
        check_clock(144, 1152, 1 / 240, 8, 15)
    with pytest.raises(RuntimeError):
        check_clock(0, 0, 1 / 120, 8, 15)


def test_oracle_comparison_checks_actions_outcomes_and_substeps(tmp_path):
    path = tmp_path / "data.npz"
    samples = {"actions": np.ones((2, 5)), "outcomes": np.zeros((2, 3), np.uint8),
               "physics.robot.joints": np.ones((16, 1, 13), np.float32)}
    np.savez(path, **samples)
    assert check_trace(samples, 16, path) == {}
    with pytest.raises(RuntimeError):
        check_trace({"actions": samples["actions"]}, 16, path)
    with pytest.raises(RuntimeError):
        check_trace(samples, 17, None)
    samples["actions"][0, 1] = np.nan
    with pytest.raises(RuntimeError, match="Non-finite"):
        check_trace(samples, 16, None)
    samples["actions"][0, 1] = np.nextafter(1., 2.)
    samples["outcomes"][1, 2] = 1
    samples["physics.robot.joints"][11, 0, 6] = 0.8
    result = check_trace(samples, 16, path)
    assert {k: value["first"] for k, value in result.items()} == {
        "actions": 0, "outcomes": 1, "physics.robot.joints": 11,
    }


def test_wrenches_and_contact_views_are_sampled_at_the_actual_physics_dt():
    from types import SimpleNamespace
    from ehsbench.arena.benchmark import force_trace_fields, has_forces

    view = SimpleNamespace(get_net_normal_contact_forces=lambda dt: ("normal", dt),
                           get_net_friction_contact_forces=lambda dt: ("friction", dt))
    arm = SimpleNamespace(root_view=SimpleNamespace(get_link_incoming_joint_force=lambda: 2))
    env = SimpleNamespace(arms={"robot": arm}, env=SimpleNamespace(unwrapped=SimpleNamespace(physics_dt=1/120)),
                          scene=SimpleNamespace(sensors={"camera": object(), "hand": SimpleNamespace(contact_view=view)}))
    fields = force_trace_fields(env)
    assert has_forces(fields)
    assert not has_forces(["physics.robot.links", "physics.robot.speeds"])
    assert {k: f() for k, f in fields.items()} == {
        "physics.robot.wrenches": 2,
        "physics.hand.normal": ("normal", 1/120),
        "physics.hand.friction": ("friction", 1/120),
    }
