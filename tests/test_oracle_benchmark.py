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


def test_oracle_detects_first_difference_across_unequal_runs(tmp_path):
    field = "physics.robot.joints"
    path = tmp_path / "stock.npz"
    np.savez(path, **{field: np.zeros((16, 1, 13)), "actions": np.zeros((2, 5))})
    observed = {field: np.zeros((8, 1, 13)), "actions": np.zeros((1, 5))}
    observed[field][5, 0, 0] = 0.25
    assert check_trace(observed, 8, path) == {
        field: {"expected_length": 16, "actual_length": 8, "first": 5, "max_abs": 0.25},
        "actions": {"expected_length": 2, "actual_length": 1, "first": 1},
    }
    with pytest.raises(ValueError, match="shape"):
        check_trace({**observed, field: np.zeros((8, 1, 11))}, 8, path)


def test_placement_seed_precedes_the_environment_subcommand():
    from ehsbench.arena.benchmark_oracle import _seeded_args

    argv = ["--num_envs", "1", "task", "--embodiment", "robot"]
    assert _seeded_args(argv, 123) == ["--placement_seed", "123", *argv]
    with pytest.raises(ValueError, match="already specifies"):
        _seeded_args(["--placement_seed=0", *argv], 123)


@pytest.mark.parametrize("failed", [False, True])
def test_shutdown_passes_failure_to_kit_before_it_exits(failed):
    from types import SimpleNamespace
    from ehsbench.arena.benchmark_oracle import _shutdown

    calls = []
    app = SimpleNamespace(close=lambda exit_code=0: calls.append(exit_code))
    original = app.close
    _shutdown(lambda robot: robot.close(), app, app, failed)
    assert calls == [int(failed)]
    assert app.close is original


def test_command_check_can_compare_untraced_run_with_full_trace(tmp_path):
    from ehsbench.arena.benchmark_oracle import check_commands

    stock = tmp_path / "trace.npz"
    samples = {"actions": np.ones((2, 5)), "outcomes": np.ones((2, 3), np.uint8)}
    np.savez(stock, **samples, **{"physics.robot.links": np.ones((16, 13, 7))})
    assert check_commands(samples, stock) == {}
    samples["outcomes"][0, 2] = 0
    assert check_commands(samples, stock) == {"outcomes": {"first": 0, "max_abs": 1.}}
    samples["actions"][1, 1] = np.inf
    with pytest.raises(RuntimeError, match="Non-finite"):
        check_commands(samples, stock)
