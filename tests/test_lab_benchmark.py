"""Check task-independent drive inputs without starting Kit."""

import numpy as np

from ehsbench.arena.benchmark_lab import actions


def test_lab_actions_are_repeatable_and_exercise_all_channels():
    commands = actions(180, 9)
    assert commands.shape == (180, 9) and commands.dtype == np.float32
    assert np.isfinite(commands).all() and np.abs(commands).max() <= 0.28
    assert (np.ptp(commands, axis=0) > 0.4).all()
    np.testing.assert_array_equal(commands[:120], actions(120, 9))
    np.testing.assert_array_equal(commands[:, :1], actions(180, 1))


def test_lab_reference_rejects_a_different_reset(tmp_path):
    import json
    import pytest
    from ehsbench.arena.benchmark_lab import compare_reference

    samples = {"actions": actions(3, 2)}
    config = {"task": "test", "seed": 2}
    path = tmp_path / "reference.npz"
    np.savez(path, config=json.dumps(config), **samples)
    assert compare_reference(samples, path, config) == {}
    with pytest.raises(ValueError, match="seed"):
        compare_reference(samples, path, dict(config, seed=3))
    samples["actions"][1, 0] += 1
    assert compare_reference(samples, path, config)["actions"]["first"] == 1
