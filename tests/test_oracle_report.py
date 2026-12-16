"""Offline parity checks for a pair of independently recorded Harbor runs."""

import json

import numpy as np
import pytest

from ehsbench.arena.oracle_report import compare


def episode(path, *, scale=0, score=True, changed=None, **config):
    path.mkdir()
    meta = dict(task="place", seed=1, placement_seed=0, embodiment="test", dt=1/30, control_hz=15,
                decimation=2, render_interval=2, max_position=32, max_velocity=1, partitions=8,
                steps=2, physics_steps=4, cameras={"wrist": 16}, joints={"arm": ["a"]}, objects=["box"], force_trace=True,
                setup_s=4.0, realtime_factor=0.1, result={"success": score})
    meta.update(config)
    (path / "benchmark.json").write_text(json.dumps(meta))
    np.savez(path / "timing.npz", step_s=[1/30, 1.5])
    force = np.full((4, 1, 3), -303.0, np.float32)
    force[1, 0, 0] += scale * np.spacing(force[0, 0, 0])
    motion = {f"physics.arm.{k}": np.ones((4, 1)) for k in ("joints", "speeds", "links", "velocities")}
    motion.update({f"physics.box.{k}": np.ones((4, 1)) for k in ("transform", "velocity")})
    samples = {
        "actions": np.ones((2, 1)), "outcomes": np.ones((2, 3), np.uint8),
        **motion, "physics.arm.wrenches": np.zeros((4, 6)),
        "physics.contact_sensor_box.friction": force,
    }
    np.savez(path / "settling.npz", **{key: value[:1] for key, value in motion.items()})
    samples.update(changed or {})
    np.savez(path / "trace.npz", **samples)
    return path


def test_every_sample_and_terminal_step(tmp_path):
    ref = episode(tmp_path / "ref")
    result = compare(episode(tmp_path / "test"), ref)
    assert result["exact"]
    assert result["run_time"]["step_factor_before_last"] == 2
    assert result["run_time"]["last_step_s"] == 1.5
    assert result["settling"]["physics_steps"] == 1
    assert result["rollout"]["groups"]["joint_wrenches"]["components"] == 24
    assert not compare(episode(tmp_path / "score", score=False), ref)["exact"]
    with np.load(ref / "settling.npz") as data:
        altered = dict(data)
    altered["physics.arm.joints"][:] = 0
    np.savez(ref / "settling.npz", **altered)
    assert not compare(tmp_path / "test", ref)["exact"]


def test_sensor_spacing_is_diagnostic_only(tmp_path):
    result = compare(episode(tmp_path / "test", scale=2), episode(tmp_path / "ref"))
    assert not result["exact"] and result["result_equal"]
    groups = result["rollout"]["groups"]
    assert groups["motion"]["changed"] == groups["joint_wrenches"]["changed"] == 0
    assert groups["net_forces"]["changed"] == 1
    diff = groups["net_forces"]["differences"]["physics.contact_sensor_box.friction"]
    assert diff["index"] == [1, 0, 0] and diff["first"] == 1
    assert diff["max_abs"] == 2 * diff["reference_spacing"]


def test_outcomes_do_not_wrap(tmp_path):
    actual = episode(tmp_path / "test", changed={"outcomes": np.zeros((2, 3), np.uint8)})
    result = compare(actual, episode(tmp_path / "ref"))
    assert not result["exact"]
    assert result["rollout"]["groups"]["outcomes"]["differences"]["outcomes"]["max_abs"] == 1


@pytest.mark.parametrize("changes", [
    {"placement_seed": 2}, {"max_position": 8}, {"steps": 3},
    {"changed": {"actions": np.zeros((1, 1))}},
    {"changed": {"physics.arm.joints": np.full((4, 1), np.nan)}},
    {"changed": {"physics.arm.joints": np.ones((4, 1), np.float32)}},
])
def test_incompatible_traces_are_rejected(tmp_path, changes):
    with pytest.raises(ValueError):
        compare(episode(tmp_path / "test", **changes), episode(tmp_path / "ref"))
