"""Exercise ordered reset comparisons without starting Isaac Sim."""

from contextlib import contextmanager
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from ehsbench.arena import reset_series as series
from ehsbench.arena.contact_audit import payload_hash


def record(path, seed=0, task="lift_tube", actions=None):
    if actions is None:
        actions = np.full((3, 14), float(seed), dtype=np.float32)
    np.savez(path, task=task, seed=seed, actions=actions)
    return path


def test_same_scene_same_order_with_repeated_seeds(tmp_path, monkeypatch):
    first = record(tmp_path / "first.npz")
    other = record(tmp_path / "other.npz", 21)
    task, episodes = series.commands([first, other, first])
    assert task == "lift_tube"
    env = SimpleNamespace(realtime=SimpleNamespace(backend="accelerated"))
    output = tmp_path / "out"
    output.mkdir()
    calls = []

    def run(scene, options, reference):
        assert scene is env and reference is None
        assert options.trace_forces and options.physics_trace and not options.pace
        assert options.save_contact_stats == output / f"episode-{len(calls) + 1:02d}-stats.npz"
        calls.append(options.seed)
        return {"ticks": len(options.commands)}

    monkeypatch.setattr(series, "run", run)
    assert series.replay(env, task, episodes, output) == 0
    assert calls == [0, 21, 0]
    saved = [json.loads(p.read_text()) for p in sorted(output.glob("*.json"))]
    assert [r["episode"] for r in saved] == [1, 2, 3]
    assert saved[0]["command_sha256"] == saved[2]["command_sha256"] != saved[1]["command_sha256"]


@pytest.mark.parametrize("actions", [np.full((1, 14), np.nan), np.zeros((0, 14)), np.zeros((2, 13))])
def test_validate_entire_series(tmp_path, actions):
    a = record(tmp_path / "a.npz")
    b = record(tmp_path / "b.npz", actions=actions)
    with pytest.raises(ValueError, match="14-joint"):
        series.commands([a, b])


def test_one_task_across_resets(tmp_path):
    a, b = record(tmp_path / "a.npz"), record(tmp_path / "b.npz", task="open_bottle")
    with pytest.raises(ValueError, match="at least two"):
        series.commands([a])
    with pytest.raises(ValueError, match="task"):
        series.commands([a, b])
    np.savez(b, task="lift_tube")
    with pytest.raises(ValueError, match="Missing"):
        series.commands([a, b])


@pytest.mark.parametrize("failure", ["short", "different", "mismatch", "none"])
def test_series_checks_reference_and_executed_input(tmp_path, monkeypatch, failure):
    a = record(tmp_path / "episode-01.npz", 3)
    b = record(tmp_path / "episode-02.npz", 4)
    task, episodes = series.commands([a, b])
    if failure == "mismatch":
        record(a, 3, actions=np.full((3, 14), 3., dtype=np.float64))

    def run(scene, options, reference):
        assert options.save_contact_stats is None and list(reference) == ["actions"]
        np.testing.assert_array_equal(reference["actions"], options.commands)
        return dict(ticks=2 if failure == "short" else 3, differences={"angle": 1} if failure == "different" else {})

    monkeypatch.setattr(series, "run", run)
    env = SimpleNamespace(realtime=None)
    out = tmp_path / "out"
    out.mkdir()
    if failure == "mismatch":
        with pytest.raises(ValueError, match="Command mismatch"):
            series.replay(env, task, episodes, out, tmp_path)
        assert not list(out.iterdir())
    else:
        status = series.replay(env, task, episodes, out, tmp_path)
        assert status == int(failure != "none")
        row = json.loads((out / "episode-01.json").read_text())
        actions = episodes[0][2][:row["ticks"]]
        assert row["command_sha256"] == payload_hash(dict(task=task, seed=3, actions=actions))


def test_requires_new_directory_and_ordered_references(tmp_path, monkeypatch):
    a = record(tmp_path / "input.npz")
    out = tmp_path / "results"
    cli = ["reset_series", "--output", str(out), str(a), str(a)]
    monkeypatch.setattr(sys, "argv", cli + ["--compare", str(tmp_path)])
    monkeypatch.setattr(series, "EHSBenchEnv", lambda *args, **kw: pytest.fail("Started Kit"))
    with pytest.raises(SystemExit, match="2"):
        series.main()
    assert not out.exists()
    out.mkdir()
    monkeypatch.setattr(sys, "argv", cli)
    with pytest.raises(SystemExit, match="2"):
        series.main()


@pytest.mark.parametrize("change", ["none", "suffix", "removed", "missing", "status", "shorter", "longer",
                                    "truncated", "strict"])
def test_early_success_checks_full_request_and_terminal_tick(tmp_path, monkeypatch, change):
    actions = np.arange(42, dtype=np.float64).reshape(3, 14)
    source = record(tmp_path / "run.npz", 3, actions=actions)
    task, episodes = series.commands([source, source])
    env = SimpleNamespace(realtime=None)
    stock, fast = tmp_path / "stock", tmp_path / "fast"
    stock.mkdir()
    fast.mkdir()

    def run(scene, options, reference):
        assert len(options.commands) == 3
        ticks = ({"shorter": 1, "longer": 3}.get(change, 2) if reference is not None else 2)
        outcomes = np.zeros((ticks, 3), dtype=np.uint8)
        outcomes[-1] = [1, 1, int(reference is not None and change == "truncated")]
        np.savez(options.save, seed=3, task=task, actions=options.commands[:ticks], outcomes=outcomes)
        return dict(task=task, seed=3, ticks=ticks, done=True, success=True, differences={})

    monkeypatch.setattr(series, "run", run)
    assert series.replay(env, task, episodes, stock, allow_early_success=True) == 0
    meta = stock / "episode-01.json"
    saved = json.loads(meta.read_text())
    assert saved["ticks"] == 2 and saved["requested_ticks"] == 3 and saved["early_success"]
    assert saved["requested_command_sha256"] != saved["command_sha256"]
    if change == "suffix":
        episodes[0][2][-1, 0] += 1
    if change == "missing":
        meta.unlink()
    if change in ("removed", "missing"):
        episodes[0] = (source, 3, actions[:2])
    if change == "status":
        meta.write_text(json.dumps(dict(saved, done=False)))
    if change in ("suffix", "removed", "missing", "status", "strict"):
        with pytest.raises(ValueError, match="reference episode"):
            series.replay(env, task, episodes, fast, stock, allow_early_success=change != "strict")
        assert not list(fast.iterdir())
    else:
        status = series.replay(env, task, episodes, fast, stock, allow_early_success=True)
        assert status == int(change != "none")


@pytest.mark.parametrize("rows", [[], [[0, 1, 0]], [[1, 0, 0]], [[1, 1, 1]],
                                   [[0, 0, 1], [1, 1, 0]], [[1, 1, 0], [1, 1, 0]]])
def test_early_success_rejects_incomplete_or_extra_transitions(rows):
    assert not series._successful_end(np.asarray(rows), len(rows))


@pytest.mark.parametrize("mode", ["clean", "negative_zero", "short", "nonfinite", "pose"])
def test_check_settling_and_reuse_the_same_reset(tmp_path, monkeypatch, mode):
    source = record(tmp_path / "run.npz", 7)
    task, episodes = series.commands([source, source])
    stock, fast = tmp_path / "stock", tmp_path / "fast"
    stock.mkdir()
    fast.mkdir()
    count = int(series.SETTLE_S * series.CONTROL_HZ) * 8
    states, commands = [], []

    @contextmanager
    def trace(scene, enable, *, forces, after_step):
        assert scene is env and enable and forces
        samples = {}
        yield samples
        values = np.zeros(count, dtype=np.float32)
        if scene.realtime:
            if mode == "negative_zero":
                values[9] = -0.
            if mode == "nonfinite":
                values[4] = np.nan
            if mode == "short":
                values = values[:-1]
            scene.realtime.seal_pose_checks += count - int(mode == "pose")
        for _ in values:
            after_step()
        samples["physics.cap.transform"] = values

    def reset(seed):
        assert seed == 7
        states.append(object())
        return states[-1]

    def run(scene, options, reference, *, initial_state):
        assert initial_state is states[-1] and scene is env
        commands.append(initial_state)
        np.savez(options.save, actions=options.commands, task=task, seed=7)
        return dict(episode=len(commands), task=task, seed=7, ticks=3, done=False, success=False, differences={})

    env = SimpleNamespace(realtime=None, reset=reset, seal=SimpleNamespace(torque=.01))
    monkeypatch.setattr(series, "physics_trace", trace)
    monkeypatch.setattr(series, "run", run)
    assert series.replay(env, task, episodes, stock, trace_settle=True) == 0
    env.realtime = SimpleNamespace(backend="accelerated", seal_pose_checks=15)
    if mode in ("nonfinite", "short", "pose"):
        with pytest.raises(RuntimeError, match="settling"):
            series.replay(env, task, episodes, fast, stock, trace_settle=True)
        assert len(commands) == 2
        return
    status = series.replay(env, task, episodes, fast, stock, trace_settle=True)
    assert status == int(mode == "negative_zero")
    assert len(states) == 4 and commands == states
    summary = json.loads((fast / "episode-02.json").read_text())["settling"]
    assert summary["physics_steps"] == summary["seal_pose_checks"] == count
    if mode == "negative_zero":
        assert "sample 9" in summary["differences"]["physics.cap.transform"]
    else:
        assert summary["differences"] == {}
