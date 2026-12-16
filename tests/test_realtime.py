"""Checks that also run outside the Arena container. The physical replay test is in arena.benchmark."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from ehsbench.arena.benchmark import command, compare, physics_trace
from ehsbench.arena.env import home_action
from ehsbench.arena.realtime import Realtime


class Simulator:
    def __init__(self):
        self.steps = []

    def step(self, render=True):
        self.steps.append(render)


@pytest.mark.parametrize("fail", [None, "before", "after"])
def test_decimation_scope(fail):
    sim = Simulator()
    commands = []
    regular = lambda: commands.append("regular")
    base = SimpleNamespace(sim=sim, cfg=SimpleNamespace(decimation=8), _physics_handles_decimation=False,
                           action_manager=SimpleNamespace(apply_action=regular),
                           scene=SimpleNamespace(write_data_to_sim=regular))
    mode = object.__new__(Realtime)
    mode._write = commands.append

    def step(x):
        assert base._physics_handles_decimation
        base.action_manager.apply_action()
        base.scene.write_data_to_sim()
        if fail == "before":
            raise RuntimeError("interrupted")
        sim.step(render=False)
        assert base.scene.write_data_to_sim is regular
        if fail:
            raise RuntimeError("interrupted")
        return x

    env = SimpleNamespace(unwrapped=base, step=step)
    if fail:
        with pytest.raises(RuntimeError, match="interrupted"):
            mode.step(env, 3)
    else:
        assert mode.step(env, 3) == 3
    assert sim.steps == ([] if fail == "before" else [False] * 8)
    assert commands == [3]
    assert base.action_manager.apply_action is regular
    assert base.scene.write_data_to_sim is regular
    assert not base._physics_handles_decimation
    assert "step" not in vars(sim)
    sim.step()
    assert sim.steps[-1] is True


def test_reference_detects_one_float_increment():
    ref = {"right.dq": np.ones((6, 9), dtype=np.float32)}
    run = {"right.dq": ref["right.dq"].copy()}
    assert not compare(run, ref)
    run["right.dq"][3, 0] += np.finfo(np.float32).eps
    assert compare(run, ref) == {"right.dq": {"first": 3, "max_abs": np.finfo(np.float32).eps}}
    with pytest.raises(ValueError, match="shape"):
        compare({"right.dq": run["right.dq"][:-1]}, ref)


def test_comparison_reports_unsigned_flag_changes_in_both_directions():
    values = {"outcomes": np.array([[0, 1]], dtype=np.uint8)}
    baseline = {"outcomes": np.array([[1, 0]], dtype=np.uint8)}
    assert compare(values, baseline) == {"outcomes": {"first": 0, "max_abs": 1.0}}


def test_physics_trace_reads_after_fetch_and_keeps_independent_samples(monkeypatch):
    sim = Simulator()
    buffer = np.zeros(1, dtype=np.float32)

    def read():
        buffer[0] = len(sim.steps)
        return SimpleNamespace(ptr=1, array=buffer)

    view = SimpleNamespace(get_dof_positions=read, get_dof_velocities=read, get_link_transforms=read,
                           get_link_velocities=read, get_transforms=read, get_velocities=read)
    asset = SimpleNamespace(root_view=view)
    env = SimpleNamespace(env=SimpleNamespace(unwrapped=SimpleNamespace(sim=sim)), arms={"left": asset},
                          scene={"cap": asset}, _objects=lambda: ["cap"])

    def cat(values):
        frame = np.concatenate(values)
        return SimpleNamespace(detach=lambda: SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: frame)))

    monkeypatch.setitem(sys.modules, "warp", SimpleNamespace(to_torch=lambda raw: raw.array))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cat=cat))
    with pytest.raises(RuntimeError, match="interrupted"):
        with physics_trace(env, True) as samples:
            for _ in range(8):
                sim.step(render=False)
            raise RuntimeError("interrupted")
    assert "step" not in vars(sim)
    assert len(samples) == 6
    for values in samples.values():
        np.testing.assert_array_equal(np.stack(values).ravel(), np.arange(1, 9))


def test_benchmark_drives_both_arms_without_mutating_home():
    home = home_action()
    x = command(home, 0.25)
    assert np.array_equal(home, home_action())
    assert np.array_equal(command(home, 0), home)
    for i in (0, 7):
        assert x[i] != home[i]
        assert home[i + 6] == 0 < x[i + 6] < 0.05
        assert all(command(home, t)[i + 1] >= 0 for t in np.arange(0, 3, .05))


@pytest.mark.parametrize("won, tick", [(False, 12), (True, 12), (False, 29)])
def test_streaming_tick_runs_exactly_eight_steps_at_episode_boundary(won, tick):
    """Terminal ticks run the Arena reset path without integrating a second time."""
    sim = Simulator()
    commands = []
    regular = lambda: commands.append("managed")
    base = SimpleNamespace(sim=sim, cfg=SimpleNamespace(decimation=8), _physics_handles_decimation=False,
                           action_manager=SimpleNamespace(apply_action=regular),
                           scene=SimpleNamespace(write_data_to_sim=regular),
                           episode_length_buf=np.asarray([tick]), max_episode_length=30, common_step_counter=tick,
                           _sim_step_counter=8 * tick)
    boundary = won or tick == 29

    def managed(x):
        assert boundary
        assert base.common_step_counter == base.episode_length_buf[0] == tick
        base.action_manager.apply_action()
        base.scene.write_data_to_sim()
        base.sim.step()
        # A reset inside Arena must have access to the real simulator methods.
        assert "step" not in vars(sim)
        assert base.scene.write_data_to_sim is regular
        return "reset"

    owner = SimpleNamespace(env=SimpleNamespace(unwrapped=base, step=managed),
                            layout=None, spec=None, control_dt=1 / 30)
    mode = object.__new__(Realtime)
    mode._env = owner
    mode._stream = True
    mode._write = commands.append
    mode._assets = []
    mode._no = False
    state = object()

    def progress():
        assert base.common_step_counter == base.episode_length_buf[0] == tick + 1
        owner._pre_reset_state = state

    base.update_task_progress = progress
    base.progress_tracker = SimpleNamespace(is_complete=lambda: [won])
    result = mode.control_step(9)
    assert sim.steps == [False] * 8
    assert commands == [9]
    if boundary:
        assert result == "reset"
    else:
        assert result[2:4] == (False, False)
        assert owner._pre_reset_state is state
        assert base._sim_step_counter == 8 * (tick + 1)
        assert base.common_step_counter == base.episode_length_buf[0] == tick + 1


def test_replay_uses_the_recorded_layout():
    from ehsbench.arena.benchmark import replay_settings

    saved = dict(task=np.array("lift_bottle"), seed=np.array(7), actions=np.zeros((1, 14)))
    trace = saved.copy()
    assert replay_settings(None, None, trace) == ("lift_bottle", 7)
    assert set(trace) == {"actions"}
    assert replay_settings(None, None, trace) == ("lift_tube", 0)
    assert replay_settings("pick_place_tube", 3, trace) == ("pick_place_tube", 3)
    with pytest.raises(ValueError, match="--seed 7"):
        replay_settings("lift_bottle", 0, saved.copy())
    with pytest.raises(ValueError, match="--task lift_bottle"):
        replay_settings("lift_tube", None, saved.copy())


def test_stock_physics_mode_does_not_load_an_adapter(monkeypatch, tmp_path):
    from ehsbench.arena.accelerator import Accelerator

    monkeypatch.setenv("EHSBENCH_PHYSX", "stock")
    engine = Accelerator("cuda:0", tmp_path)
    assert engine.backend == "stock" and not any(engine.counts())
    engine.close()
    monkeypatch.setenv("EHSBENCH_PHYSX", "unchecked")
    with pytest.raises(ValueError, match="accelerated or stock"):
        Accelerator("cuda:0", tmp_path)


def test_stock_launcher_never_preloads_private_libraries(monkeypatch, tmp_path):
    from pathlib import Path
    import subprocess

    wrapper = Path(__file__).resolve().parents[1] / "tools/realtime/run.sh"
    monkeypatch.delenv("LD_PRELOAD", raising=False)
    monkeypatch.setenv("EHSBENCH_PHYSX", "stock")
    monkeypatch.setenv("EHSBENCH_REALTIME_DIR", str(tmp_path))
    command = 'test -z "${LD_PRELOAD:-}" && test "$EHSBENCH_REALTIME" = "$EHSBENCH_REALTIME_DIR"'
    subprocess.run(["bash", str(wrapper), "bash", "-ec", command], check=True)
    monkeypatch.delenv("EHSBENCH_PHYSX")
    run = subprocess.run(["bash", str(wrapper), "true"], capture_output=True, text=True)
    assert run.returncode == 1 and "libehsbench.so" in run.stderr


def test_benchmark_only_requires_solver_use_when_enabled(monkeypatch, tmp_path):
    from ehsbench.arena.accelerator import Accelerator
    from ehsbench.arena.benchmark import run

    monkeypatch.setenv("EHSBENCH_PHYSX", "stock")
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda: None)))
    ticks = iter((0, 8, 0, 8))
    sim = SimpleNamespace(get_physics_step_count=lambda: next(ticks), get_physics_dt=lambda: 1 / 240)
    env = SimpleNamespace(env=SimpleNamespace(unwrapped=SimpleNamespace(sim=sim)), reset=lambda seed: None,
                          realtime=Accelerator("cuda:0", tmp_path), control_dt=1 / 30,
                          step=lambda x: SimpleNamespace(state=None, success=False, done=False))
    args = SimpleNamespace(task="lift_tube", seed=0, scripted=False, commands=np.zeros((1, 14)), save=None,
                           physics_trace=False, trace_forces=False, pace=False)
    assert run(env, args)["physx_backend"] == "stock"
    env.realtime.backend = "accelerated"
    with pytest.raises(RuntimeError, match="No accelerated solver"):
        run(env, args)


def test_plain_lab_without_integrations():
    """Use a fresh interpreter so collection cannot mask new eager imports."""
    import subprocess
    from pathlib import Path

    source = """
import sys
class BlockIntegrations:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(("isaac_sim_accelerator", "isaac_camera_streams")):
            raise AssertionError(fullname)
sys.meta_path.insert(0, BlockIntegrations())
from ehsbench.arena.env import EHSBenchEnv, home_action
from ehsbench.arena.realtime import Accelerator
import os
os.environ["EHSBENCH_PHYSX"] = "stock"
engine = Accelerator("cpu", ".")
assert not any(engine.counts())
engine.close()
"""
    subprocess.run([sys.executable, "-c", source], cwd=Path(__file__).resolve().parents[1], check=True)


def test_lab_stock_without_package(tmp_path, monkeypatch):
    import subprocess
    from pathlib import Path

    launcher = tmp_path / "isaaclab.sh"
    launcher.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
    launcher.chmod(0o755)
    # Simulate a host with no accelerator even if the test interpreter has a wheel.
    (tmp_path / "python3").symlink_to("/bin/false")
    import os
    monkeypatch.setenv("PATH", str(tmp_path) + ":" + os.environ["PATH"])
    monkeypatch.setenv("ISAACLAB_PATH", str(tmp_path))
    monkeypatch.setenv("ISAAC_ACCELERATOR_ROOT", str(tmp_path))
    monkeypatch.setenv("EHSBENCH_PHYSX", "stock")
    monkeypatch.delenv("PYTHONPATH", raising=False)
    wrapper = Path(__file__).resolve().parents[1] / "tools/realtime/run.sh"
    result = subprocess.check_output(["bash", str(wrapper), "--lab", "-m", "my_task", "--quiet"],
                                     text=True, cwd=tmp_path)
    assert result.splitlines() == ["-p", "-m", "my_task", "--quiet"]
