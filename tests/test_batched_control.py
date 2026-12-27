"""CPU checks for the opt-in, single-scene Lab control optimizations."""

import sys
from types import SimpleNamespace as Obj

import numpy as np
import pytest

from ehsbench.arena.realtime import Realtime, StateReader


class Step(list):
    def copy_(self, other):
        self[:] = other[:]


def pending_case(won=False):
    calls = []

    def term(env):
        calls.append("test")
        return [won]

    runner = Obj(predicate_chains={"goal": [(term, 1.0)]}, _consecutive_step_requirements=[],
                 current_predicate_index={"goal": [0]})
    tracker = Obj(num_envs=1, subtasks_are_sequential=False, _subtask_runners=[], _tracked_event_runners=[], runners=[runner],
                  _requires_step_index=False, desired_subtask_success_state=None,
                  is_complete=lambda: [False], _last_processed_step=Step([3]))
    base = Obj(progress_tracker=tracker, _task_progress_step=14, common_step_counter=15,
               episode_length_buf=[4], max_episode_length=20,
               update_task_progress=lambda: calls.append("managed"))
    mode = Realtime.__new__(Realtime)
    mode._fast_control = True
    mode._env = Obj(_success_term=term)
    return mode, base, calls


@pytest.mark.parametrize("failure", [None, "step", "progress"])
def test_last_fetch_defers_mesh_until_progress_and_releases_on_failure(failure):
    mode, base, calls = pending_case()

    def step(render):
        assert render is False
        calls.append("step")
        if failure == "step" and calls.count("step") == 8:
            raise RuntimeError("step")

    def progress(_):
        calls.append("progress")
        if failure == "progress":
            raise RuntimeError("progress")
        return True

    mode._env.env = Obj(unwrapped=base)
    mode._stream = True
    mode._readback = calls.append
    mode._write = lambda command: None
    mode._advance_progress = progress
    mode._assets = []
    mode._no = False
    base._sim_step_counter = 0
    base.episode_length_buf = np.array([4])
    base.sim = Obj(step=step)
    base.cfg = Obj(decimation=8)
    if failure:
        with pytest.raises(RuntimeError, match=failure):
            mode.control_step(None)
    else:
        mode.control_step(None)
        assert base._sim_step_counter == 8
    progress_calls = [] if failure == "step" else ["progress"]
    assert calls == ["step"] * 7 + [True, "step"] + progress_calls + [False]


def test_trace_reads_strided_storage_after_each_fetch(monkeypatch):
    from ehsbench.arena.benchmark import physics_trace

    torch = pytest.importorskip("torch")
    monkeypatch.setitem(sys.modules, "warp", Obj(to_torch=lambda raw: raw.tensor))
    source = torch.zeros((2, 3)).T
    sim = Obj(step=lambda: source.add_(1))

    def read():
        return Obj(ptr=source.data_ptr(), tensor=source, shape=source.shape, strides=source.stride())

    obj = Obj(root_view=Obj(get_transforms=read, get_velocities=read))
    env = Obj(env=Obj(unwrapped=Obj(sim=sim)), arms={}, scene={"cap": obj}, _objects=lambda: ["cap"])
    with physics_trace(env, True) as records:
        for _ in range(4):
            sim.step()
    for name in ("physics.cap.transform", "physics.cap.velocity"):
        np.testing.assert_array_equal(records[name][:, 0, 0], [1., 2., 3., 4.])


def test_trace_detects_layout_change_at_the_same_address():
    from ehsbench.arena.benchmark import trace_buffer

    torch = pytest.importorskip("torch")
    source = torch.arange(9, dtype=torch.float32).reshape(3, 3)
    cache, conversions = {}, []

    def convert(raw):
        conversions.append(raw.ptr)
        return raw.tensor

    def sample(x):
        raw = Obj(ptr=x.data_ptr(), tensor=x, shape=x.shape, strides=x.stride(), dtype=x.dtype)
        return trace_buffer(cache, "forces", raw, convert)

    assert sample(source) is sample(source)
    assert len(conversions) == 1
    assert sample(source.T).tolist() == [0., 3., 6., 1., 4., 7., 2., 5., 8.]
    source.add_(1.)
    assert sample(source.T)[0] == 1.
    with pytest.raises(RuntimeError, match="layout changed for forces"):
        sample(source.reshape(-1))
    with pytest.raises(RuntimeError, match="layout changed for forces"):
        sample(source.view(torch.int32))


def test_pending_tick_updates_only_arena_step_snapshots():
    mode, base, calls = pending_case()
    mode._advance_progress(base)
    base.episode_length_buf[0] += 1
    assert calls == ["test"]
    assert base._task_progress_step == 15
    assert base.progress_tracker._last_processed_step == [4]
    mode._advance_progress(base)
    assert calls == ["test", "managed"]  # Arena deduplicates the same tick.


def test_success_returns_to_managed_boundary():
    mode, base, calls = pending_case(won=True)
    mode._advance_progress(base)
    assert calls == ["test", "managed"]
    assert mode._env._success_snapshot is None
    assert base._task_progress_step == 14 and base.progress_tracker._last_processed_step == [3]


def test_success_snapshot_is_scoped_even_if_arena_raises():
    mode, base, calls = pending_case(won=True)

    def fail():
        assert mode._env._success_snapshot == [True]
        raise RuntimeError("recorder")

    base.update_task_progress = fail
    with pytest.raises(RuntimeError, match="recorder"):
        mode._advance_progress(base)
    assert calls == ["test"] and mode._env._success_snapshot is None


@pytest.mark.parametrize("change", [
    lambda mode, base, t, r: setattr(t, "subtasks_are_sequential", True),
    lambda mode, base, t, r: setattr(base, "_task_progress_step", 11),
    lambda mode, base, t, r: setattr(mode, "_fast_control", False),
    lambda mode, base, t, r: setattr(t, "_tracked_event_runners", [object()]),
    lambda mode, base, t, r: setattr(t, "_subtask_runners", [object()]),
    lambda mode, base, t, r: setattr(t, "num_envs", 2),
    lambda mode, base, t, r: setattr(t, "desired_subtask_success_state", [False]),
    lambda mode, base, t, r: setattr(t, "_requires_step_index", True),
    lambda mode, base, t, r: setattr(t, "is_complete", lambda: [True]),
    lambda mode, base, t, r: setattr(t, "_last_processed_step", Step([1])),
    lambda mode, base, t, r: setattr(base, "max_episode_length", 4),
    lambda mode, base, t, r: setattr(base, "episode_length_buf", [1]),
    lambda mode, base, t, r: setattr(r, "_consecutive_step_requirements", [1]),
    lambda mode, base, t, r: setattr(r, "predicate_chains", {"goal": [(lambda env: [False], 1.)]}),
    lambda mode, base, t, r: r.predicate_chains["goal"].append((mode._env._success_term, 1.)),
    lambda mode, base, t, r: setattr(r, "current_predicate_index", {"goal": [1]}),
    lambda mode, base, t, r: delattr(r, "predicate_chains"),
])
def test_custom_trackers_and_resets_use_arena(change):
    mode, base, calls = pending_case()
    t = base.progress_tracker
    change(mode, base, t, t.runners[0])
    mode._advance_progress(base)
    assert calls == ["managed"]


def scene_fixture(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setitem(sys.modules, "warp", Obj(to_torch=lambda raw: raw.tensor))

    def read(value):
        raw = Obj(ptr=value.data_ptr(), tensor=value, shape=tuple(value.shape), dtype=value.dtype,
                  strides=tuple(m * value.element_size() for m in value.stride()), device=value.device)
        return lambda **kwargs: raw

    def arm(names, q):
        return Obj(prim_paths=names, get_dof_positions=read(q), get_dof_velocities=read(q + 50),
                   get_link_transforms=read(q[:, :7]))

    def bodies(names, x):
        return Obj(prim_paths=names, get_transforms=read(x[:, :7]), get_velocities=read(x[:, 7:]))

    def contact(names, n):
        return Obj(sensor_paths=names, filter_paths=[["vessel", "cap"] for _ in names],
                   sensor_count=len(names), filter_count=2, get_normal_contact_force_matrix=read(n),
                   get_friction_contact_force_matrix=read(n / -4))

    keys = ["left", "right"]
    objects = ["vessel", "cap", "beaker", "rack"]
    sensors = [f"{side}_contact_{jaw}" for side in keys for jaw in ("fixed", "moving")]
    q = torch.arange(18, dtype=torch.float32).reshape(2, 9)
    x = torch.arange(52, dtype=torch.float32).reshape(4, 13)
    n = torch.arange(24, dtype=torch.float32).reshape(4, 2, 3)
    arms = {k: Obj(root_view=arm([k], q[i:i+1]), body_names=["link"]) for i, k in enumerate(keys)}
    sim = Obj(create_articulation_view=lambda names: arm(names, q),
              create_rigid_body_view=lambda names: bodies(names, x),
              create_rigid_contact_view=lambda names, **kw: contact(names, n))

    class Scene(dict):
        pass

    scene = Scene({k: Obj(root_view=bodies([k], x[i:i+1])) for i, k in enumerate(objects)})
    scene.articulations = arms
    for i, k in enumerate(sensors):
        scene[k] = Obj(contact_view=contact([k], n[i:i+1]), _physics_sim_view=sim)
    env = Obj(scene=scene, arms=arms, _objects=lambda: objects, env=Obj(unwrapped=Obj(physics_dt=1 / 240)),
              joint_ids={k: list(range(9)) for k in keys}, targets=np.zeros(14), t=0, origin=np.zeros(3),
              ik={k: Obj(fk=lambda joints: (np.zeros(3), np.eye(3))) for k in keys})
    return env, sim


def test_batch_preserves_public_state_and_spectator_order(monkeypatch):
    env, _ = scene_fixture(monkeypatch)
    old, batched = StateReader(env), StateReader(env, batch=True)
    assert len(old.sources) == 20 and len(batched.sources) == 6 and batched.batched
    for include_links in (False, True, True):
        for reader in (old, batched):
            if include_links:
                reader.enable_stage_poses(env)
            reader.read(env)
        np.testing.assert_array_equal(batched.last, old.last)
        if include_links:
            assert len(batched.sources) == 8
            assert list(batched.stage_poses()) == list(old.stage_poses())
            for key, row in old.stage_poses().items():
                np.testing.assert_array_equal(batched.stage_poses()[key], row)


@pytest.mark.parametrize("problem", ["arms", "objects", "sensors", "filters", "missing", "multi", "duplicate", "extra_filter", "extra_shape"])
def test_unexpected_view_layout_restores_original_sources(monkeypatch, problem):
    env, sim = scene_fixture(monkeypatch)
    sensor = env.scene["left_contact_fixed"]
    if problem == "arms":
        sim.create_articulation_view = lambda names: Obj(prim_paths=names[::-1])
    elif problem == "objects":
        sim.create_rigid_body_view = lambda names: Obj(prim_paths=names[::-1])
    elif problem == "sensors":
        sim.create_rigid_contact_view = lambda names, **kw: Obj(sensor_paths=names[::-1])
    elif problem == "filters":
        sensor.contact_view.filter_paths[0].reverse()
    elif problem == "extra_shape":
        sensor.contact_view.sensor_count = 2
    elif problem == "extra_filter":
        sensor.contact_view.filter_count = 3
    elif problem == "duplicate":
        sensor.contact_view.sensor_paths[0] = "right_contact_fixed"
    elif problem == "multi":
        sensor.contact_view.sensor_paths.append("other_link")
    else:
        del sim.create_rigid_contact_view
    reader = StateReader(env, batch=True)
    assert not reader.batched and len(reader.sources) == 20


@pytest.mark.parametrize("won", [False, True])
def test_builtin_success_is_measured_on_host_once(won):
    torch = pytest.importorskip("torch")
    mode, base, calls = pending_case()
    mode._stream_term = mode._env._success_term
    mode._env._measure_success = lambda: calls.append("host") or won
    base.device = "cpu"

    def record():
        calls.append("managed")
        snapshot = mode._env._success_snapshot
        assert snapshot.dtype == torch.bool and snapshot.tolist() == [True]

    base.update_task_progress = record
    assert mode._advance_progress(base) is not won
    if won:
        assert calls == ["host", "managed"]
        assert mode._env._success_snapshot is None
    else:
        assert calls == ["host"]
        assert base.progress_tracker._last_processed_step == [4]


def test_changed_success_predicate_cannot_reuse_host_result():
    mode, base, calls = pending_case()
    mode._stream_term = mode._env._success_term
    mode._env._measure_success = lambda: pytest.fail("previous predicate")
    mode._env._success_term = lambda env: [True]
    assert mode._advance_progress(base) is False
    assert calls == ["managed"]


def test_grouped_targets_keep_individual_buffers_current():
    torch = pytest.importorskip("torch")
    writes = []
    mode = Realtime.__new__(Realtime)
    mode._fast_control = True
    mode._both_ids = [0, 1]
    mode._ids = [0]
    mode._command_wp = mode._command = torch.empty(2, 9)
    view = Obj(set_dof_position_targets=lambda data, ids: writes.append((data.clone(), ids)))
    mode._both = view
    targets = [torch.empty(1, 9) for _ in range(2)]
    mode._targets = [(view, target, target, slice(i * 9, i * 9 + 9)) for i, target in enumerate(targets)]
    action = torch.arange(36, dtype=torch.float32)[None, ::2]
    mode._write(action)
    assert len(writes) == 1 and writes[0][1] == [0, 1]
    assert torch.equal(writes[0][0], action.reshape(2, 9))
    assert torch.equal(torch.cat(targets, dim=1), action)
    mode._fast_control = False
    mode._write(-action)
    assert [ids for _, ids in writes[1:]] == [[0], [0]]
    assert torch.equal(torch.cat([x for x, _ in writes[1:]], dim=1), -action)


def test_same_address_with_new_layout_or_type_rebuilds_view(monkeypatch):
    torch = pytest.importorskip("torch")
    env, _ = scene_fixture(monkeypatch)
    state = StateReader(env, batch=True)
    data = torch.arange(28, dtype=torch.float32)
    raw = Obj(ptr=data.data_ptr(), device=data.device)
    state.sources[2] = lambda: raw

    def bind(view):
        assert view.data_ptr() == raw.ptr
        raw.tensor, raw.shape, raw.dtype = view, tuple(view.shape), view.dtype
        raw.strides = tuple(m * view.element_size() for m in view.stride())

    bind(data[:14].reshape(2, 7))
    first = state._view(2)
    old = state._packing = object()
    assert state._view(2) is first and state._packing is old
    bind(data[::2].reshape(2, 7))
    np.testing.assert_array_equal(state._view(2), data[::2])
    assert state._packing is None
    state._packing = old
    bind(data[::2].reshape(7, 2))
    assert state._view(2).shape == (14,) and state._packing is None
    state._packing = old
    bind(data.view(torch.int32)[::2].reshape(7, 2))
    assert state._view(2).dtype == torch.int32 and state._packing is None
    state._packing = old
    raw.device = "replacement"
    state._view(2)
    assert state._packing is None


def test_incomplete_view_metadata_never_reuses_an_old_layout(monkeypatch):
    torch = pytest.importorskip("torch")
    env, _ = scene_fixture(monkeypatch)
    state = StateReader(env, batch=True)
    data = torch.arange(28, dtype=torch.float32)
    raw = Obj(ptr=data.data_ptr(), tensor=data[:14])
    state.sources[0] = lambda: raw
    state._view(0)
    raw.tensor = data[::2]
    np.testing.assert_array_equal(state._view(0), data[::2])
    assert state.buffers[0] == (None, None)


def test_strided_pose_read_is_live_when_only_values_change(monkeypatch):
    env, _ = scene_fixture(monkeypatch)
    reader = StateReader(env, batch=True)
    poses = reader.sources[2]().tensor
    assert not poses.is_contiguous()
    first = reader._view(2).clone()
    poses.add_(100)
    reader._packing = object()
    np.testing.assert_array_equal(reader._view(2), first + 100)
    assert reader._packing is None


def test_seal_reads_live_objects_in_validated_order_and_rejects_a_different_pose(monkeypatch):
    env, _ = scene_fixture(monkeypatch)
    env.contact_audit = True
    rt = Realtime.__new__(Realtime)
    rt._state, rt._env = StateReader(env, batch=True), env
    seen = []
    rt._readback = lambda value: seen.append(value)
    seal = Obj(views=[env.scene[name].root_view for name in ("vessel", "cap")],
               observe=lambda v, c: seen.append(np.stack((v, c))), update=lambda: seen.append("individual"))
    poses = rt._state.sources[2]().tensor
    rt.update_seal(seal)
    assert seen[0] is False and seen[2] is True and rt.seal_pose_checks == 1
    np.testing.assert_array_equal(seen[1], poses[:2])
    replacement = poses.contiguous()
    rt._state.sources[2] = lambda: Obj(ptr=replacement.data_ptr(), tensor=replacement)
    rt._state._packing = object()
    replacement[0, 0] = -0.
    with pytest.raises(RuntimeError, match="Seal pose mismatch"):
        rt.update_seal(seal)
    assert rt._state._packing is None and rt.seal_pose_checks == 1
    env.contact_audit = False
    rt._readback = None
    replacement[0, 0] = 123.
    rt.update_seal(seal)
    assert seen[-1][0, 0] == 123. and rt.seal_pose_checks == 1
    rt._state.objects.reverse()
    rt.update_seal(seal)
    assert seen[-1] == "individual"
    rt._state.objects.reverse()
    rt._state.batched = False
    rt.update_seal(seal)
    assert seen[-1] == "individual"


def test_seal_staging_keeps_snapshots_across_dtype_and_inference_mode_changes(monkeypatch):
    torch = pytest.importorskip("torch")
    env, _ = scene_fixture(monkeypatch)
    env.contact_audit = False
    rt = Realtime.__new__(Realtime)
    rt._state, rt._env = StateReader(env, batch=True), env
    samples = []
    seal = Obj(observe=lambda v, c: samples.append((v, c)))
    poses = rt._state.sources[2]().tensor

    def replace(value):
        rt._state.sources[2] = lambda: Obj(ptr=value.data_ptr(), tensor=value)
        rt.update_seal(seal)
        np.testing.assert_array_equal(np.stack(samples[-1]), value[:2])

    with torch.inference_mode():
        replace(poses)
    old = rt._seal_buffer
    replace(poses + 100)
    assert rt._seal_buffer is old
    np.testing.assert_array_equal(np.stack(samples[0]), poses[:2])
    new_poses = poses.double() + 1.e-11
    replace(new_poses)
    assert rt._seal_buffer is not old
    replace(new_poses + 200)
    np.testing.assert_array_equal(np.stack(samples[2]), new_poses[:2])
    rt._state.sources[2] = lambda: Obj(ptr=poses.data_ptr(), tensor=poses[:1])
    seal.update = lambda: "individual"
    assert rt.update_seal(seal) == "individual"
    assert len(samples) == 4


def test_seal_buffer_retries_with_ordinary_memory_and_keeps_reading(monkeypatch):
    torch = pytest.importorskip("torch")
    env, _ = scene_fixture(monkeypatch)
    env.contact_audit = False
    rt = Realtime.__new__(Realtime)
    rt._state, rt._env = StateReader(env, batch=True), env
    source = rt._state.sources[2]().tensor
    original = torch.empty
    calls, seen = [], []

    def allocate(*args, **kwargs):
        if args == ((2, 7),):
            calls.append(kwargs.get("device"))
            if "pin_memory" in kwargs:
                raise RuntimeError("staging unavailable")
        return original(*args, **kwargs)

    seal = Obj(observe=lambda v, c: seen.append((v, c)))
    monkeypatch.setattr(torch, "empty", allocate)
    rt.update_seal(seal)
    old = source.clone()
    source.add_(.25)
    rt.update_seal(seal)
    assert calls == ["cpu", "cpu"]
    np.testing.assert_array_equal(np.stack(seen[0]), old[:2])
    np.testing.assert_array_equal(np.stack(seen[1]), source[:2])


def test_new_views_invalidate_packing_and_keep_prior_snapshot(monkeypatch):
    env, _ = scene_fixture(monkeypatch)
    state = StateReader(env, batch=True)
    state.read(env)
    prior = state.last
    copy = prior.copy()
    source = state.sources[0]().tensor + 100
    state.sources[0] = lambda: Obj(ptr=source.data_ptr(), tensor=source)
    state._packing = object()
    state.read(env)
    assert state._packing is None
    np.testing.assert_array_equal(prior, copy)
    np.testing.assert_array_equal(state.last[:18], prior[:18] + 100)
    state._packing = object()
    state.enable_stage_poses(env)
    assert state._packing is None
    assert state.stage_poses() is None
    state.read(env)
    assert state.stage_poses() is not None


@pytest.mark.parametrize("supported", [False, True])
def test_graph_falls_back_to_original_math_and_captures_only_once(monkeypatch, supported):
    torch = pytest.importorskip("torch")
    env, _ = scene_fixture(monkeypatch)
    reader = StateReader(env, batch=True)
    reader._warmup = 1
    data = [Obj(is_cuda=True)]
    calls = []
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    def capture(values):
        calls.append("capture")
        if not supported:
            raise RuntimeError("graph unavailable")
        return Obj(replay=lambda: calls.append("replay")), values

    reader._combine = lambda values: calls.append("direct") or values
    reader._capture = capture
    with torch.inference_mode():
        for _ in range(3):
            assert reader._pack(data) is data
    assert calls[:2] == ["direct", "capture"]
    assert calls[2:] == ["replay" if supported else "direct"] * 2


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf", "-inf"])
def test_invalid_pace_rate(value):
    import argparse
    from ehsbench.arena import benchmark

    with pytest.raises(argparse.ArgumentTypeError):
        benchmark._pace_multiplier(value)


@pytest.mark.parametrize("multiplier", [None, 1., 2.])
def test_actual_deadlines_include_wake_delay_and_keep_every_command(monkeypatch, multiplier):
    from ehsbench.arena import benchmark

    # Simulate oversleeping the first deadline. The next command misses
    # its deadline by 1.25 periods. A short command starts the recovery.
    period = 1 / 30 / (multiplier or 1.)
    clock = [0.]
    sleeps, sent = [], []
    durations = iter((.5, 1.5, .25, .25, .25))

    def step(x):
        sent.append(x.copy())
        clock[0] += next(durations) * period
        return Obj(state=None, success=False, done=False)

    def sleep(seconds):
        sleeps.append(seconds)
        clock[0] += seconds + (.75 * period if len(sleeps) == 1 else 0)

    monkeypatch.setitem(sys.modules, "torch", Obj(cuda=Obj(synchronize=lambda: None)))
    monkeypatch.setattr(benchmark, "time", Obj(perf_counter=lambda: clock[0], sleep=sleep))
    sim = Obj(get_physics_step_count=lambda: len(sent) * 8, get_physics_dt=lambda: 1 / 240)
    env = Obj(env=Obj(unwrapped=Obj(sim=sim)), reset=lambda _: None,
              realtime=None, control_dt=1 / 30, step=step)
    commands = np.arange(70).reshape(5, 14)
    args = Obj(task="lift_tube", seed=0, scripted=False, commands=commands, save=None, physics_trace=False,
               trace_forces=False, pace=multiplier is None, pace_rate=multiplier, report_ticks=True)
    result = benchmark.run(env, args)
    np.testing.assert_array_equal(sent, commands)
    assert result["paced"] and result["pace_rate"] == (multiplier or 1.)
    assert result["physics_steps"] == 40 and result["ticks"] == 5
    from ehsbench.arena.contact_audit import payload_hash

    assert result["command_sha256"] == payload_hash(dict(task=args.task, seed=args.seed, actions=commands))
    assert result["completion_s"] == pytest.approx(np.array([.5, 3.25, 3.5, 3.75, 4.25]) * period)
    assert result["tick_s"] == pytest.approx(np.array([.5, 1.5, .25, .25, .25]) * period)
    assert result["wall_s"] == pytest.approx(5 * period)
    assert result["max_lag_ms"] == pytest.approx(1250 * period)
    assert result["late_ticks"] == 2 and result["max_lag_tick"] == 2 and result["over_one_period"] == 1
    detail = result["deadlines"]
    assert (detail["work_over_period"], detail["carried_delay"], detail["delayed_start"]) == (1, 1, 0)
    assert detail["work_only_peak_ms"] == pytest.approx(500 * period)
    assert detail["max_start_gap_ms"] == pytest.approx(750 * period)
    assert sleeps == pytest.approx(np.array([.5, .25, .75]) * period)
    assert "target_pass" not in result


def test_exactly_on_schedule_is_not_late():
    from ehsbench.arena.benchmark import pace_metrics

    stats = pace_metrics([.25, .5, .75], .25)
    assert stats["late_ticks"] == stats["over_one_period"] == 0
    assert stats["max_lag_tick"] is None
    assert stats["max_lag_ms"] == stats["p95_lag_ms"] == 0


def test_reported_command_hash_stops_at_early_termination(monkeypatch):
    from ehsbench.arena import benchmark
    from ehsbench.arena.contact_audit import payload_hash

    sent = []

    def step(x):
        sent.append(x.copy())
        return Obj(state=None, success=True, done=True)

    monkeypatch.setitem(sys.modules, "torch", Obj(cuda=Obj(synchronize=lambda: None)))
    sim = Obj(get_physics_step_count=lambda: len(sent) * 8, get_physics_dt=lambda: 1 / 240)
    env = Obj(env=Obj(unwrapped=Obj(sim=sim)), reset=lambda _: None,
              realtime=None, control_dt=1 / 30, step=step)
    commands = np.arange(42, dtype=np.float32).reshape(3, 14)
    args = Obj(task="lift_tube", seed=21, scripted=False, commands=commands, save=None,
               physics_trace=False, trace_forces=False, pace=False, report_ticks=True)
    result = benchmark.run(env, args)
    assert result["ticks"] == 1 and result["done"]
    assert result["command_sha256"] == payload_hash(dict(task=args.task, seed=args.seed, actions=commands[:1]))


@pytest.mark.parametrize("options, message", [
    (["--save-final-state", "existing.npz"], "new .npz"),
    (["--save-final-state", "missing-extension"], "new .npz"),
    (["--save-final-state", "last.npz", "--save", "last"], "final state and full trajectory"),
    (["--save-final-state", "last.npz", "--save", "run", "--save-contact-stats", "last.npz"],
     "final state and solver statistics"),
    (["--commands", "existing.npz", "--save", "existing"], "input and the recorded trajectory"),
    (["--reference", "existing.npz", "--save", "linked.npz"], "input and the recorded trajectory"),
    (["--reference", "existing.npz", "--save", "run", "--save-contact-stats", "linked.npz"],
     "separate file for solver statistics"),
    (["--save", "run", "--save-contact-stats", "./run.npz"], "separate file for solver statistics"),
])
def test_separate_outputs_before_starting_isaac(monkeypatch, tmp_path, capsys, options, message):
    from ehsbench.arena import benchmark

    source = tmp_path / "existing.npz"
    np.savez(source, actions=np.ones((2, 14), dtype=np.float32))
    (tmp_path / "linked.npz").hardlink_to(source)
    original = source.read_bytes()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["benchmark", *options])
    monkeypatch.setattr(benchmark, "EHSBenchEnv", lambda *a, **k: pytest.fail("Launched the simulator"))
    with pytest.raises(SystemExit) as exc:
        benchmark.main()
    assert exc.value.code == 2 and message in capsys.readouterr().err
    assert source.read_bytes() == original


@pytest.mark.parametrize("terminal", (False, True))
def test_final_snapshot_outside_timing(monkeypatch, tmp_path, terminal):
    from ehsbench.arena import benchmark
    from ehsbench.arena.contact_audit import payload_hash

    clock, sent, syncs = [0.], [], []
    monkeypatch.setitem(sys.modules, "torch", Obj(cuda=Obj(synchronize=lambda: syncs.append(clock[0]))))
    monkeypatch.setattr(benchmark, "time", Obj(perf_counter=lambda: clock[0]))

    def apply(x):
        sent.append(x)
        clock[0] += .01
        return Obj(state=len(sent), success=terminal, done=terminal, terminated=terminal, truncated=False)

    reads = []

    def snapshot(env, state, *, done):
        assert syncs[-1] == clock[0] and sent
        reads.append((state, done))
        clock[0] += 10.
        return {"left.q": np.array([-0., state], dtype=np.float32)}

    monkeypatch.setattr(benchmark, "snapshot", snapshot)
    sim = Obj(get_physics_step_count=lambda: len(sent) * 8, get_physics_dt=lambda: 1 / 240)
    env = Obj(env=Obj(unwrapped=Obj(sim=sim)), reset=lambda _: None,
              realtime=None, control_dt=1 / 30, step=apply)
    path = tmp_path / "last.npz"
    args = Obj(task="lift_tube", seed=21, scripted=False, commands=np.zeros((3, 14), dtype=np.float32),
               save=None, physics_trace=False, trace_forces=False, pace=False,
               report_ticks=True, save_final_state=path)
    result = benchmark.run(env, args)
    count = 1 if terminal else 3
    assert not result["tracing"] and reads == [(count, terminal)]
    assert result["wall_s"] == pytest.approx(.01 * count)
    assert result["tick_s"] == pytest.approx([.01] * count)
    with np.load(path, allow_pickle=False) as record:
        assert payload_hash(record) == result["final_state_sha256"]
        assert record["task"].item() == args.task and record["seed"].item() == args.seed
        assert record["ticks"].item() == count
        assert record["outcomes"].tolist() == [terminal, terminal, False]
        assert record["left.q"].tobytes() == np.array([-0., count], dtype=np.float32).tobytes()


def test_joint_update_reuses_only_stable_launches_and_refreshes_each_sample():
    from ehsbench.arena.realtime import _JointUpdate

    def array(pointer):
        return Obj(ptr=pointer, shape=(1, 9), strides=(36, 4), dtype="float32", device="cuda:0")

    calls, cleared, recorded = [], [], {}

    def launch(key, kernel, *, dim, inputs, outputs):
        # Model a recorded launch. Changing arguments alone will not
        # replace a stale command in the cache.
        args = kernel, dim, inputs[0].warp.ptr, inputs[1].ptr, np.float32(inputs[2]), outputs[0].ptr
        assert recorded.setdefault(key, args) == args
        calls.append(args)

    def clear(key):
        cleared.append(key)
        recorded.pop(key, None)

    data = Obj(_read_launch_cache=Obj(launch=launch, clear=clear),
               _sim_timestamp=0., _num_instances=1, _num_joints=9, _joint_acc_ta=object(),
               _joint_acc=Obj(timestamp=0., data=array(3)), _previous_joint_vel=array(2),
               joint_vel=Obj(warp=array(1)), update=lambda dt: pytest.fail("unexpected data update"))
    arm = Obj(data=data, update=lambda dt: pytest.fail("unexpected arm update"))
    update = _JointUpdate(arm, "velocity")
    dt = 1 / 30
    for _ in range(10):
        update.update(dt)
        assert data._joint_acc.timestamp == data._sim_timestamp
    assert len(cleared) == 1
    assert calls == [("velocity", (1, 9), 1, 2, np.float32(dt), 3)] * 10
    update.update(dt / 2)
    data.joint_vel.warp = array(4)
    update.update(dt / 2)
    data._previous_joint_vel.ptr = 5
    update.update(dt / 2)
    data._joint_acc.data = array(6)
    update.update(dt / 2)
    data._joint_acc.data.strides = (72, 4)
    update.update(dt / 2)
    # A reset may put the acceleration timestamp further back.
    data._joint_acc.timestamp = data._sim_timestamp - dt / 2
    update.update(dt / 2)
    assert cleared == [update.key] * 7
    assert calls[-1] == ("velocity", (1, 9), 4, 5, np.float32(dt), 6)


def test_joint_update_preserves_initialization_resets_and_replacements():
    from ehsbench.arena.realtime import _JointUpdate

    log = []
    data = Obj(_sim_timestamp=0., _joint_acc=Obj(timestamp=1.), _joint_acc_ta=None, update=log.append)
    arm = Obj(data=data, update=lambda dt: log.append(("arm", dt)))
    update = _JointUpdate(arm, object())
    update.update(.1)
    data._joint_acc_ta = object()
    update.update(.2)
    data._joint_acc.timestamp = 0.
    data.update = lambda dt: None
    update.update(.3)
    arm.update = lambda dt: log.append(("custom", dt))
    update.update(.4)
    arm.data = None
    update.update(.5)
    assert log == [("arm", .1), ("arm", .2), ("arm", .3), ("custom", .4), ("custom", .5)]
    assert data._sim_timestamp == data._joint_acc.timestamp == 0.


def test_deadline_breakdown_counts_each_late_command_once():
    from ehsbench.arena.benchmark import deadline_breakdown

    # The first two commands each consume more than a full period. The
    # third misses before adding any gap. The fourth catches up exactly.
    # The fifth could have met its deadline with an immediate start.
    work = [1.5, 1.25, .5, .75, .5]
    finish = [1.5, 2.75, 3.25, 4., 5.125]
    detail = deadline_breakdown(work, finish, 1.)
    assert detail == dict(work_over_period=2, carried_delay=1, delayed_start=1, max_start_gap_ms=625.,
                          work_only_peak_ms=750.)


def test_deadline_breakdown_excludes_idle_time_and_counts_exact_deadlines_as_on_time():
    from ehsbench.arena.benchmark import deadline_breakdown

    assert deadline_breakdown([.125, .5, .125], [.125, 1., 1.125], .5) == dict(
        work_over_period=0, carried_delay=0, delayed_start=0, max_start_gap_ms=0., work_only_peak_ms=0.)
    # Exactly enough time left after the previous finish. Only the added
    # start delay makes this second completion late.
    result = deadline_breakdown([1.5, .5], [1.5, 2.125], 1.)
    assert result["carried_delay"] == 0 and result["delayed_start"] == 1


@pytest.mark.parametrize("finish", [[1.], [1., float("nan")], [.5, 1.], [1.5, 1.75]])
def test_deadline_breakdown_rejects_missing_or_overlapping_commands(finish):
    from ehsbench.arena.benchmark import deadline_breakdown

    with pytest.raises(ValueError):
        deadline_breakdown([.5, .5], finish, 1.)


def test_deadline_breakdown_uses_actual_carry_for_nonbinary_period():
    from ehsbench.arena.benchmark import deadline_breakdown

    # At this index adding the period to a scheduled start rounds up,
    # even though the preceding command left time to spare.
    p = 1 / 60
    assert 30 * p + p > 31 * p
    finish = [(i + .5) * p for i in range(30)] + [31 * p + .0001]
    detail = deadline_breakdown([.5 * p] * 30 + [p], finish, p)
    assert detail["carried_delay"] == detail["work_over_period"] == 0
    assert detail["delayed_start"] == 1
