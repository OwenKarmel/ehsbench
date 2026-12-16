from types import SimpleNamespace

import pytest

from ehsbench.arena.control import _can_capture, prefill


@pytest.mark.parametrize("envs,left,expected", [(1, 0, [5]), (1, 2, []), (2, 0, [])])
def test_prefill_empty_pool_keeps_all_draws_for_next_reset(envs, left, expected):
    fills = []
    pool = SimpleNamespace(num_envs=envs, remaining=left, pool_size=5, _solve_and_store=fills.append)
    assert prefill(pool) == sum(expected)
    assert fills == expected
    assert prefill(None) == 0


def test_only_known_pose_controllers_are_eligible():
    def fake(name, module):
        return type(name, (), {"__module__": module})()

    assert not _can_capture(SimpleNamespace())
    term = fake("DifferentialInverseKinematicsAction", "isaaclab.envs.mdp.actions.task_space_actions")
    term._ik_controller = fake("DifferentialIKController", "isaaclab.controllers.differential_ik")
    cfg = SimpleNamespace(command_type="pose", ik_method="dls", ik_params={"lambda_val": 0.01},
                          joint_limit_avoidance_gain=0.0)
    term._ik_controller.cfg = cfg
    term._joint_ids = term._jacobi_joint_ids = [0, 1]
    term.device = "cuda:0"
    term.num_envs = 1
    assert _can_capture(term)
    for obj, field, value in ((cfg, "command_type", "position"), (cfg, "ik_method", "pinv"),
                               (cfg, "ik_params", {"lambda_val": 0}), (cfg, "joint_limit_avoidance_gain", 0.05),
                               (term, "num_envs", 4), (term, "device", "cpu"), (term, "_joint_ids", slice(None))):
        original = getattr(obj, field)
        setattr(obj, field, value)
        assert not _can_capture(term)
        setattr(obj, field, original)


def test_clock_reuses_arguments_and_keeps_timestamps_and_recompute_live():
    from ehsbench.arena.commands import SensorClock

    calls = []
    sensor = SimpleNamespace(update=lambda *a, **k: None, _is_initialized=True, _num_envs=1, _device="cuda:0",
                             _is_outdated=SimpleNamespace(ptr=10), _timestamp=SimpleNamespace(ptr=11),
                             _timestamp_last_update=SimpleNamespace(ptr=12), cfg=SimpleNamespace(update_period=0.0),
                             _data_dirty=False, _update_outdated_buffers=lambda **k: calls.append("compute"))

    def record(kernel, *, dim, inputs, device, record_cmd):
        assert record_cmd and dim == 1 and device == "cuda:0"
        calls.append(("record", inputs[1].ptr, inputs[-2:]))
        return SimpleNamespace(launch=lambda: calls.append("launch"))

    update = SensorClock(sensor, SimpleNamespace(launch=record), object())
    update(0.1)
    update(0.1, force_recompute=True)
    assert sensor._data_dirty
    sensor._timestamp = SimpleNamespace(ptr=13)
    update(0.2)
    sensor.cfg.update_period = 1.0
    update(0.2)
    sensor._is_initialized = False
    update(0.2)
    assert calls == [("record", 11, [0.1, 0.0]), "launch", "launch", "compute",
                     ("record", 13, [0.2, 0.0]), "launch", ("record", 13, [0.2, 1.0]), "launch"]


def test_position_commands_reuse_the_write_but_always_stage_new_targets():
    from ehsbench.arena.commands import PositionCommands

    class Array:
        def __init__(self, ptr):
            self.ptr, self.shape = ptr, (1,)

    class Tensor:
        dtype, is_cuda, shape, device = "float32", True, (1, 1), "cuda:0"
        ptr, data = 12, 0.5

        def is_contiguous(self):
            return True

        def data_ptr(self):
            return self.ptr

    calls = []
    envs, joints, buffer = Array(1), Array(2), Array(3)

    def record(kernel, *, dim, inputs, outputs, device, record_cmd):
        assert record_cmd and outputs == [buffer] and inputs[1:] == [envs, joints, False]
        calls.append(("record", inputs[0].ptr))
        return SimpleNamespace(launch=lambda: calls.append(("write", inputs[0].data)))

    control = SimpleNamespace(resolve_env_ids=lambda _: envs, resolve_joint_ids=lambda x: x,
                              assert_shape_and_dtype=lambda *a: None,
                              stage_user_command=lambda *a: calls.append(("stage", a[0])))
    collection = SimpleNamespace(_control=control, device="cuda:0", _joint_pos_target=buffer)
    target = SimpleNamespace(_collection=collection, _set_index=lambda *a: calls.append(("original", a[0])))
    wp = SimpleNamespace(array=Array, float32="float32", launch=record)
    command = PositionCommands(target, SimpleNamespace(Tensor=Tensor, float32="float32"), wp, lambda *args: None)
    value = Tensor()
    for value.ptr, value.data in ((12, 0.5), (12, 0.9), (14, -1.0)):
        command("position", buffer, value, None, joints, False)
    command("velocity", buffer, value, None, joints, False)
    assert calls == [("record", 12), ("write", 0.5), ("stage", "position"), ("write", 0.9),
                     ("stage", "position"), ("record", 14), ("write", -1.0), ("stage", "position"),
                     ("original", "velocity")]


def test_contact_clock_reads_every_substep_and_respects_history():
    from ehsbench.arena.commands import SensorClock

    log = []
    sensor = SimpleNamespace(update=None, _is_initialized=True, _num_envs=1, _device="cuda:0",
                             _is_outdated=SimpleNamespace(ptr=10), _timestamp=SimpleNamespace(ptr=11),
                             _timestamp_last_update=SimpleNamespace(ptr=12),
                             cfg=SimpleNamespace(update_period=0.25, history_length=0),
                             _fetch_physx_buffers=lambda include_pose: log.append(("physx", include_pose)))

    def refresh(force_recompute=False):
        if sensor._data_dirty:
            log.append(("refresh", force_recompute))
            sensor._data_dirty = False

    sensor._update_outdated_buffers = refresh
    command = SimpleNamespace(launch=lambda: log.append("clock"))
    update = SensorClock(sensor, SimpleNamespace(launch=lambda *a, **kw: command), None, contact=True)
    update(0.01)
    update(0.01)
    update(0.01, force_recompute=True)
    sensor.cfg.history_length = 2
    update(0.01)
    update(0.01, force_recompute=True)
    assert log == ["clock", ("physx", False), "clock", ("physx", False),
                   "clock", ("refresh", True), "clock", ("refresh", False), "clock", ("refresh", True)]


def test_on_demand_refresh_only_for_headless_physx_rtx(monkeypatch):
    from ehsbench.arena.control import _camera_refresh_on_demand

    monkeypatch.delenv("LIVESTREAM", raising=False)
    renderer = type("IsaacRtxRenderer", (), {"__module__": "isaaclab_physx.renderers.isaac_rtx_renderer"})()
    backend = type("PhysxSceneDataBackend", (), {"__module__": "isaaclab_physx.physics.physx_manager",
                                                 "_update_fabric": lambda self: None})()
    changes, settings = [], {}
    sim = SimpleNamespace(has_gui=False, _xr_enabled=False, has_offscreen_render=True, visualizers=[],
                          _pending_visualizers=[], _render_callbacks={"physx_headless_video_pump": object()},
                          get_setting=settings.get, set_setting=lambda *args: changes.append(args),
                          physics_manager=SimpleNamespace(get_scene_data_backend=lambda: backend))
    sensors = {"contact": object()}
    env = SimpleNamespace(sim=sim, scene=SimpleNamespace(sensors=sensors))
    assert not _camera_refresh_on_demand(env)
    sensors["camera"] = SimpleNamespace(_renderer=renderer)
    for key, value in (("has_gui", True), ("_xr_enabled", True), ("has_offscreen_render", False),
                       ("visualizers", [object()]), ("_pending_visualizers", [object()]),
                       ("_render_callbacks", {"recording": object()})):
        with monkeypatch.context() as override:
            override.setattr(sim, key, value)
            assert not _camera_refresh_on_demand(env)
    settings["/isaaclab/video/enabled"] = True
    assert not _camera_refresh_on_demand(env)
    settings.clear()
    sensors["extra"] = SimpleNamespace(_renderer=object())
    assert not _camera_refresh_on_demand(env)
    del sensors["extra"]
    assert not changes
    assert _camera_refresh_on_demand(env)
    assert changes == [("/physics/fabricUpdateTransformations", False)]
