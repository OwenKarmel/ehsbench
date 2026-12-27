"""The repeated force probe may read existing views, but must never advance the scene."""
from contextlib import contextmanager
from types import SimpleNamespace
import sys

import numpy as np
import pytest

from tools.realtime import repeat_force_views as probe


class Scene:
    def __init__(self, *, advance=False, replace=False):
        self.initial = self.clock = 120
        self.advance = advance
        self.replace = replace
        self.steps = []
        self.calls = {}
        self.unwrapped = self
        self.env = self
        self.sim = self
        self.realtime = None
        self.contact_audit = True

    def get_physics_step_count(self):
        return self.clock

    def sample(self):
        self.steps.append(self.clock)

    def force_trace_fields(self, env):
        assert env is self
        import torch

        def sensor(key, width):
            self.calls[key] = 0
            tensor = torch.zeros((1, width, 3) if width else (1, 3), dtype=torch.float32)

            def read():
                nonlocal tensor
                self.calls[key] += 1
                if self.advance:
                    self.clock += 1
                if self.replace:
                    tensor = tensor.clone()
                tensor.fill_(self.calls[key])
                return SimpleNamespace(ptr=tensor.data_ptr(), tensor=tensor)
            return read

        fields = {}
        for body, width in (("cross_gripper_left", 9), ("left_contact_fixed", 2)):
            for name in ("normal", "friction", "pair_normal", "pair_friction"):
                key = f"physics.{body}.{name}"
                fields[key] = sensor(key, width if name.startswith("pair_") else 0)
        return fields

    @contextmanager
    def physics_trace(self, env, enabled, *, forces, after_step):
        assert env is self and enabled and forces
        self.hook = after_step
        yield self.steps

    def fetch(self):
        self.clock += 1
        self.hook()


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "warp", SimpleNamespace(to_torch=lambda x: x.tensor))
    return SimpleNamespace(first_sample=1, stop_sample=3, reads=4, expect_accelerated=False, full_frame=False,
                           readbacks=tmp_path / "readings.npz")


@pytest.mark.parametrize("replace", (True, False))
def test_sample_without_stepping(config, replace):
    scene = Scene(replace=replace)
    with probe.observe(scene, config)(scene, True, forces=True, after_step=scene.sample) as observed:
        for _ in range(4):
            scene.fetch()
    assert observed == [121, 122, 123, 124]
    assert set(scene.calls.values()) == {8}
    with np.load(config.readbacks, allow_pickle=False) as data:
        assert data["initial"].item() == scene.initial
        np.testing.assert_array_equal(data["clock"], [[1, 122, 122], [2, 123, 123]])
        for key in scene.calls:
            sample = data[key]
            assert sample.shape[:2] == (2, 4)
            assert sample.shape[-1] == 3
            for i, row in enumerate(sample.reshape(8, -1), start=1):
                assert np.all(row == i)


def test_moving_physics_clock(config):
    scene = Scene(advance=True)
    with pytest.raises(RuntimeError, match="advanced between"):
        with probe.observe(scene, config)(scene, True, forces=True):
            scene.fetch()
            scene.fetch()
    assert not config.readbacks.exists()


def test_missed_step(config):
    scene = Scene()
    with pytest.raises(RuntimeError, match="Unexpected physics clock"):
        with probe.observe(scene, config)(scene, True, forces=True):
            scene.fetch()
            scene.clock += 1
            scene.fetch()
    assert not config.readbacks.exists()


def test_partial_interval(config):
    scene = Scene()
    with pytest.raises(RuntimeError, match="incomplete"):
        with probe.observe(scene, config)(scene, True, forces=True):
            scene.fetch()
            scene.fetch()
    assert not config.readbacks.exists()


@pytest.mark.parametrize("mode", ("accelerated", "no-contacts", "no-forces", "disabled"))
def test_requires_requested_instrumentation(config, mode):
    scene = Scene()
    scene.realtime = object() if mode == "accelerated" else None
    scene.contact_audit = mode != "no-contacts"
    with pytest.raises(ValueError, match="backend" if mode == "accelerated" else "full contact"):
        with probe.observe(scene, config)(scene, mode != "disabled", forces=mode != "no-forces"):
            raise AssertionError


@pytest.mark.parametrize("enabled", (False, True))
def test_request_accelerated_probe(config, enabled):
    scene = Scene()
    config.expect_accelerated = True
    if not enabled:
        with pytest.raises(ValueError, match="backend"):
            with probe.observe(scene, config)(scene, True, forces=True):
                raise AssertionError
        return
    scene.realtime = object()
    with probe.observe(scene, config)(scene, True, forces=True, after_step=scene.sample):
        for _ in range(config.stop_sample):
            scene.fetch()
    assert scene.steps == [121, 122, 123]
    with np.load(config.readbacks) as z:
        assert z["clock"].tolist() == [[1, 122, 122], [2, 123, 123]]


@pytest.mark.parametrize("full", (False, True))
def test_extra_views(config, full):
    import torch

    scene = Scene()
    scene.arms = {}
    scene._objects = lambda: []
    config.full_frame = full
    calls = []
    ordinary = scene.force_trace_fields

    def readers(env):
        def extra():
            calls.append(scene.clock)
            tensor = torch.ones(6)
            return SimpleNamespace(ptr=tensor.data_ptr(), tensor=tensor)

        return {"extra": extra, **ordinary(env)}

    scene.force_trace_fields = readers
    with probe.observe(scene, config)(scene, True, forces=True):
        for _ in range(config.stop_sample):
            scene.fetch()
    assert calls == ([122] * 4 + [123] * 4 if full else [])
    with np.load(config.readbacks) as z:
        assert "extra" not in z
        key = "physics.left_contact_fixed.normal"
        assert z[key].shape == (2, 4, 1, 3)
        assert z[key][:, :, 0, 0].tolist() == [[1., 2., 3., 4.], [5., 6., 7., 8.]]


@pytest.mark.parametrize("options", [
    ["--save", "readings"],
    ["--save", "trace.npz", "--save-contact-stats", "readings.npz"],
    ["--save", "trace.npz", "--save-final-state", "readings.npz"],
])
def test_reject_aliased_readbacks(monkeypatch, tmp_path, capsys, options):
    from ehsbench.arena import benchmark

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["probe", "--first-sample", "0", "--stop-sample", "4",
                                     "--reads", "2", "--readbacks", "readings.npz", *options])
    monkeypatch.setattr(benchmark, "main", lambda: pytest.fail("Launched the simulator"))
    with pytest.raises(SystemExit) as exc:
        probe.main()
    assert exc.value.code == 2 and "separate file" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_repeated_strided_forces_refresh(config):
    import torch

    scene = Scene()
    original = scene.force_trace_fields
    name = "physics.left_contact_fixed.pair_normal"
    storage = torch.zeros((1, 3, 2)).transpose(1, 2)

    def read():
        storage.add_(1.)
        return SimpleNamespace(ptr=storage.data_ptr(), tensor=storage, shape=storage.shape, strides=storage.stride())

    scene.force_trace_fields = lambda env: {**original(env), name: read}
    with probe.observe(scene, config)(scene, True, forces=True):
        for _ in range(config.stop_sample):
            scene.fetch()
    with np.load(config.readbacks, allow_pickle=False) as z:
        np.testing.assert_array_equal(z[name][:, :, 0, 0, 0], [[1., 2., 3., 4.], [5., 6., 7., 8.]])
