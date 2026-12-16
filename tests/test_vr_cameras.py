"""VR camera calibration and scheduling, without a GPU, Kit, or ROS."""

import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from ehsbench import rig
from ehsbench.arena.realtime import StateReader
from ehsbench.vr_cameras import LatestFrames
from ehsbench.vr_render import OpaqueMeshes, camera_poses, projection, transforms


def test_frustum_culling_rejects_only_fully_hidden_boxes():
    from itertools import product

    # Compare the fast plane test against all eight transformed corners.
    # Exercise a rotated body, a camera inside a body, the near plane,
    # off-axis objects and the real C270 projection.
    rng = np.random.default_rng(12)
    bodies = transforms(rng.normal(size=(32, 7)))
    bodies[0] = np.eye(4)
    eyes = transforms(rng.normal(size=(4, 7)))
    eyes[0] = np.eye(4)
    vp = projection() @ np.linalg.inv(eyes)
    boxes = [(0, 0, 3, [-1] * 3, [1] * 3),
             (0, 3, 6, [-.1, -.1, -.0101], [.1, .1, -.009]),
             (0, 9, 9, [2, 0, -.2], [3, 1, .1])]
    for i, lower in enumerate(rng.uniform(-1, 1, (128, 3))):
        boxes.append((i % len(bodies), 18 + 3 * i, 3, lower, lower + rng.random(3) * .3))
    visible = OpaqueMeshes(boxes).select(bodies, vp)
    assert visible[0, :3].tolist() == [True, True, False]
    for i, (body, _, _, lower, upper) in enumerate(boxes):
        corners = np.array(list(product(*zip(lower, upper))))
        clip = vp @ bodies[body] @ np.column_stack((corners, np.ones(8))).T
        distances = np.concatenate([clip[:, 3:4] + sign * clip[:, :3] for sign in (-1, 1)], axis=1)
        expected = (distances.max(axis=2) >= -1e-4).all(axis=1)
        np.testing.assert_array_equal(visible[:, i], expected)


def test_opaque_draw_preserves_order_and_byte_offsets():
    calls = []

    def draw(mode, counts, kind, offsets, n):
        calls.append((mode, counts.tolist(), kind, [offsets[i] or 0 for i in range(n)]))

    gl = SimpleNamespace(glMultiDrawElements=draw, GL_TRIANGLES=4, GL_UNSIGNED_INT=5125)
    meshes = OpaqueMeshes([(0, first, count, [-1] * 3, [1] * 3) for first, count in [(0, 3), (3, 9), (12, 6)]])
    meshes.draw(gl, np.zeros(3, dtype=bool))
    meshes.draw(gl, np.array([True, False, True]))
    assert calls == [(4, [3, 6], 5125, [0, 48])]


def test_camera_layout_and_projection():
    origin = np.array([1.2, 2.8, -0.5])
    poses = {f"{arm}_arm/hand": [1.0, 3.1, 0, 0.5, 0.5, 0.5, 0.5] for arm in rig.ARMS}
    wrist = {"parent": "hand", "pos": [0.11, 0, 0], "quat_wxyz": [1, 0, 0, 0]}
    cameras = camera_poses(poses, wrist, origin, rig.CAMERAS)
    assert tuple(cameras) == rig.CAMERAS
    # A 120-degree rotation about (1,1,1) sends the offset along +Y.
    np.testing.assert_allclose(cameras["left_wrist"][:3, 3], [1.0, 3.21, 0])
    points = np.array([[0.27, 0.0, 0.0], [0.35, 0.12, 0.02], [0.29, -0.17, 0.08]])
    for cam in rig.FIXED_CAMERAS:
        vp = projection() @ np.linalg.inv(cameras[cam.name])
        clip = np.column_stack([points + origin, np.ones(len(points))]) @ vp.T
        uv = ((clip[:, :2] / clip[:, 3:]) * (1, -1) + 1) * rig.C270_RESOLUTION / 2
        np.testing.assert_allclose(uv, rig.project(cam, points), atol=1e-7)
    np.testing.assert_array_equal(transforms([0, 0, 0, 1, 0, 0, 0])[0], np.eye(4))


def wait_frame(worker):
    start = time.monotonic()
    while time.monotonic() - start < 2:
        if frames := worker.take():
            return frames
        time.sleep(0.001)
    pytest.fail("Did not receive camera frame")


def test_latest_only_and_reset_while_busy():
    busy, release = threading.Event(), threading.Event()
    used = []

    def render(snapshot):
        used.append(snapshot)
        busy.set()
        assert release.wait(timeout=2)
        return {"top": snapshot}

    worker = LatestFrames(render)
    try:
        worker.submit(1)
        assert busy.wait(timeout=2)
        worker.submit(2)
        worker.reset()
        worker.submit(3)
        worker.submit(4)
        assert worker.take() == {}
        release.set()
        assert wait_frame(worker) == {"top": 4}
        assert used == [1, 4]
        assert worker.take() == {}
        assert worker.completed == worker.published == 1
        assert worker.last_ready_ms + worker.last_wait_ms == pytest.approx(worker.last_age_ms)
    finally:
        release.set()
        worker.close()
    assert not worker._thread.is_alive()


def test_camera_error_reaches_follower():
    def render(_):
        raise OSError("no context")

    worker = LatestFrames(render)
    try:
        worker.submit(None)
        with pytest.raises(RuntimeError, match="no context"):
            wait_frame(worker)
    finally:
        worker.close()


def test_stage_transforms_share_one_state_snapshot():
    reader = StateReader.__new__(StateReader)
    reader.objects = ["vessel", "cap"]
    reader.sources, reader.buffers = [None] * 8, [None] * 8
    reader.last, reader.link_names = None, []
    arm = SimpleNamespace(body_names=["base", "wrist"], root_view=SimpleNamespace(get_link_transforms=object()))
    env = SimpleNamespace(scene=SimpleNamespace(articulations={"robot": arm}))
    reader.enable_stage_poses(env)
    reader.enable_stage_poses(env)
    assert len(reader.sources) == len(reader.buffers) == 9
    assert reader.stage_poses() is None
    reader.last = np.arange(36 + 2 * 13 + 2 * 7 + 8)
    poses = reader.stage_poses()
    np.testing.assert_array_equal(poses["cap"], np.arange(49, 56))
    np.testing.assert_array_equal(poses["robot/wrist"], np.arange(69, 76))


def test_match_render_device_by_pci_address_even_when_ordinals_differ(tmp_path):
    from ehsbench.egl_devices import _pci_addresses, select

    root = tmp_path / "0000:82:00.0"
    root.mkdir()
    (root / "information").write_text("Model: RTX\nGPU UUID:  GPU-aBc\nBus Location: 0000:82:00.0\n")
    assert _pci_addresses(tmp_path) == {"gpu-abc": "0000:82:00.0"}
    devices = [(0, "GPU-aBc", "0000:82:00.0"), (2, "GPU-cDe", "0000:41:00.0")]
    assert select("0000:41:00.0", devices) == 2
    assert select("GPU-ABC", devices) == 0
    assert select("1", devices) == 1
    for ambiguous in ("", "-1", "GPU-not-found"):
        with pytest.raises(ValueError):
            select(ambiguous, devices)


def test_egl_verifies_the_active_display_on_identical_cards(monkeypatch):
    from ehsbench import egl_devices as egl

    monkeypatch.setattr(egl, "devices", lambda: [(2, "GPU-A", "0000:41:00.0"), (0, "GPU-B", "0000:82:00.0")])
    monkeypatch.setenv("EHSBENCH_RENDER_GPU", "0000:82:00.0")
    monkeypatch.delenv("MUJOCO_EGL_DEVICE_ID", raising=False)
    requested = egl.configure()
    monkeypatch.setattr(egl, "_current_index", lambda: 0)
    assert egl.display_device(requested) == " (active EGL 0, 0000:82:00.0)"
    monkeypatch.setattr(egl, "_current_index", lambda: 2)
    with pytest.raises(RuntimeError, match="opened on EGL 2, requested EGL 0"):
        egl.display_device(requested)
    monkeypatch.setattr(egl, "_current_index", lambda: None)
    assert "unverified" in egl.display_device(requested)


def test_vr_preflight_checks_masked_cuda_and_the_actual_egl_context(monkeypatch):
    import sys
    from ehsbench import egl_devices as egl

    first, second = "0000:41:00.0", "0000:82:00.0"
    monkeypatch.setattr(egl, "os", SimpleNamespace(environ={}))
    monkeypatch.setattr(egl, "_pci_addresses", lambda: {"gpu-a": first, "gpu-b": second})
    monkeypatch.setattr(egl, "devices", lambda: [(2, "GPU-A", first), (0, "GPU-B", second)])
    calls = []

    def context(width, height):
        assert egl.os.environ["MUJOCO_EGL_DEVICE_ID"] == "0"
        return SimpleNamespace(make_current=lambda: calls.append("current"), free=lambda: calls.append("free"))

    monkeypatch.setitem(sys.modules, "mujoco.egl", SimpleNamespace(GLContext=context))
    with pytest.raises(RuntimeError, match="CUDA device 0"):
        egl.verify_pair("GPU-B", first, second)
    with pytest.raises(RuntimeError, match="No NVIDIA GPU"):
        egl.verify_pair("GPU-A", first, "0000:04:00.0")
    assert not calls
    monkeypatch.setattr(egl, "_current_index", lambda: 0)
    assert second in egl.verify_pair("A", first, second)
    for actual in (2, None):
        monkeypatch.setattr(egl, "_current_index", lambda: actual)
        with pytest.raises(RuntimeError, match="Current EGL display"):
            egl.verify_pair("GPU-A", first, second)
    assert calls == ["current", "free"] * 3


@pytest.mark.parametrize("realtime, batch_capable", [(False, True), (True, True), (True, False)])
def test_native_snapshots_survive_sensor_reuse(realtime, batch_capable):
    torch = pytest.importorskip("torch")
    from ehsbench.arena.env import EHSBenchEnv

    events = []

    class Camera:
        cfg = SimpleNamespace(update_period=0)
        supports_batch_update = batch_capable

        def __init__(self, value):
            self.data = SimpleNamespace(output={"rgb": torch.full((1, 2, 4, 4), value, dtype=torch.uint8)})

        @staticmethod
        def update_batch(sensors, dt):
            assert dt == 0 and len(sensors) == 2
            events.append("batch")

        def update(self, dt, force_recompute):
            assert dt == 0 and force_recompute
            events.append("single")

    sensors = {"top_camera": Camera(4), "side_camera": Camera(9)}
    sim = SimpleNamespace(render=lambda: None, set_setting=lambda *a: None)
    env = SimpleNamespace(env=SimpleNamespace(unwrapped=SimpleNamespace(sim=sim)),
                          scene=SimpleNamespace(sensors=sensors), cameras_on=True,
                          realtime=object() if realtime else None)
    before = EHSBenchEnv.images(env, ("side", "top"))
    assert events == (["batch"] if realtime and batch_capable else ["single", "single"])
    for camera in sensors.values():
        camera.data.output["rgb"].zero_()
    assert list(before) == ["side", "top"]
    assert before["top"].shape == (2, 4, 3)
    assert (before["top"] == 4).all() and (before["side"] == 9).all()


def test_camera_subprocess_owns_pipe_and_does_not_preload_solver(monkeypatch):
    import sys

    from ehsbench.vr_cameras import _CameraProcess, _environment

    child = """
import os, sys
from multiprocessing.connection import Connection
assert not os.environ.get("LD_PRELOAD")
assert not os.environ.get("EHSBENCH_REALTIME")
with Connection(int(sys.argv.pop())) as conn:
    conn.send((True, conn.recv()))
    conn.send((True, {"top": conn.recv()}))
    conn.recv()
    conn.send((False, "render failed"))
"""
    monkeypatch.setenv("LD_PRELOAD", "/example/solver.so")
    monkeypatch.setenv("EHSBENCH_REALTIME", "1")
    worker = _CameraProcess([sys.executable, "-c", child], _environment(), "test")
    try:
        assert worker.device == "test"
        worker.submit(b"frame")
        assert wait_frame(worker) == {"top": b"frame"}
        worker.submit(None)
        with pytest.raises(RuntimeError, match="render failed"):
            wait_frame(worker)
    finally:
        worker.close()
    assert worker._process.returncode == 0 and not worker._thread.is_alive()


@pytest.mark.parametrize("pci", [None, "0000:82:00.0"])
def test_rtx_stage_and_device_selection(monkeypatch, pci):
    import os
    from pathlib import Path

    from ehsbench import egl_devices
    from ehsbench.vr_cameras import RtxCameras, _CameraProcess

    addresses = {"gpu-abcd": "0000:82:00.0", "gpu-ef45": "0000:41:00.0"}
    monkeypatch.setattr(egl_devices, "_pci_addresses", lambda: addresses)

    def launch(self, command, env, inputs, timeout):
        device, expected, scene, paths, wrist, origin, cameras, quality, poses, tiled = inputs
        assert expected == ("GPU-abcd" if pci else None)
        assert device == 1 and env["CUDA_VISIBLE_DEVICES"] == (expected or "1")
        assert command[-1] == "ehsbench.vr_rtx"
        assert env["LD_PRELOAD"].endswith("/kit/libcarb.so")
        assert Path(scene).read_text() == "stage"
        assert paths == {"link": "/arm/link"} and poses == {"link": (1, 2, 3)}
        assert cameras == ("side", "top") and quality == 85 and tiled
        self.scene = Path(scene)

    monkeypatch.setattr(_CameraProcess, "__init__", launch)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    layer = SimpleNamespace(Export=lambda path: Path(path).write_text("stage"))
    sim = SimpleNamespace(stage=SimpleNamespace(Flatten=lambda: layer))
    inner = SimpleNamespace(unwrapped=SimpleNamespace(sim=sim))
    env = SimpleNamespace(env=inner, drives={"cameras": {"wrist": {}}}, origin=(0, 0, 0))
    stage = SimpleNamespace(body_paths={"link": "/arm/link"}, env=env, poses=lambda: {"link": (1, 2, 3)})
    with pytest.raises(ValueError, match="numeric"):
        RtxCameras(stage, ("top",), 85, "0000:82:00.0")
    with pytest.raises(ValueError, match="Available PCI addresses"):
        RtxCameras(stage, ("top",), 85, "1", cuda_pci="0000:24:00.0")
    worker = RtxCameras(stage, ("side", "top"), 85, "1", tiled=True, cuda_pci=pci)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    assert not worker.scene.exists()


def test_requested_rtx_readback_rejects_a_different_or_unidentified_gpu():
    from ehsbench.vr_rtx import readback_device

    device = SimpleNamespace(uuid="GPU-ABCD", pci_bus_id="00000000:82:00")
    assert readback_device(device, "GPU-abcd") == "00000000:82:00"
    assert readback_device(None, None) == "unverified"
    for other in (None, SimpleNamespace(uuid="GPU-ef45", pci_bus_id="00000000:41:00")):
        with pytest.raises(RuntimeError, match="RTX CUDA readback"):
            readback_device(other, "GPU-abcd")


@pytest.mark.parametrize("count,rows,columns", [(1, 1, 1), (2, 1, 2), (3, 2, 2), (4, 2, 2)])
def test_rtx_tiles_are_full_resolution_row_major_views(count, rows, columns):
    from ehsbench.vr_rtx import camera_tiles

    names = ("right_wrist", "top", "side", "left_wrist")[:count]
    rgba = np.arange(rows * 48 * columns * 64 * 4, dtype=np.int32).reshape(rows * 48, columns * 64, 4)
    tiles = camera_tiles(rgba, names, (64, 48))
    assert tuple(tiles) == names
    for i, name in enumerate(names):
        x, y = i % columns * 64, i // columns * 48
        np.testing.assert_array_equal(tiles[name], rgba[y:y + 48, x:x + 64])
        assert np.shares_memory(tiles[name], rgba)
    with pytest.raises(ValueError):
        camera_tiles(rgba, names, (32, 48))


def test_live_policy_comparison_and_frame_check(tmp_path):
    from ehsbench.arena.benchmark_vr import check_actions, check_images
    from ehsbench.vr_cameras import encode

    commands = np.zeros((3, 14))
    path = tmp_path / "commands.npz"
    np.savez(path, task="lift_tube", seed=0, actions=commands)
    check_actions(path, "lift_tube", 0, commands)
    with pytest.raises(ValueError, match="seed"):
        check_actions(path, "lift_tube", 1, commands)
    with pytest.raises(ValueError, match="shape"):
        check_actions(path, "lift_tube", 0, commands[1:])
    commands[-1, 5] = 1e-14
    with pytest.raises(ValueError, match="tick 2 channel 5"):
        check_actions(path, "lift_tube", 0, commands)

    pytest.importorskip("PIL")
    blank = np.zeros((480, 640, 3), np.uint8)
    image = blank.copy()
    image[80:190] = 255
    first = encode({"top": image}, 80)
    last = encode({"top": image[::-1]}, 80)
    assert check_images([first, first, last]) == {"top": 1}
    with pytest.raises(ValueError, match="frame 1"):
        check_images([first, encode({"top": blank}, 80), last])
    with pytest.raises(ValueError, match="Incomplete"):
        check_images([first, {}])


def test_full_rate_camera_follows_early_and_late_control_ticks():
    from ehsbench.vr_follower import camera_deadline

    dt = 1 / 30
    due = 0
    for i in range(300):
        now = 40 + i * dt + (-1)**i * .003
        due = camera_deadline(now, due, dt, dt)
        assert due == now + dt


def test_lower_rate_camera_keeps_its_phase_without_bursting():
    from ehsbench.vr_follower import camera_deadline

    due = submits = 0
    for i in range(300):
        next_due = camera_deadline(50 + i / 30, due, .125, 1/30)
        if next_due is not None:
            due = next_due
            submits += 1
    assert submits == 80
    due = camera_deadline(100, due, .125, 1/30)
    assert due == 100.125
    assert camera_deadline(100.03, due, .125, 1/30) is None


def test_jpeg_delays_require_unambiguous_payloads_and_a_shared_clock():
    from ehsbench.arena.timing import jpeg_delays

    sent = [(1_000_000, b"moving"), (500, b"static"), (600, b"static"), (700, b"duplicate")]
    received = [(740, b"static"), (800, b"duplicate"), (810, b"duplicate"), (850, b"lost"),
                (2_500_000, b"moving")]
    assert jpeg_delays(sent, received) == dict(matched=1, excluded=4, median_ms=1.5, p95_ms=1.5, max_ms=1.5)
    assert jpeg_delays(sent, received[:-1]) == dict(matched=0, excluded=4)
    with pytest.raises(ValueError, match="clock"):
        jpeg_delays(sent, [(10, b"moving")])


def test_camera_rate_covers_the_full_ros_episode_even_when_the_client_joins_late():
    from ehsbench.arena.timing import ros_camera_rates

    # 390 joint states exactly span 13 seconds of 30 Hz control, even if
    # the remote page only saw the last 11 seconds of a running demo.
    window, rates = ros_camera_rates({"top": 104, "side": 52}, 390, 30)
    assert window == 13 and rates == {"top": 8, "side": 4}
    assert ros_camera_rates({"top": 104}, 390, 15) == (26, {"top": 4})
    with pytest.raises(ValueError):
        ros_camera_rates({}, 1, 0)


def test_camera_sink_is_immediate_nonblocking_and_latest_only():
    busy, release, submitted = (threading.Event() for _ in range(3))
    results = []

    def sink(frames, sequence, captured_ns, ready_ns):
        assert threading.current_thread() is worker._thread
        results.append((frames["top"], sequence, captured_ns, ready_ns))
        busy.set()
        assert release.wait(timeout=2)

    worker = LatestFrames(lambda value: {"top": value})
    worker.set_sink(sink)
    before = time.time_ns()
    try:
        worker.submit(1)
        # No subsequent control tick or poll is needed for delivery.
        assert busy.wait(timeout=2)

        def produce():
            for i in range(2, 101):
                worker.submit(i)
            submitted.set()

        thread = threading.Thread(target=produce)
        thread.start()
        assert submitted.wait(timeout=1)
        thread.join()
        assert worker.take() == {}
        release.set()
        worker.drain()
        assert worker.submitted == 100
        assert worker.completed == worker.published == 2
        assert [(frame, seq) for frame, seq, *_ in results] == [(1, 1), (100, 100)]
        assert all(before <= capture <= ready <= time.time_ns() for _, _, capture, ready in results)
        assert worker.take() == {}
    finally:
        release.set()
        worker.close()


def test_sink_invalidates_inflight_render_on_reset():
    busy, release = threading.Event(), threading.Event()
    received = []

    def render(snapshot):
        busy.set()
        assert release.wait(timeout=2)
        return {"top": snapshot}

    worker = LatestFrames(render)
    worker.set_sink(lambda frames, seq, *_: received.append((frames, seq)))
    try:
        worker.submit(1)
        assert busy.wait(timeout=2)
        worker.reset()
        worker.submit(2, sequence=10)
        release.set()
        worker.drain()
        assert received == [({"top": 2}, 10)]
    finally:
        release.set()
        worker.close()


def test_sink_error_reaches_control_and_drain():
    def fail(*_):
        raise ValueError("sink failed")

    worker = LatestFrames(lambda snapshot: snapshot)
    worker.set_sink(fail)
    try:
        worker.submit({})
        with pytest.raises(RuntimeError, match="sink failed"):
            worker.drain()
        with pytest.raises(RuntimeError, match="sink failed"):
            worker.take()
    finally:
        worker.close()
