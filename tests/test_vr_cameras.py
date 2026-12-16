"""VR camera calibration and scheduling, without a GPU, Kit, or ROS."""

import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from ehsbench import rig
from ehsbench.arena.realtime import StateReader
from ehsbench.vr_cameras import LatestFrames
from ehsbench.vr_render import camera_poses, projection, transforms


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
