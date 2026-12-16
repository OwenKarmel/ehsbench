import io
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from ehsbench.vr_follower import encode_frames


def test_standalone_jpeg(monkeypatch):
    monkeypatch.setitem(sys.modules, "isaac_camera_streams", None)
    monkeypatch.delitem(sys.modules, "isaac_camera_streams.stream", raising=False)
    rgb = np.zeros((4, 8, 3), dtype=np.uint8)
    frames = encode_frames({"top": rgb[:, ::-1]}, 75)
    with Image.open(io.BytesIO(frames["top"])) as image:
        assert image.format == "JPEG" and image.size == (8, 4)


def test_shared_jpeg(monkeypatch):
    codec = SimpleNamespace(encode=lambda images, quality: (images, quality))
    monkeypatch.setitem(sys.modules, "isaac_camera_streams", SimpleNamespace(stream=codec))
    assert encode_frames({"top": 1}, 75) == ({"top": 1}, 75)


@pytest.mark.parametrize("mode", [None, "stock", "accelerated"])
def test_follower_launch(tmp_path, monkeypatch, mode):
    # Stop before the leader starts and inspect the follower's actual argv.
    for path in ("tools/isaacsim_ros2_env.sh", ".venv/bin/python"):
        file = tmp_path / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.touch()
    file.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\nexit 1\n')
    file.chmod(0o755)
    log = tmp_path / "log"
    monkeypatch.delenv("EHSBENCH_PHYSX", raising=False)
    if mode:
        monkeypatch.setenv("EHSBENCH_PHYSX", mode)
    script = Path(__file__).parents[1] / "tools/launch_vr.sh"
    result = subprocess.run(["bash", str(script)], env=dict(os.environ, VRLB=str(tmp_path),
                            ARENA=str(tmp_path), LOG=str(log)), timeout=10)
    assert result.returncode == 1
    args = log.read_text().splitlines()
    prefix = ["-m", "isaac_sim_accelerator", "--lab"] if mode == "accelerated" else []
    assert args[:len(prefix) + 2] == [*prefix, "-m", "ehsbench.vr_follower"]
