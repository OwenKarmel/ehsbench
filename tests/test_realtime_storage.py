from pathlib import Path

from tools.realtime.check_storage import storage_path


def test_distinguishes_snapshotter_and_classic_storage():
    root = Path("/data/docker")
    driver = [["driver-type", "io.containerd.snapshotter.v1"]]
    assert storage_path(root, driver, None)[0] == Path("/var/lib/containerd")
    assert storage_path(root, driver, "/data/images")[0] == Path("/data/images")
    assert storage_path(root, [["Backing Filesystem", "extfs"]], None)[0] == root
    assert storage_path(root, None, None)[0] == root
