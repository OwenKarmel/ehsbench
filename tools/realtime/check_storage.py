"""Report host storage for the Arena image and simulation caches without pulling an image."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

IMAGE = "isaaclab_arena:a72262a0f1"
# Docker .Size for bdb78ebdb406 on the development host. Shared layers,
# compression and extraction overhead all affect the actual space needed.
REFERENCE_SIZE = 59_153_017_939


def docker(*args):
    return subprocess.run(["docker", *args], check=True, capture_output=True, text=True).stdout.strip()


def storage_path(root, drivers, override):
    if override:
        return Path(override), "specified image store"
    if ["driver-type", "io.containerd.snapshotter.v1"] in (drivers or []):
        return Path("/var/lib/containerd"), "containerd default, verify custom paths with --image-store"
    return Path(root), "Docker root"


def space(label, directory):
    location = directory.expanduser().resolve()
    while not location.exists() and location != location.parent:
        location = location.parent
    free = shutil.disk_usage(location).free
    print(f"{label} {directory}  {free / 1e9:.1f} GB available on the filesystem containing {location}")
    return free


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-store", type=Path, help="Actual local path for a non-default image store")
    args = parser.parse_args()
    image = os.getenv("ARENA_IMAGE") or IMAGE
    cache = Path(os.getenv("EHSBENCH_HOST_CACHE") or Path(__file__).resolve().parents[2] / ".cache")
    space("Simulation caches", cache)
    endpoint = os.getenv("DOCKER_HOST") or docker("context", "inspect", "--format", "{{.Endpoints.docker.Host}}")
    if not endpoint.startswith("unix://"):
        raise RuntimeError("Use this check directly on the Docker host")
    details = docker("info", "--format", "{{json .DockerRootDir}}\n{{json .DriverStatus}}")
    root, drivers = map(json.loads, details.splitlines())
    directory, description = storage_path(root, drivers, args.image_store)
    if directory != Path(root):
        space("Docker root", Path(root))
    available = space(f"Image store ({description})", directory)
    installed = docker("image", "ls", "--no-trunc", "-q", image)
    if installed:
        size = int(docker("image", "inspect", "--format", "{{.Size}}", image))
        print(f"Found {image} ({size / 1e9:.1f} GB reported by Docker)")
        return 0
    print(f"Image {image} is absent")
    if image == IMAGE:
        print(f"The development image reports {REFERENCE_SIZE / 1e9:.1f} GB before considering shared layers.")
        if available < REFERENCE_SIZE:
            print("Low space for a fresh import. Check the image store before loading this image.")
    print("Allow room for temporary files, layers and snapshots. This check makes no storage changes.")
    return 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, subprocess.CalledProcessError, ValueError) as exc:
        print(f"Storage check failed. {exc}", file=sys.stderr)
        raise SystemExit(2)
