"""Bounded, latest-frame delivery for the VR operator cameras."""

from __future__ import annotations

from multiprocessing.connection import Connection
import os
from pathlib import Path
import sys
import traceback

from isaac_camera_streams import stream
from isaac_camera_streams.stream import CameraEncoder, CameraProcess as _CameraProcess, LatestFrames, encode


class JpegBudget(stream.JpegBudget):
    def __init__(self, ceiling, target_bytes):
        super().__init__(ceiling, target_bytes, alternatives=("top", "side"))


def _environment():
    env = os.environ.copy()
    # A renderer must never inherit the physics process's CUDA launch hooks.
    env.pop("EHSBENCH_REALTIME", None)
    env.pop("LD_PRELOAD", None)
    root = Path(__file__).resolve().parents[1]
    env["PYTHONPATH"] = os.pathsep.join((str(root), str(root / ".cache/vr-python"),
                                        str(Path(stream.__file__).resolve().parents[1])))
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    return env


class StageCameras(_CameraProcess):
    """A separate interpreter keeps the GL context and graphics imports out of Kit."""

    def __init__(self, stage, cameras, quality, device=None):
        env = _environment()
        env.update(PYOPENGL_PLATFORM="egl", MUJOCO_GL="egl")
        if device is not None:
            env["EHSBENCH_RENDER_GPU"] = str(device)
        args = (stage.meshes, stage.camera_geoms, stage.bodies, stage.env.drives["cameras"]["wrist"],
                stage.env.origin, tuple(cameras), quality)
        super().__init__([sys.executable, "-m", "ehsbench.vr_cameras"], env, (args, stage.poses()))


class RtxCameras(_CameraProcess):
    """Send complete pose snapshots to an independent, stopped Kit stage."""

    def __init__(self, stage, cameras, quality, device=None, *, tiled=False, cuda_pci=None):
        from tempfile import TemporaryDirectory

        from .egl_devices import cuda_uuid_at

        gpu = str(device) if device is not None else os.getenv("CUDA_VISIBLE_DEVICES", "0")
        if not gpu.isdecimal():
            raise ValueError("Specify the numeric Kit GPU index with --render-device for isaac-worker")
        # Vulkan and CUDA can enumerate identical cards in different orders.
        # This visibility mask applies only to the new process.
        readback = cuda_uuid_at(cuda_pci) if cuda_pci is not None else None
        env = _environment()
        isaac = Path(env.get("ISAAC_PATH", "/isaac-sim"))
        env.update(ISAAC_PATH=str(isaac), CARB_APP_PATH=str(isaac / "kit"), EXP_PATH=str(isaac / "apps"),
                   LD_PRELOAD=str(isaac / "kit/libcarb.so"), CUDA_VISIBLE_DEVICES=readback or gpu)
        # Use exec so the worker has one PID and a closed pipe removes the
        # last reference to it. The pinned image supplies this environment.
        command = ["bash", "-c", 'source "$ISAAC_PATH/setup_python_env.sh" && exec "$@"',
                   "rtx", sys.executable, "-m", "ehsbench.vr_rtx"]
        with TemporaryDirectory(prefix="ehsbench-rtx-") as directory:
            file = str(Path(directory) / "scene.usdc")
            if not stage.env.env.unwrapped.sim.stage.Flatten().Export(file):
                raise RuntimeError("Could not export the camera stage")
            inputs = (int(gpu), readback, file, stage.body_paths, stage.env.drives["cameras"]["wrist"],
                      stage.env.origin, tuple(cameras), quality, stage.poses(), tiled)
            super().__init__(command, env, inputs, timeout=300)


def _serve(conn: Connection):
    renderer = None
    try:
        from .egl_devices import configure, display_device
        from .vr_render import StageRenderer

        selected = configure()
        args, initial = conn.recv()
        renderer = StageRenderer(*args)
        selected = display_device(selected)
        renderer.draw(initial)  # Finish shader compilation before the first episode.
        conn.send((True, renderer.device + selected))
        while True:
            conn.send((True, renderer.draw(conn.recv())))
    except (EOFError, BrokenPipeError):
        pass
    except Exception:
        conn.send((False, traceback.format_exc()))
    finally:
        if renderer is not None:
            renderer.close()


if __name__ == "__main__":
    with Connection(int(sys.argv[1])) as connection:
        _serve(connection)
