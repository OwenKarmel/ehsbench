"""Bounded, latest-frame delivery for the VR operator cameras."""

from __future__ import annotations

import io
from multiprocessing import Pipe
from multiprocessing.connection import Connection
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import traceback


class JpegBudget:
    """Adjust the next set to fit a target JPEG payload, without re-encoding.

    The leader switches between the two fixed views independently. Count
    the larger one plus both wrists so either selection fits. All images in
    a set use the same quality. There is no frame queue or timing feedback.
    """

    def __init__(self, ceiling, target_bytes):
        self.quality = self.ceiling = ceiling
        self.floor = min(ceiling, 40)
        self.target_bytes = max(1, target_bytes)

    def __int__(self):
        return self.quality

    def observe(self, frames):
        external = max(len(frames.get("top", b"")), len(frames.get("side", b"")))
        size = external + sum(len(v) for k, v in frames.items() if k not in ("top", "side"))
        # Reduce quality quickly on a change in scene complexity. Leave
        # a deadband and recover gently to avoid flicker at steady load.
        ratio = size / self.target_bytes
        if ratio > 1.025:
            delta = max(1, round(40 * min(ratio - 1, .4)))
            self.quality = max(self.floor, self.quality - delta)
        elif ratio < .93:
            self.quality = min(self.ceiling, self.quality + 1)
        return frames


def encode(images, quality):
    from PIL import Image

    frames = {}
    for name, image in images.items():
        buffer = io.BytesIO()
        Image.fromarray(image).save(buffer, format="JPEG", quality=int(quality),
                                    optimize=isinstance(quality, JpegBudget))
        frames[name] = buffer.getvalue()
    return quality.observe(frames) if isinstance(quality, JpegBudget) else frames


class CameraEncoder:
    """Encode one set synchronously within an independent rendering process.

    CPU workers compress tiles concurrently. The caller can reuse its
    readback buffer as soon as this returns. No sets are queued here.
    """

    def __init__(self, quality, *, workers=2):
        from concurrent.futures import ThreadPoolExecutor

        self.quality = quality
        self._pool = None
        try:
            import cv2
        except ImportError:
            return  # standalone Arena without the optional VR wheels
        self._cv = cv2
        cv2.setNumThreads(1)  # only in the dedicated graphics process
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="jpeg")

    def _one(self, image, bgra):
        cv = self._cv
        if not bgra:
            image = cv.cvtColor(image, cv.COLOR_RGBA2BGR)
        options = [cv.IMWRITE_JPEG_QUALITY, int(self.quality)]
        if isinstance(self.quality, JpegBudget):
            # Optimizing Huffman tables costs a second scan, but leaves
            # more room for detail when the JPEG payload is constrained.
            options += [cv.IMWRITE_JPEG_OPTIMIZE, 1]
        ok, data = cv.imencode(".jpg", image, options)
        if not ok:
            raise RuntimeError("JPEG encoding failed")
        return data.tobytes()

    def __call__(self, images, *, bgra=False):
        if self._pool is None:
            rgb = {name: array[..., 2::-1] if bgra else array[..., :3] for name, array in images.items()}
            return encode(rgb, self.quality)
        pending = {name: self._pool.submit(self._one, image, bgra) for name, image in images.items()}
        frames = {name: job.result() for name, job in pending.items()}
        return self.quality.observe(frames) if isinstance(self.quality, JpegBudget) else frames

    def close(self):
        if self._pool is not None:
            self._pool.shutdown()
            self._pool = None


class LatestFrames:
    """One render in flight, one replaceable request and one optional poll result.

    A registered sink runs immediately on completion, off the simulation thread.
    Only reset and close synchronize with the sink. Neither a slow render nor a
    slow consumer can create a backlog or hold the snapshot producer's lock.
    """

    def __init__(self, render):
        self._render = render
        self._cv = threading.Condition()
        self._delivery = threading.Lock()
        self._generation = 0
        self._request = self._result = self._error = self._sink = None
        self._stopping = self._active = False
        self.submitted = self.completed = self.published = 0
        self.max_age_ms = self.last_age_ms = 0.0
        self.last_ready_ms = self.last_wait_ms = 0.0
        self._thread = threading.Thread(target=self._work, name="vr-cameras", daemon=True)
        self._thread.start()

    def set_sink(self, sink):
        """Register before submitting. Sink receives JPEGs, sequence, capture and ready times (Unix ns)."""
        with self._delivery:
            self._sink = sink

    def reset(self):
        with self._delivery, self._cv:
            self._generation += 1
            self._request = self._result = None

    def submit(self, snapshot, *, captured_at=None, sequence=None):
        # Ownership of the snapshot transfers to the worker here. Include the
        # pose readback (or native rendering) in capture-to-display measurements.
        now = time.perf_counter()
        start = now if captured_at is None else captured_at
        captured_ns = time.time_ns() - round((now - start) * 1e9)
        with self._cv:
            self.submitted += 1
            if sequence is None:
                sequence = self.submitted
            self._request = (self._generation, start, captured_ns, sequence, snapshot)
            self._cv.notify_all()

    def _check(self):
        if self._error is not None:
            raise RuntimeError(f"VR camera worker failed: {self._error}") from self._error

    def _record(self, start, ready):
        now = time.perf_counter()
        self.last_ready_ms = (ready - start) * 1000
        self.last_wait_ms = (now - ready) * 1000
        self.last_age_ms = (now - start) * 1000
        self.max_age_ms = max(self.max_age_ms, self.last_age_ms)
        self.published += 1

    def take(self):
        with self._cv:
            self._check()
            if self._result is None:
                return {}
            start, ready, frames = self._result
            self._result = None
            self._record(start, ready)
            return frames

    def drain(self, timeout=5):
        """Finish the last requested set at the end of a measurement, never per tick."""
        with self._cv:
            if not self._cv.wait_for(
                lambda: self._error or (self._request is None and not self._active), timeout=timeout
            ):
                raise TimeoutError("VR camera worker did not finish the last set")
            self._check()

    def _work(self):
        try:
            while True:
                with self._cv:
                    self._cv.wait_for(lambda: self._stopping or self._request is not None)
                    if self._stopping:
                        return
                    generation, start, captured_ns, sequence, snapshot = self._request
                    self._request = None
                    self._active = True
                frames = self._render(snapshot)
                ready = time.perf_counter()
                ready_ns = time.time_ns()
                with self._delivery:
                    if not self._stopping and generation == self._generation:
                        self.completed += 1
                        if self._sink is None:
                            with self._cv:
                                self._result = (start, ready, frames)
                        else:
                            self._record(start, ready)
                            self._sink(frames, sequence, captured_ns, ready_ns)
                with self._cv:
                    self._active = False
                    self._cv.notify_all()
        except Exception as error:
            with self._cv:
                self._error = error
                self._cv.notify_all()

    def close(self):
        with self._delivery, self._cv:
            self._stopping = True
            self._request = self._result = None
            self._cv.notify_all()
        self._thread.join(timeout=2)


def _environment():
    env = os.environ.copy()
    # A renderer must never inherit the physics process's CUDA launch hooks.
    env.pop("EHSBENCH_REALTIME", None)
    env.pop("LD_PRELOAD", None)
    root = Path(__file__).resolve().parents[1]
    env["PYTHONPATH"] = os.pathsep.join((str(root), str(root / ".cache/vr-python")))
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    return env


class _CameraProcess(LatestFrames):
    def __init__(self, command, env, inputs, timeout=30):
        self._conn, child = Pipe()
        try:
            with child:
                self._process = subprocess.Popen([*command, str(child.fileno())], env=env, pass_fds=(child.fileno(),))
        except BaseException:
            self._conn.close()
            raise
        try:
            self._conn.send(inputs)
            self.device = self._receive(timeout)
        except BaseException:
            self._shutdown()
            raise
        super().__init__(self._draw)

    def _receive(self, timeout=30):
        if not self._conn.poll(timeout):
            raise TimeoutError(f"No response from the camera worker in {timeout} seconds")
        try:
            ok, value = self._conn.recv()
        except EOFError as error:
            raise RuntimeError(f"Camera worker exited ({self._process.poll()})") from error
        if not ok:
            raise RuntimeError(value)
        return value

    def _draw(self, poses):
        self._conn.send(poses)
        return self._receive()

    def _shutdown(self):
        self._conn.close()
        try:
            self._process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()

    def close(self):
        super().close()
        self._shutdown()
        self._thread.join(timeout=1)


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
