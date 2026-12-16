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


def encode(images, quality):
    from PIL import Image

    frames = {}
    for name, image in images.items():
        buffer = io.BytesIO()
        Image.fromarray(image).save(buffer, format="JPEG", quality=quality)
        frames[name] = buffer.getvalue()
    return frames


class LatestFrames:
    """One in-flight render, one replaceable request, one completed frame set.

    Neither a slow consumer nor a slow render can create a backlog. A reset
    invalidates even the work that is already running on the other thread.
    """

    def __init__(self, render):
        self._render = render
        self._cv = threading.Condition()
        self._generation = 0
        self._request = self._result = self._error = None
        self._stopping = False
        self.submitted = self.completed = self.published = 0
        self.max_age_ms = self.last_age_ms = 0.0
        self._thread = threading.Thread(target=self._work, name="vr-cameras", daemon=True)
        self._thread.start()

    def reset(self):
        with self._cv:
            self._generation += 1
            self._request = self._result = None

    def submit(self, snapshot, *, captured_at=None):
        # Ownership of the snapshot transfers to the worker here.
        with self._cv:
            start = time.perf_counter() if captured_at is None else captured_at
            self._request = (self._generation, start, snapshot)
            self.submitted += 1
            self._cv.notify()

    def take(self):
        with self._cv:
            if self._error is not None:
                raise RuntimeError(f"VR camera worker failed: {self._error}") from self._error
            if self._result is None:
                return {}
            start, frames = self._result
            self._result = None
            self.last_age_ms = (time.perf_counter() - start) * 1000
            self.max_age_ms = max(self.max_age_ms, self.last_age_ms)
            self.published += 1
            return frames

    def _work(self):
        try:
            while True:
                with self._cv:
                    self._cv.wait_for(lambda: self._stopping or self._request is not None)
                    if self._stopping:
                        return
                    generation, start, snapshot = self._request
                    self._request = None
                frames = self._render(snapshot)
                with self._cv:
                    if generation == self._generation:
                        self._result = (start, frames)
                        self.completed += 1
        except Exception as error:
            with self._cv:
                self._error = error

    def close(self):
        with self._cv:
            self._stopping = True
            self._request = None
            self._cv.notify()
        self._thread.join(timeout=2)


class StageCameras(LatestFrames):
    """A separate interpreter keeps the GL context and graphics imports out of Kit."""

    def __init__(self, stage, cameras, quality, device=None):
        env = os.environ.copy()
        # Do not inherit Kit's CUDA launch hooks or its Python extension path.
        env.pop("EHSBENCH_REALTIME", None)
        env.pop("LD_PRELOAD", None)
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
        env.update(PYOPENGL_PLATFORM="egl", MUJOCO_GL="egl", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        if device is not None:
            env["EHSBENCH_RENDER_GPU"] = str(device)
        self._conn, child = Pipe()
        with child:
            command = [sys.executable, "-m", "ehsbench.vr_cameras", str(child.fileno())]
            self._process = subprocess.Popen(command, env=env, pass_fds=(child.fileno(),))
        try:
            args = (stage.meshes, stage.camera_geoms, stage.bodies, stage.env.drives["cameras"]["wrist"],
                    stage.env.origin, tuple(cameras), quality)
            self._conn.send((args, stage.poses()))
            self.device = self._receive()
        except BaseException:
            self._shutdown()
            raise
        super().__init__(self._draw)

    def _receive(self):
        if not self._conn.poll(30):
            raise TimeoutError("No response from the EGL camera worker in 30 seconds")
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


def _serve(conn: Connection):
    renderer = None
    try:
        from .egl_devices import configure
        from .vr_render import StageRenderer

        selected = configure()
        args, initial = conn.recv()
        renderer = StageRenderer(*args)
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
