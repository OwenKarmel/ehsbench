"""Process-local acceleration for the pinned Isaac Sim GPU PhysX runtime."""

from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
from typing import NamedTuple

# The launch arguments and device structures are private to this exact plugin.
PHYSX_GPU_SHA256 = "df06853fa8ddeaca0070f9a350439818ed5a949ad1c446eb4cddc1dd09739867"


class Counts(NamedTuple):
    mesh: int
    fused: int
    stock: int
    last_fallback: int
    midphase: int
    graph_steps: int
    graph_iterations: int
    multi_partition_iterations: int


def _verify_plugin(plugin: Path) -> None:
    with plugin.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != PHYSX_GPU_SHA256:
        raise RuntimeError(f"Unsupported GPU PhysX plugin {plugin} ({digest})")


def _check_plugin() -> None:
    paths = set()
    for mapping in Path("/proc/self/maps").read_text().splitlines():
        parts = mapping.split(maxsplit=5)
        if len(parts) == 6 and "libPhysXGpu_64.so" in parts[5]:
            paths.add(Path(parts[5]))
    if len(paths) != 1:
        raise RuntimeError(f"Expected one loaded Isaac Sim GPU PhysX plugin, found {paths}")
    _verify_plugin(paths.pop())


def _check_architecture(directory: Path | str, capability: tuple[int, int]) -> None:
    path = Path(directory) / "architecture"
    # Builds made before the architecture manifest always targeted sm_120.
    target = path.read_text().strip() if path.exists() else "sm_120"
    actual = "sm_%d%d" % capability
    if actual not in {"sm_120", "sm_89"}:
        raise RuntimeError(f"Unsupported GPU {actual}. This adapter supports sm_89 and sm_120.")
    if actual != target:
        raise RuntimeError(f"Accelerator built for {target}, running on {actual}. Rebuild with --arch {actual}.")


def _check_device(directory: Path | str, props) -> None:
    _check_architecture(directory, (props.major, props.minor))
    # This is the dynamic shared-memory request of the single-island solver.
    if props.shared_memory_per_block_optin < 100352 or props.warp_size != 32:
        raise RuntimeError(f"{props.name} needs 100352 bytes of shared memory per block and 32-thread warps")


class Accelerator:
    """Enable kernel-level optimizations without touching actions, observations or timing."""

    def __init__(self, device, directory):
        self.backend = os.environ.get("EHSBENCH_PHYSX", "accelerated")
        if self.backend == "stock":
            self._api = None
            return
        if self.backend != "accelerated":
            raise ValueError("Set EHSBENCH_PHYSX to accelerated or stock")
        import torch

        if not str(device).startswith("cuda"):
            raise RuntimeError("The accelerator requires a CUDA device")
        _check_device(directory, torch.cuda.get_device_properties(device))
        _check_plugin()
        self._api = ctypes.CDLL(None)
        self._api.ehsEnable.argtypes = [ctypes.c_char_p]
        self._api.ehsEnable.restype = None
        self._api.ehsStats.argtypes = [ctypes.POINTER(ctypes.c_uint64)]
        self._api.ehsStats.restype = None
        self._api.ehsGraphStats.argtypes = [ctypes.POINTER(ctypes.c_uint64)]
        self._api.ehsGraphStats.restype = None
        self._api.ehsEnable(os.fsencode(directory))

    def counts(self) -> Counts:
        if self._api is None:
            return Counts(*(0 for _ in Counts._fields))
        values = (ctypes.c_uint64 * 4)()
        self._api.ehsStats(values)
        self._api.ehsMidphaseCount.restype = ctypes.c_uint64
        graphs = (ctypes.c_uint64 * 3)()
        self._api.ehsGraphStats(graphs)
        return Counts(*values, self._api.ehsMidphaseCount(), *graphs)

    def close(self):
        if self._api is not None:
            self._api.ehsEnable(None)


def launch():
    """Run a regular Isaac Lab script or module in the current interpreter."""
    import runpy
    import sys
    from isaaclab.app import AppLauncher

    original = AppLauncher.__init__

    def initialize(self, *args, **kwargs):
        # Set the dispatcher before Kit starts. Preserve explicit overrides.
        opts = kwargs.get("kit_args") or ""
        if "/persistent/physics/numThreads" not in opts:
            kwargs["kit_args"] = (opts + " --/persistent/physics/numThreads=0").strip()
        original(self, *args, **kwargs)
        from isaaclab.envs import ManagerBasedEnv
        from isaaclab.sim import SimulationContext

        from ehsbench.arena.control import pause_hidden_viewport, prepare

        if kwargs.get("headless") and kwargs.get("enable_cameras") and not kwargs.get("livestream"):
            pause_hidden_viewport()

        reset = ManagerBasedEnv.reset

        def ready(env, *args, **kwargs):
            result = reset(env, *args, **kwargs)
            prepare(env)
            return result

        step = SimulationContext.step
        close = self.app.close
        engine = None

        def advance(sim, *args, **kwargs):
            nonlocal engine
            if engine is None:
                engine = Accelerator(sim.device, os.environ["EHSBENCH_REALTIME"])
                sim._ehsbench_accelerator = engine
            return step(sim, *args, **kwargs)

        def shutdown(*args, **kwargs):
            if engine is not None:
                print(f"PhysX accelerator {engine.counts()}", flush=True)
                engine.close()
            ManagerBasedEnv.reset = reset
            SimulationContext.step = step
            return close(*args, **kwargs)

        ManagerBasedEnv.reset = ready
        SimulationContext.step = advance
        self.app.close = shutdown

    AppLauncher.__init__ = initialize
    sys.argv.pop(0)
    if not sys.argv:
        raise SystemExit("Specify an Isaac Lab script or -m module")
    if sys.argv[0] == "-m":
        sys.argv.pop(0)
        runpy.run_module(sys.argv[0], run_name="__main__", alter_sys=True)
    else:
        sys.path.insert(0, str(Path(sys.argv[0]).resolve().parent))
        runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    launch()
