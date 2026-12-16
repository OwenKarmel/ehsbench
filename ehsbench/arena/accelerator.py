"""Compatibility bridge for optional Isaac Sim acceleration."""

import os
from collections import namedtuple


# Preserve the benchmark reporting contract on machines with only stock Isaac Lab.
_StockCounts = namedtuple("Counts", "mesh fused stock last_fallback midphase graph_steps "
                                    "graph_iterations multi_partition_iterations")


class Accelerator:
    def __init__(self, device, directory):
        self.backend = os.environ.get("EHSBENCH_PHYSX", "accelerated")
        self._engine = None
        if self.backend == "stock":
            return
        if self.backend != "accelerated":
            raise ValueError("Set EHSBENCH_PHYSX to accelerated or stock")
        try:
            from isaac_sim_accelerator import Accelerator as Engine
        except ModuleNotFoundError as exc:
            if exc.name != "isaac_sim_accelerator":
                raise
            raise RuntimeError("Install isaac-sim-accelerator or set EHSBENCH_PHYSX=stock") from exc
        self._engine = Engine(device, directory, backend=self.backend)

    def counts(self):
        if self._engine is None:
            return _StockCounts(*(0 for _ in _StockCounts._fields))
        return self._engine.counts()

    def close(self):
        if self._engine is not None:
            self._engine.close()
