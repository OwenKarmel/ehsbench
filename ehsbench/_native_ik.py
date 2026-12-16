"""Optional six-axis forward and inverse kinematics for the Arena image. No simulator dependencies."""

from __future__ import annotations

from collections.abc import Callable
import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path
from typing import NamedTuple

import numpy as np
import scipy


class _NativeIK(NamedTuple):
    solve: Callable
    fk: Callable


@lru_cache(maxsize=1)
def _load(directory):
    # Other NumPy wheels can use LP64 symbols, a different BLAS, or a
    # different ordering of the symmetric product. Keep the NumPy path there.
    if (np.__version__, scipy.__version__) != ("2.3.1", "1.17.0"):
        return None
    libraries = Path(np.__file__).resolve().parent.parent / "numpy.libs"
    paths = list(libraries.glob("libscipy_openblas64_*.so"))
    if len(paths) != 1:
        return None
    try:
        blas = ct.CDLL(str(paths[0]))
        names = ("cblas_dgemm", "cblas_dgemv", "cblas_dsyrk", "dgesv_", "cblas_ddot")
        table = (ct.c_void_p * len(names))(*(
            ct.cast(getattr(blas, f"scipy_{name}64_"), ct.c_void_p) for name in names
        ))
        library = ct.CDLL(str(Path(directory) / "libehsik.so"))
        run, forward = library.ehsSolveIK, library.ehsForward
    except (OSError, AttributeError):
        return None
    run.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_int]
    run.restype = ct.c_bool
    forward.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_void_p]
    forward.restype = ct.c_bool
    return run, forward, table, blas


def for_arm(arm):
    """Return None for unsupported axes, wheels, or builds predating the IK helper."""
    directory = os.getenv("EHSBENCH_REALTIME")
    if not directory or os.getenv("EHSBENCH_NATIVE_IK", "1") != "1":
        return None
    if not arm._centered or arm._axes.shape != (6, 3) or np.any(arm._axes[:, :2]) or not np.all(
        np.abs(arm._axes[:, 2]) == 1.0
    ):
        return None
    bindings = _load(directory)
    if bindings is None:
        return None
    run, forward, table, _ = bindings
    rows = [np.r_[link.pos, link.rot.ravel(), link.axis[2] if link.joint else 0.] for link in arm.links]
    rows.append(np.r_[arm.site_pos, arm.site_rot.ravel(), 0.])
    model = np.ascontiguousarray(rows, dtype=np.float64)
    limits = np.ascontiguousarray([arm.low, arm.high], dtype=np.float64)

    def solve(pos, rot, q, iterations):
        if (not isinstance(iterations, (int, np.integer)) or not 0 < iterations <= 2**31 - 1
                or pos.shape != (3,) or q.shape != (6,) or not isinstance(rot, np.ndarray)
                or rot.shape != (3, 3) or rot.dtype != np.float64):
            return None
        pos = np.ascontiguousarray(pos)
        rot = np.ascontiguousarray(rot)
        result = q.copy()
        if run(table, model.ctypes.data, len(model), limits.ctypes.data, pos.ctypes.data, rot.ctypes.data,
               result.ctypes.data, int(iterations)):
            return result
        return None

    def fk(qpos):
        q = np.asarray(qpos, dtype=np.float64)
        if q.ndim != 1 or q.size < 6:
            return None
        q = np.ascontiguousarray(q)
        pose = np.empty(12, dtype=np.float64)
        if forward(table, model.ctypes.data, len(model), q.ctypes.data, pose.ctypes.data):
            return pose[:3], pose[3:].reshape(3, 3)
        return None

    return _NativeIK(solve, fk)
