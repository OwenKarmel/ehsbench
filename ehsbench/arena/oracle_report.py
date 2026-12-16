"""Compare complete Harbor traces offline, keeping net sensor sums separate from motion."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _kind(name):
    if name in ("actions", "outcomes"):
        return name
    if name.startswith("physics.contact_sensor_") and name.endswith((".friction", ".normal")):
        return "net_forces"
    if name.endswith(".wrenches"):
        return "joint_wrenches"
    return "motion"


def _delta(a, b):
    """Report the worst component in its own units. Index zero is the first sample."""
    diff = np.abs(np.subtract(a, b, dtype=np.float64))
    where = np.unravel_index(diff.argmax(), diff.shape)
    error = float(diff[where])
    result = dict(first=int(np.flatnonzero(diff.reshape(len(a), -1).any(axis=1))[0]),
                  index=list(map(int, where)), max_abs=error, actual=float(a[where]), reference=float(b[where]))
    if b.dtype.kind == "f":
        # Spacing is local to the reference value, not a tolerance or a
        # count of representable values across exponent boundaries.
        spacing = abs(float(np.spacing(b[where])))
        if spacing and np.isfinite(spacing):
            result["reference_spacing"] = spacing
    return result


def _trace(run, reference, name, meta):
    groups = {}
    with np.load(run / name, allow_pickle=False) as actual, np.load(reference / name, allow_pickle=False) as expected:
        if not actual.files or set(actual.files) != set(expected.files):
            raise ValueError(f"Empty or mismatched fields in {name}")
        if name == "trace.npz" and not {"actions", "outcomes"} <= set(actual.files):
            raise ValueError("Missing commands or outcomes")
        required = {f"physics.{arm}.{field}" for arm in meta["joints"]
                    for field in ("joints", "speeds", "links", "velocities")}
        required.update(f"physics.{obj}.{field}" for obj in meta["objects"] for field in ("transform", "velocity"))
        if name == "trace.npz" and meta["force_trace"]:
            required.update(f"physics.{arm}.wrenches" for arm in meta["joints"])
        if not required or not required.issubset(actual.files):
            raise ValueError(f"Incomplete physics trace in {name}")
        count = meta["physics_steps"] if name == "trace.npz" else len(actual[actual.files[0]])
        for key in actual.files:
            a, b = actual[key], expected[key]
            length = meta["steps"] if key in ("actions", "outcomes") else count
            if (a.shape != b.shape or a.dtype != b.dtype or not a.ndim or len(a) != length or not a.size
                    or not np.isfinite(a).all() or not np.isfinite(b).all()):
                raise ValueError(f"Incompatible, incomplete or non-finite samples in {name} for {key}")
            group = groups.setdefault(_kind(key), dict(components=0, changed=0, differences={}))
            group["components"] += a.size
            changed = int(np.count_nonzero(a != b))
            if changed:
                group["changed"] += changed
                group["differences"][key] = _delta(a, b)
    return dict(physics_steps=count, groups=groups)


def _timing(run, meta):
    with np.load(run / "timing.npz", allow_pickle=False) as data:
        costs = data["step_s"]
        if costs.shape != (meta["steps"],) or not np.isfinite(costs).all() or (costs <= 0).any():
            raise ValueError(f"Invalid step timings in {run}")
    report = dict(rollout_factor=meta["realtime_factor"], setup_s=meta["setup_s"],
                  prefill_s=meta.get("prefill_s", 0.), last_step_s=float(costs[-1]))
    # The last step can include a batch of future placements during auto-reset.
    if len(costs) > 1:
        report["step_factor_before_last"] = float(1 / meta["control_hz"] / costs[:-1].mean())
    return report


def compare(run: Path, reference: Path):
    actual, expected = (json.loads((p / "benchmark.json").read_text()) for p in (run, reference))
    for key in ("task", "seed", "placement_seed", "embodiment", "control_hz", "dt", "decimation", "render_interval",
                "max_position", "max_velocity", "partitions", "force_trace", "steps", "physics_steps", "cameras", "joints", "objects"):
        if actual[key] != expected[key]:
            raise ValueError(f"Cannot align episodes with different {key}")
    if actual["physics_steps"] != actual["steps"] * actual["decimation"]:
        raise ValueError("Physics step count does not match the commands")
    settling = _trace(run, reference, "settling.npz", actual)
    rollout = _trace(run, reference, "trace.npz", actual)
    scores = actual["result"] == expected["result"]
    same = scores and all(group["changed"] == 0 for part in (settling, rollout) for group in part["groups"].values())
    return dict(task=actual["task"], seed=actual["seed"], exact=same, result_equal=scores, settling=settling,
                rollout=rollout, run_time=_timing(run, actual), reference_time=_timing(reference, expected))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    report = compare(**vars(parser.parse_args()))
    print(json.dumps(report, indent=2))
    return int(not report["exact"])


if __name__ == "__main__":
    raise SystemExit(main())
