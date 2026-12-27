"""Check calibrated rest and rack alignment in Isaac Lab benchmark traces.

Use --write-probe to generate commands that also press each wrist into the
mechanical stop and then release it. See tools/realtime/README.md.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def stop_probe() -> np.ndarray:
    """Reach the old clipping pose, gently press into the stop, then return to rest."""
    tick = np.arange(350)
    arm = np.zeros((len(tick), 7))
    arm[:, 2] = np.interp(tick, [0, 32, 81, 160, 206, 240, 285, 323], [0, .25, .25, .12, .12, .25, .25, 0])
    arm[:, 3] = np.interp(tick, [37, 75, 240, 280], [0, -.446, -.446, 0])
    arm[:210, 6] = .030
    return np.tile(arm, (1, 2))


def check(trace) -> dict[str, float]:
    """Read measured joints, including both passive slides, at every recorded substep."""
    probe = np.array_equal(trace["actions"], stop_probe())
    result = {}
    for arm in ("left", "right"):
        ticks = trace[f"{arm}.q"]
        if not np.allclose(ticks[0], 0, atol=1e-5):
            raise ValueError(f"{arm} did not reset to calibrated rest: {ticks[0]}")
        q = trace[f"physics.{arm}.joints"].reshape(-1, 9)
        if len(q) != 8 * len(trace["actions"]) or not np.all(np.isfinite(q)):
            raise ValueError(f"{arm} missing or invalid 240 Hz joint samples")
        # The racks open along opposite axes. Half their difference is the
        # lateral motion of the centre, irrespective of the grasp width.
        centre = 500 * np.max(np.abs(q[:, 7] - q[:, 8]))
        error = 1000 * np.max(np.abs(q[:, 7:] - q[:, 6:7]))
        result[f"{arm}.centre_mm"] = float(centre)
        result[f"{arm}.rack_error_mm"] = float(error)
        if centre > .05 or error > .1:
            raise ValueError(f"{arm} rack coupling failed: centre {centre:g} mm, pinion error {error:g} mm")
        if probe:
            held = q[170 * 8:205 * 8]
            if not (np.all((.14 < held[:, 2]) & (held[:, 2] < .16)) and np.allclose(held[:, 3], -.446, atol=.01)):
                raise ValueError(f"{arm} missed the wrist stop")
            if not np.allclose(ticks[240, 2:4], [.25, -.446], atol=.01) or not np.allclose(q[-1], 0, atol=.001):
                raise ValueError(f"{arm} failed to release and return to rest")
            if not np.allclose(held[:, 6:], .030, atol=.001):
                raise ValueError(f"{arm} failed to open both jaws")
            result[f"{arm}.stop_rad"] = float(np.min(held[:, 2]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-probe", type=Path, help="write simulation inputs for docker.sh --commands")
    parser.add_argument("traces", type=Path, nargs="*", help="benchmark files saved with --physics-trace or --trace-forces")
    args = parser.parse_args()
    if not (args.traces or args.write_probe):
        parser.error("specify --write-probe or one or more traces")
    if args.write_probe:
        np.savez_compressed(args.write_probe, actions=stop_probe(), task="lift_tube", seed=0)
    for path in args.traces:
        with np.load(path, allow_pickle=False) as trace:
            print(path.name, *(f"{name}={value:.6g}" for name, value in check(trace).items()))


if __name__ == "__main__":
    main()
