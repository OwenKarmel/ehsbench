"""Audit the saved DROID RGB streams offline, including the initial observation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from urllib.parse import unquote

import numpy as np


def frame_index(run: Path, steps: int, cameras: dict[str, int]):
    # inspect-robots 1.0.0 names files ~f1~<trial>~<camera>_<step>.npy.
    index = {}
    for path in (run / "inspect/frames").glob("*/*.npy"):
        match = re.fullmatch(r"~f1~[^~]+~([^~]+)_([0-9]+)\.npy", path.name)
        if not match:
            raise ValueError(f"Unknown frame filename {path}")
        key = unquote(match[1]), int(match[2])
        if key in index:
            raise ValueError(f"Duplicate {key} in {run}. Use a fresh directory for each episode.")
        index[key] = path
    expected = {(name, i) for name in cameras for i in range(steps + 1)}
    if index.keys() != expected:
        raise ValueError(f"Missing or unexpected frames in {run} including {sorted(expected ^ index.keys())[:3]}")
    return index


def _read(path, size):
    image = np.load(path, allow_pickle=False)
    if image.shape != (size, size, 3) or image.dtype != np.uint8:
        raise ValueError(f"Invalid RGB image in {path}")
    return image


def _mae(a, b):
    return float(np.abs(np.subtract(a, b, dtype=np.int16)).mean())


def audit(run: Path, reference: Path | None = None):
    """Report pixel deltas in 8-bit levels. Keep only adjacent frames in memory."""
    meta = json.loads((run / "benchmark.json").read_text())
    cameras, steps = meta["cameras"], meta["steps"]
    if not cameras or steps < 1:
        raise ValueError("Expected at least one camera and one step")
    actual = frame_index(run, steps, cameras)
    if reference is not None:
        other = json.loads((reference / "benchmark.json").read_text())
        for key in ("task", "seed", "placement_seed", "steps", "cameras"):
            if other.get(key) != meta.get(key):
                raise ValueError(f"Cannot align frames with different {key}")
        expected = frame_index(reference, steps, cameras)
    results = {}
    for name, size in cameras.items():
        previous = last_reference = None
        motion, delta, ahead, behind = [], [], [], []
        blank = []
        first = None
        max_level_delta = 0
        for i in range(steps + 1):
            image = _read(actual[name, i], size)
            if not np.any(image != image[0, 0]):
                blank.append(i)
            if i:
                motion.append(_mae(image, previous))
            if reference is not None:
                target = _read(expected[name, i], size)
                error = np.abs(np.subtract(image, target, dtype=np.int16))
                delta.append(float(error.mean()))
                max_level_delta = max(max_level_delta, int(error.max()))
                if first is None and delta[-1]:
                    y, x, c = (int(v) for v in np.unravel_index((error != 0).argmax(), error.shape))
                    first = dict(frame=i, x=x, y=y, channel="RGB"[c],
                                 expected=int(target[y, x, c]), observed=int(image[y, x, c]))
                if i:
                    ahead.append(_mae(image, last_reference))
                    behind.append(_mae(previous, target))
                last_reference = target
            previous = image
        result = dict(frames=steps + 1, blank=blank, repeated=motion.count(0.0),
                      adjacent_mae=float(np.mean(motion)))
        if reference is not None:
            result.update(changed_frames=len(delta) - delta.count(0.), first_difference=first,
                          max_level_delta=max_level_delta, aligned_mae=float(np.mean(delta)), max_frame_mae=max(delta),
                          previous_reference_mae=float(np.mean(ahead)), next_reference_mae=float(np.mean(behind)))
        results[name] = result
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--require-identical", action="store_true",
                        help="Fail on any different RGB value, including the initial observation")
    args = parser.parse_args(argv)
    if args.require_identical and args.reference is None:
        parser.error("--require-identical needs a reference run")
    results = audit(args.run, args.reference)
    print(json.dumps(results, indent=2))
    return int(any(r["blank"] or r["adjacent_mae"] == 0 or (args.require_identical and r["changed_frames"])
                   for r in results.values()))


if __name__ == "__main__":
    raise SystemExit(main())
