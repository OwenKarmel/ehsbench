"""Offline checks for the accelerated solver's 240 Hz counter traces."""

import numpy as np
import pytest

from ehsbench.arena.contact_audit import inspection_totals, payload_hash, read_inspections, save_inspections


@pytest.mark.parametrize("width", (6, 8, 10))
def test_saved_inspections_match_counter_version_and_payload(tmp_path, width):
    trace = {"physics.cap.transform": np.zeros((4, 7)), "seed": 2, "task": "open_bottle"}
    checks = np.zeros((4, 10), dtype=np.int64)
    checks[:2, :8] = 1
    checks[2, :2] = [1, 0]
    checks[1, 3] = 0
    checks[1, 8:] = [3, 2]
    checks = checks[:, :width]
    path = tmp_path / "stats.npz"
    save_inspections(path, checks, trace)
    expected = payload_hash(dict(reversed(list(trace.items()))))
    flags, totals = read_inspections(path, 4, expected)
    np.testing.assert_array_equal(flags, checks)
    assert totals["cross_candidates"] == 3 and totals["cross_fused"] == 2
    assert totals["drive_and_cross_fused"] == 1
    assert totals.get("wide_drive_and_cross_fused") == (1 if width >= 8 else None)
    assert totals.get("large_mesh_accelerated") == (2 if width == 10 else None)
    with pytest.raises(ValueError, match="one valid solver inspection"):
        read_inspections(path, 5, expected)
    trace["physics.cap.transform"][1, 0] = -0.
    with pytest.raises(ValueError, match="different replay"):
        read_inspections(path, 4, payload_hash(trace))


@pytest.mark.parametrize("change", ("shape", "fraction", "negative", "count", "uncounted", "mesh"))
def test_invalid_inspections_rejected(change):
    checks = np.zeros((4, 10), dtype=np.int64)
    if change == "shape":
        checks = checks[:, :9]
    elif change == "fraction":
        checks = checks.astype(float)
        checks[3, 0] = .5
    elif change == "negative":
        checks[0, 8] = -1
    elif change == "count":
        checks[1, 2] = 2
    elif change == "uncounted":
        checks[2, 7] = 1
    else:
        checks[3, 8:] = [2, 3]
    with pytest.raises(ValueError, match="one valid solver inspection"):
        inspection_totals(checks, 4)


def test_shuffled_counter_header_rejected(tmp_path):
    path = tmp_path / "bad.npz"
    np.savez(path, checks=np.zeros((1, 6), dtype=int), columns=["wrong"] * 6, payload_sha256="sample")
    with pytest.raises(ValueError, match="order"):
        read_inspections(path, 1, "sample")
