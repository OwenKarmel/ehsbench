"""Saved RGB frame completeness and alignment, without launching Isaac Sim."""

import json

import numpy as np
import pytest

from ehsbench.arena.oracle_frames import audit


def episode(path, shift=0):
    folder = path / "inspect/frames/session"
    folder.mkdir(parents=True)
    (path / "benchmark.json").write_text(json.dumps(
        dict(task="test", seed=0, steps=3, cameras={"hand_rgb": 4})))
    for i in range(4):
        image = np.zeros((4, 4, 3), np.uint8)
        image[(i + shift) % 4] = 255
        np.save(folder / f"~f1~trial~hand_rgb_{i:06d}.npy", image)
    return folder


def test_frame_alignment_and_wrapping(tmp_path):
    stock, other = tmp_path / "stock", tmp_path / "run"
    episode(stock)
    episode(other, 1)
    assert audit(stock, stock)["hand_rgb"]["aligned_mae"] == 0
    stats = audit(other, stock)["hand_rgb"]
    assert stats["aligned_mae"] == 127.5
    assert stats["next_reference_mae"] == 0
    assert stats["frames"] == 4 and not stats["blank"]


def test_blank_missing_duplicate_and_wrong_dtype(tmp_path):
    folder = episode(tmp_path)
    name = "~f1~trial~hand_rgb_000001.npy"
    np.save(folder / name, np.ones((4, 4, 3), np.uint8) * [1, 2, 3])
    with pytest.raises(ValueError, match="RGB"):
        audit(tmp_path)
    np.save(folder / name, np.full((4, 4, 3), [1, 2, 3], np.uint8))
    assert audit(tmp_path)["hand_rgb"]["blank"] == [1]
    duplicate = folder.parent / "rerun"
    duplicate.mkdir()
    np.save(duplicate / name, np.zeros((4, 4, 3), np.uint8))
    with pytest.raises(ValueError, match="Duplicate"):
        audit(tmp_path)
    (duplicate / name).unlink()
    (folder / name).unlink()
    with pytest.raises(ValueError, match="Missing"):
        audit(tmp_path)
