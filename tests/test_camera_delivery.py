"""Capture, encoding and launcher defaults. No Isaac or GPU required."""

import argparse
import io
import sys

import numpy as np
from PIL import Image
import pytest

from ehsbench.vr_cameras import CameraEncoder, encode
from ehsbench.vr_follower import add_camera_args, check_camera_args


@pytest.mark.parametrize("pillow", [False, True])
def test_camera_encoders_keep_orientation_color_and_each_tile(monkeypatch, pillow):
    if pillow:
        monkeypatch.setitem(sys.modules, "cv2", None)
    else:
        cv2 = pytest.importorskip("cv2")
        threads = cv2.getNumThreads()
    # Reproduce RGB(A) annotators and a vertically inverted OpenGL BGRA readback.
    rgba = np.random.default_rng(88).integers(0, 256, (96, 128, 4), dtype=np.uint8)
    gl_pixels = np.ascontiguousarray(rgba[::-1, :, [2, 1, 0, 3]])

    def split(atlas):
        return {str(i): atlas[y:y + 48, x:x + 64] for i, (x, y) in enumerate(((0, 48), (64, 48), (0, 0), (64, 0)))}

    reference = encode(split(rgba[:, :, :3]), 80)
    encoder = CameraEncoder(80)
    try:
        rtx = encoder(split(rgba))
        stage = encoder(split(gl_pixels[::-1]), bgra=True)
        # Reuse the input buffer immediately. Previous results must remain owned.
        gl_pixels.fill(0)
        assert set(stage) == set(rtx) == set(reference)
        for name in reference:
            expected = np.asarray(Image.open(io.BytesIO(reference[name])), dtype=float)
            for result in (stage[name], rtx[name]):
                actual = np.asarray(Image.open(io.BytesIO(result)), dtype=float)
                assert actual.shape == (48, 64, 3)
                # Allow different local JPEG library builds and SIMD rounding.
                assert np.abs(actual - expected).mean() < 2.
    finally:
        encoder.close()
        if not pillow:
            cv2.setNumThreads(threads)


def test_camera_options_match_control_rate_and_preserve_explicit_overrides():
    parser = argparse.ArgumentParser()
    add_camera_args(parser)
    args = parser.parse_args([])
    assert args.renderer == "stage" and args.camera_hz == 30 and args.jpeg_quality == 80
    assert set(args.cameras) == {"top", "left_wrist", "right_wrist", "side"}
    args = parser.parse_args(["--renderer", "isaac", "--camera-hz", "8", "--jpeg-quality", "91"])
    check_camera_args(parser, args)
    assert args.renderer == "isaac" and args.camera_hz == 8 and args.jpeg_quality == 91
    check_camera_args(parser, parser.parse_args(["--camera-hz", "0"]))
    for option, invalid in (("--camera-hz", ("-1", "nan", "inf")), ("--jpeg-quality", ("0", "101"))):
        for value in invalid:
            with pytest.raises(SystemExit):
                check_camera_args(parser, parser.parse_args([option, value]))
