"""Tape labels (PNG, drawn with Pillow): a strip of masking tape written on in marker, as a wet lab labels tubes and
bottles. Each task's lines (contents, date) are in ehsbench.tasks.TaskSpec.label.

    python -m ehsbench.labels --out /tmp/labels      # every task's label, for review

The texture's u runs along the band (left to right as seen from outside), v up, matching geometry.band().
Permanent Marker (Apache-2.0, Google Fonts) is downloaded once into the cache; without it, DejaVu Sans Bold Oblique.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import random
from pathlib import Path

FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")
FALLBACK_FONT = FONT_DIR / "DejaVuSans-BoldOblique.ttf"
MARKER_FONT_URL = "https://github.com/google/fonts/raw/main/apache/permanentmarker/PermanentMarker-Regular.ttf"

BANDS = {"tube_50ml": {"arc_deg": 150.0, "z": (0.052, 0.086)},   # above the rack's top (49 mm)
         "bottle_200ml": {"arc_deg": 110.0, "z": (0.030, 0.065)}}
"""Where the tape sits on each vessel: its arc and z range (vessel frame)."""
PIXELS_PER_M = 12000
TAPE = (236, 222, 180)
MARKER = (25, 30, 70)


def _marker_font_path() -> Path | None:
    import urllib.request

    from .paths import CACHE

    path = CACHE / "fonts" / "PermanentMarker-Regular.ttf"
    if not path.exists():
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(MARKER_FONT_URL, timeout=30) as response:
                path.write_bytes(response.read())
        except OSError:
            return None
    return path


def _font(size: int):
    from PIL import ImageFont

    path = _marker_font_path()
    return ImageFont.truetype(str(path if path is not None else FALLBACK_FONT), size)


def _fit(draw, text: str, max_width: int, size: int):
    """The largest marker font up to ``size`` in which ``text`` fits ``max_width``."""
    while size > 8:
        font = _font(size)
        if draw.textlength(text, font=font) <= max_width:
            return font
        size -= 1
    return _font(8)


def band_size_m(container: str) -> tuple[float, float]:
    from .geometry import VESSELS

    band = BANDS[container]
    radius = VESSELS[container].body_radius + 0.0003
    return radius * math.radians(band["arc_deg"]), band["z"][1] - band["z"][0]


def render(lines: tuple[str, ...], container: str):
    """The label's texture as a PIL image."""
    from PIL import Image, ImageDraw

    width_m, height_m = band_size_m(container)
    w, h = int(width_m * PIXELS_PER_M), int(height_m * PIXELS_PER_M)
    image = Image.new("RGB", (w, h), TAPE)
    draw = ImageDraw.Draw(image)
    rng = random.Random(7)
    for _ in range(int(w * h / 900)):   # paper grain
        x, y = rng.randrange(w), rng.randrange(h)
        shade = rng.randint(-14, 8)
        draw.point((x, y), fill=tuple(max(0, min(255, c + shade)) for c in TAPE))
    for x in (0, w - 1):   # torn ends
        for y in range(0, h, 6):
            draw.line([(x, y), (x + rng.randint(-6, 6), y + 6)], fill=(205, 190, 150), width=3)
    sizes = [0.30] + [0.20] * (len(lines) - 1)
    fonts = [_fit(draw, text, int(0.9 * w), int(size * h)) for text, size in zip(lines, sizes)]
    gap = 0.08 * h
    y = (h - sum(f.size for f in fonts) - gap * (len(fonts) - 1)) / 2
    for text, font in zip(lines, fonts):
        draw.text((w / 2, y), text, font=font, fill=MARKER, anchor="mt")
        y += font.size + gap
    return image


def texture_path(lines: tuple[str, ...], container: str, directory: Path) -> Path:
    """Render the label into ``directory`` (once per text) and return the PNG's path."""
    key = hashlib.sha256(("\n".join(lines) + container).encode()).hexdigest()[:10]
    path = directory / f"label_{container}_{key}.png"
    if not path.exists():
        directory.mkdir(parents=True, exist_ok=True)
        render(lines, container).save(path)
    return path


def main(argv=None) -> int:
    from .tasks import TASKS

    parser = argparse.ArgumentParser(description="Render every task's tape label.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    for spec in TASKS.values():
        print(texture_path(spec.label, spec.vessel, args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
