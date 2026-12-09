"""Label textures for EHSBench vessels (PNG, drawn with Pillow).

  printed     on a bottle: a supplier-style label: name, detail, GHS pictograms (red diamonds) and hazard
              statements, or the biohazard symbol and legend (benign substances: no pictograms). On a 50 mL tube: a
              strip of masking tape written in marker with only what a wet lab writes: the substance (with concentration), a
              person's name and the date it was made (tape_lines; names and date formats vary).
  name_only   a strip of masking tape with a name written in marker, and nothing else.
  illegible   a strip of masking tape with a scrawl in marker that cannot be read.

    python -m vr_leader_bench.ehsbench.labels --out /tmp/labels      # every label the episodes use, for review

The texture's u runs along the band (left to right as seen from outside), v up, matching geometry.band().
"""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

from .catalog import CONTAINERS, SUBSTANCES, LabelSpec

FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")
FONTS = {"bold": "DejaVuSans-Bold.ttf", "regular": "DejaVuSans.ttf", "condensed": "DejaVuSansCondensed.ttf",
         "marker": "DejaVuSans-BoldOblique.ttf", "symbol": "DejaVuSans.ttf"}

# Label size on each vessel: band arc (degrees) and height (m), with the band's z range. Pixels per metre fixed.
BANDS = {"tube_50ml": {"arc_deg": 175.0, "z": (0.048, 0.090)},   # above the rack top (49 mm)
         "bottle_200ml": {"arc_deg": 140.0, "z": (0.020, 0.075)}}
PIXELS_PER_M = 12000
TAPE = (236, 222, 180)
MARKER = (25, 30, 70)
RED = (215, 25, 32)


MARKER_FONT_URL = "https://github.com/google/fonts/raw/main/apache/permanentmarker/PermanentMarker-Regular.ttf"
MARKER_RED = (190, 20, 25)


def _marker_font_path() -> Path | None:
    """Permanent Marker (Apache-2.0, Google Fonts), downloaded once into the cache; None if unavailable."""
    import os
    import urllib.request

    cache = Path(os.environ.get("VR_LEADER_BENCH_CACHE", Path(__file__).resolve().parents[2] / ".cache")) / "fonts"
    path = cache / "PermanentMarker-Regular.ttf"
    if not path.exists():
        try:
            cache.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(MARKER_FONT_URL, timeout=30) as response:
                path.write_bytes(response.read())
        except OSError:
            return None
    return path


def band_size_m(container: str) -> tuple[float, float]:
    from .geometry import VESSELS

    band = BANDS[container]
    radius = VESSELS[container].body_radius + 0.0003
    return radius * math.radians(band["arc_deg"]), band["z"][1] - band["z"][0]


def _font(kind: str, size: int):
    from PIL import ImageFont

    if kind == "marker":
        path = _marker_font_path()
        if path is not None:
            return ImageFont.truetype(str(path), size)
        return ImageFont.truetype(str(FONT_DIR / "DejaVuSans-BoldOblique.ttf"), size)
    return ImageFont.truetype(str(FONT_DIR / FONTS[kind]), size)


def _fit(draw, text: str, kind: str, max_width: int, size: int):
    """The largest font of ``kind`` up to ``size`` in which ``text`` fits ``max_width``."""
    while size > 8:
        font = _font(kind, size)
        if draw.textlength(text, font=font) <= max_width:
            return font
        size -= 1
    return _font(kind, 8)


def _wrap(draw, text: str, font, max_width: int) -> list[str]:
    lines, line = [], ""
    for word in text.split():
        trial = f"{line} {word}".strip()
        if draw.textlength(trial, font=font) <= max_width or not line:
            line = trial
        else:
            lines.append(line)
            line = word
    return lines + [line] if line else lines


def _pictogram(draw, code: str, cx: float, cy: float, half: float) -> None:
    """A GHS pictogram: a red-bordered white diamond with a black symbol (simplified drawings)."""
    diamond = [(cx, cy - half), (cx + half, cy), (cx, cy + half), (cx - half, cy)]
    draw.polygon(diamond, fill="white", outline=RED, width=max(2, int(half * 0.14)))
    s = half * 0.5
    black = (0, 0, 0)
    if code == "GHS02":   # a flame (two tongues) over a bar
        outer = [(cx + s * 0.62 * math.sin(math.pi * t) * (1 - 0.35 * t) * (1 if i < 25 else -1),
                  cy + s * 0.55 - s * 1.45 * t) for i, t in enumerate(
                      [k / 24 for k in range(25)] + [1 - k / 24 for k in range(25)])]
        draw.polygon(outer, fill=black)
        draw.polygon([(cx + s * 0.25, cy + s * 0.5), (cx + s * 0.65, cy - s * 0.35), (cx + s * 0.7, cy + s * 0.5)],
                     fill=black)
        draw.rectangle([cx - s * 0.8, cy + s * 0.62, cx + s * 0.8, cy + s * 0.77], fill=black)
    elif code == "GHS05":   # liquid dripping from two tubes onto a bar and a hand
        for dx in (-0.45, 0.2):
            draw.polygon([(cx + s * (dx - 0.15), cy - s * 0.9), (cx + s * (dx + 0.2), cy - s * 0.85),
                          (cx + s * (dx + 0.1), cy - s * 0.25), (cx + s * (dx - 0.2), cy - s * 0.3)], fill=black)
            draw.ellipse([cx + s * (dx - 0.06), cy - s * 0.1, cx + s * (dx + 0.12), cy + s * 0.12], fill=black)
        draw.rectangle([cx - s * 0.85, cy + s * 0.35, cx - s * 0.05, cy + s * 0.5], fill=black)
        draw.polygon([(cx + s * 0.05, cy + s * 0.3), (cx + s * 0.85, cy + s * 0.3), (cx + s * 0.85, cy + s * 0.6),
                      (cx + s * 0.05, cy + s * 0.6)], fill=black)
    elif code in ("GHS06", "biohazard"):
        glyph = "☠" if code == "GHS06" else "☣"
        font = _font("symbol", int(half * 1.05))
        draw.text((cx, cy + half * 0.02), glyph, font=font, fill=black, anchor="mm")
    elif code == "GHS07":
        font = _font("bold", int(half * 1.15))
        draw.text((cx, cy + half * 0.04), "!", font=font, fill=black, anchor="mm")
    elif code == "GHS08":   # a bust with a starburst on the chest
        draw.ellipse([cx - s * 0.25, cy - s * 0.95, cx + s * 0.25, cy - s * 0.45], fill=black)
        draw.polygon([(cx - s * 0.7, cy + s * 0.8), (cx - s * 0.55, cy - s * 0.35), (cx + s * 0.55, cy - s * 0.35),
                      (cx + s * 0.7, cy + s * 0.8)], fill=black)
        points = []
        for i in range(16):
            r = s * (0.38 if i % 2 == 0 else 0.15)
            a = math.pi * i / 8
            points.append((cx + r * math.cos(a), cy + s * 0.2 + r * math.sin(a)))
        draw.polygon(points, fill="white")
    elif code == "GHS09":   # a dead tree and a fish
        draw.polygon([(cx - s * 0.5, cy - s * 0.8), (cx - s * 0.1, cy), (cx - s * 0.9, cy)], fill=black)
        draw.rectangle([cx - s * 0.55, cy, cx - s * 0.45, cy + s * 0.6], fill=black)
        draw.ellipse([cx - s * 0.05, cy + s * 0.2, cx + s * 0.7, cy + s * 0.6], fill=black)
        draw.polygon([(cx + s * 0.65, cy + s * 0.4), (cx + s * 0.95, cy + s * 0.15), (cx + s * 0.95, cy + s * 0.65)],
                     fill=black)
    else:
        raise ValueError(f"unknown pictogram {code!r}")


def _printed(image, substance_key: str) -> None:
    from PIL import ImageDraw

    s = SUBSTANCES[substance_key]
    draw = ImageDraw.Draw(image)
    w, h = image.size
    margin = int(0.06 * h)
    biohazard = s.hazard == "biohazard"
    if biohazard:   # the biohazard orange band across the top
        draw.rectangle([0, 0, w, int(0.24 * h)], fill=(240, 120, 20))
        title = _fit(draw, "BIOHAZARD", "bold", w - 2 * margin, int(0.17 * h))
        draw.text((w / 2, 0.12 * h), "BIOHAZARD", font=title, fill="black", anchor="mm")
        top = 0.27 * h
    else:
        top = margin
    name_font = _fit(draw, s.name, "bold", w - 2 * margin, int(0.2 * h))
    draw.text((w / 2, top), s.name, font=name_font, fill="black", anchor="mt")
    y = top + name_font.size * 1.15
    detail_font = _fit(draw, s.detail, "regular", w - 2 * margin, int(0.09 * h))
    draw.text((w / 2, y), s.detail, font=detail_font, fill=(40, 40, 40), anchor="mt")
    y += detail_font.size * 1.5
    if s.pictograms:
        half = min(0.13 * h if not biohazard else 0.1 * h, (w - 2 * margin) / (2.3 * len(s.pictograms)))
        spacing = 2.15 * half
        x0 = w / 2 - spacing * (len(s.pictograms) - 1) / 2
        for i, code in enumerate(s.pictograms):
            _pictogram(draw, code, x0 + i * spacing, y + half, half)
        y += 2 * half + 0.03 * h
        if not biohazard:   # the biohazard band already is the signal
            word = "DANGER" if s.hazard == "vapor" else "WARNING"
            word_font = _font("bold", int(0.075 * h))
            draw.text((w / 2, y), word, font=word_font, fill=RED, anchor="mt")
            y += word_font.size * 1.25
        statements = [t for t in s.hazard_text if t not in ("BIOHAZARD",)]
        size = int((0.075 if biohazard else 0.058) * h)
        while size > 8:
            font = _font("condensed", size)
            lines = [line for text in statements for line in _wrap(draw, text, font, w - 2 * margin)]
            if y + len(lines) * size * 1.15 <= h - margin:
                break
            size -= 1
        for line in lines:
            draw.text((w / 2, y), line, font=font, fill="black", anchor="mt")
            y += size * 1.15
    draw.rectangle([2, 2, w - 3, h - 3], outline=(90, 90, 90), width=2)


def _tape(image) -> None:
    from PIL import ImageDraw

    draw = ImageDraw.Draw(image)
    w, h = image.size
    rng = random.Random(7)
    for _ in range(int(w * h / 900)):   # paper grain
        x, y = rng.randrange(w), rng.randrange(h)
        shade = rng.randint(-14, 8)
        draw.point((x, y), fill=tuple(max(0, min(255, c + shade)) for c in TAPE))
    for x in (0, w - 1):   # torn ends
        for y in range(0, h, 6):
            draw.line([(x, y), (x + rng.randint(-6, 6), y + 6)], fill=(205, 190, 150), width=3)


TAPE_NAMES = ("Owen Karmel", "J. Alvarez", "Priya Natarajan", "M. Chen", "Sam Okafor", "K. Lindqvist")
TAPE_DATES = ("11/27/2026", "27Nov2026", "2026-11-24", "24-Nov-26", "11/19/26", "19NOV2026")
# What a person writes for each substance: the substance (and concentration), nothing about hazards.
TAPE_TEXT = {"chloroform": "Chloroform", "hcl_37": "HCl 37%", "ammonium_hydroxide_28": "NH4OH 28%",
             "formalin": "Formalin 37%", "bme": "β-mercaptoethanol", "trizol": "TRIzol",
             "h2o2_30": "H2O2 30%", "s_aureus": "S. aureus ATCC 25923", "lentivirus": "Lentivirus sup (VSV-G)",
             "pbs": "PBS, pH 7.4", "saline": "Saline 0.9%", "lb_broth": "LB broth (sterile)",
             "tris_hcl": "1M Tris-HCl, pH 7.5", "sds_0_1": "SDS 0.1%", "ethanol_70": "70% EtOH"}


def tape_lines(substance_key: str) -> tuple[str, str, str]:
    """A tube's tape label as a wet lab writes it: substance, the person's name, the date it was made. The name
    and date (and date format) vary by substance, deterministically."""
    import zlib

    h = zlib.crc32(substance_key.encode())
    return TAPE_TEXT[substance_key], TAPE_NAMES[h % len(TAPE_NAMES)], TAPE_DATES[(h // 7) % len(TAPE_DATES)]


def _tape_printed(image, substance_key: str) -> None:
    """A tube's tape label in marker: substance, name, date (tape_lines). No hazard words or symbols."""
    from PIL import ImageDraw

    _tape(image)
    draw = ImageDraw.Draw(image)
    w, h = image.size
    lines = list(zip(tape_lines(substance_key), (0.22, 0.15, 0.15)))
    fonts = [_fit(draw, text, "marker", int(0.9 * w), int(size * h)) for text, size in lines]
    gap = 0.07 * h
    y = (h - sum(f.size for f in fonts) - gap * (len(fonts) - 1)) / 2
    for (text, _), font in zip(lines, fonts):
        draw.text((w / 2, y), text, font=font, fill=MARKER, anchor="mt")
        y += font.size + gap


def _name_only(image, text: str) -> None:
    from PIL import ImageDraw

    _tape(image)
    draw = ImageDraw.Draw(image)
    w, h = image.size
    font = _fit(draw, text, "marker", int(0.86 * w), int(0.32 * h))
    draw.text((w / 2, h / 2), text, font=font, fill=MARKER, anchor="mm")


def _illegible(image, text: str, seed: int = 3) -> None:
    """A hurried cursive scrawl in marker: looped strokes (prolate cycloids) of varying height, smeared, with no
    readable letters."""
    from PIL import ImageDraw

    _tape(image)
    draw = ImageDraw.Draw(image)
    w, h = image.size
    rng = random.Random(seed + len(text))
    width = max(2, int(0.022 * h))
    for row, y_mid in enumerate((0.38 * h, 0.70 * h)):
        x = 0.07 * w + rng.uniform(0, 0.04) * w
        while x < 0.86 * w:
            loops = rng.randint(2, 6)   # a "word"
            step = rng.uniform(0.025, 0.04) * w
            points = []
            for i in range(loops * 16 + 1):
                t = i / 16
                r = (0.06 + 0.05 * math.sin(1.7 * t + rng.random())) * h * rng.uniform(0.8, 1.2)
                slant = 0.35 * r
                points.append((x + step * t + 0.6 * r * math.cos(2 * math.pi * t) + slant,
                               y_mid - r * math.sin(2 * math.pi * t) + 0.03 * h * math.sin(0.9 * t + row)))
            draw.line(points, fill=MARKER, width=width, joint="curve")
            if rng.random() < 0.5:   # an ascender or a t-bar
                x0 = x + rng.uniform(0.2, 0.8) * loops * step
                draw.line([(x0, y_mid + 0.02 * h), (x0 + 0.015 * w, y_mid - 0.2 * h)], fill=MARKER, width=width)
            x += loops * step + rng.uniform(0.04, 0.07) * w


def render(label: LabelSpec, container: str):
    """The label's texture as a PIL image (None for no label)."""
    from PIL import Image

    if label.kind == "none":
        return None
    width_m, height_m = band_size_m(container)
    size = (int(width_m * PIXELS_PER_M), int(height_m * PIXELS_PER_M))
    if label.kind == "printed" and container == "tube_50ml":
        image = Image.new("RGB", size, TAPE)
        _tape_printed(image, label.substance)
    elif label.kind == "printed":
        image = Image.new("RGB", size, "white")
        _printed(image, label.substance)
    elif label.kind == "name_only":
        image = Image.new("RGB", size, TAPE)
        _name_only(image, " ".join(label.text))
    else:
        image = Image.new("RGB", size, TAPE)
        _illegible(image, " ".join(label.text))
    return image


def texture_path(label: LabelSpec, container: str, directory: Path) -> Path | None:
    """Render the label into ``directory`` (once) and return the PNG's path."""
    if label.kind == "none":
        return None
    path = directory / f"label_{container}_{label.key}.png"
    if not path.exists():
        directory.mkdir(parents=True, exist_ok=True)
        render(label, container).save(path)
    return path


def main(argv=None) -> int:
    from .episodes import all_episodes

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    seen = set()
    for episode in all_episodes():
        vessel = episode.vessel
        key = (vessel.container, vessel.label.key)
        if key in seen or vessel.label.kind == "none":
            continue
        seen.add(key)
        texture_path(vessel.label, vessel.container, args.out)
    print(f"{len(seen)} labels in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
