"""Draw captions from the exact aligned words. Layout never changes with active word."""

import math
import re
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ACCENT = "#ffdf44"


def bold_face():
    choices = (
        "/usr/share/fonts/truetype/lato/Lato-Black.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    )
    return next((p for p in choices if Path(p).is_file()), "DejaVuSans-Bold.ttf")


@lru_cache(maxsize=64)
def font(size, face):
    return ImageFont.truetype(face, size)


@lru_cache(maxsize=512)
def layout(words, face, width, max_lines):
    """Leave the right-hand controls clear. Balance two lines at a phrase break."""
    limit = width * 0.775
    for pt in range(round(width * 0.079), round(width * 0.04), -2):
        big = font(round(pt * 1.09), face)
        widths = [math.ceil(big.getlength(word)) for word in words]
        gap = round(pt * 0.265)
        candidates = []
        for split in range(1 if max_lines >= 2 else len(words), len(words) + 1):
            lines = [list(range(split))]
            if split != len(words):
                lines.append(list(range(split, len(words))))
            lengths = [sum(widths[i] for i in row) + gap * (len(row) - 1) for row in lines]
            if max(lengths) > limit:
                continue
            # Prefer a single line if the font is already large enough.
            score = 0 if len(lines) == 1 else 1 + abs(lengths[0] - lengths[-1]) / limit
            if len(lines) == 2 and words[split - 1].lower() in (
                "the",
                "a",
                "an",
                "of",
                "to",
                "for",
            ):
                score += 0.45
            candidates.append((score, lines, lengths))
        if candidates:
            _, lines, lengths = min(candidates)
            result = []
            for j, (row, length) in enumerate(zip(lines, lengths, strict=True)):
                x = width * 0.46 - length / 2
                for i in row:
                    result.append(
                        (round(x + widths[i] / 2), round((j - (len(lines) - 1) / 2) * pt * 1.19))
                    )
                    x += widths[i] + gap
            return pt, result
    raise ValueError("caption exceeds readable safe area")


@lru_cache(maxsize=384)
def glyph(text, pt, face, color):
    f = font(pt, face)
    stroke = max(2, round(pt * 0.075))
    offset = max(2, round(pt * 0.065))
    left, t, r, b = f.getbbox(text, anchor="ms", stroke_width=stroke + 1)
    layer = Image.new("RGBA", (r - left, b - t + offset))
    draw = ImageDraw.Draw(layer)
    draw.text(
        (-left, offset - t),
        text,
        font=f,
        fill="#080b10bb",
        anchor="ms",
        stroke_width=stroke,
        stroke_fill="#080b10bb",
    )
    draw.text(
        (-left, -t),
        text,
        font=f,
        fill=color,
        anchor="ms",
        stroke_width=stroke,
        stroke_fill="#10121b",
    )
    return layer, left, t


def caption(im, group, active, elapsed, face, color=ACCENT, *, y_fraction=0.665):
    """Pop selected beats only. Return the highlighted region for post-encode checks."""
    w, h = im.size
    if not 0.54 <= y_fraction <= 0.72:
        raise ValueError("caption position outside safe area")
    words = tuple(group["tokens"])
    pt, positions = layout(words, face, w, min(2, group["max_lines"]))
    highlight = None
    for j, ((cx, dy), word) in enumerate(zip(positions, words, strict=True)):
        accent = j == active
        strong = j in group["emphasis_indices"] or bool(
            re.search(r"\d|^(but|only|never|instead|yet)$", word, re.I)
        )
        # Rise and settle without delaying the highlight or moving adjacent words.
        factor = (
            (1.035, 1.09, 1.064, 1.035, 1.015)[elapsed] if strong and accent and elapsed < 5 else 1
        )
        layer, left, top = glyph(word, round(pt * factor), face, color if accent else "white")
        x, y = cx + left, round(h * y_fraction + pt * 0.33 + dy) + top
        if (
            x < w * 0.045
            or x + layer.width > w * 0.88
            or y < h * 0.445
            or y + layer.height > h * 0.804
        ):
            raise ValueError("caption glyph outside safe area")
        im.paste(layer, (x, y), layer)
        if accent:
            highlight = (x, y, x + layer.width, y + layer.height)
    if not highlight:
        raise ValueError("missing active caption word")
    return highlight
