"""Contact sheets for benchmark review.

Accepted, uncertain and rejected candidates are tiled into one JPEG per topic,
each labelled with rank/provider/decision. Accepted tiles get a green border,
uncertain amber and rejected red, so a reviewer can check both "did it accept
the right thing" and "did it reject the right thing" from a single image.

Usage:
    uv run python -m scripts.contact_sheet outputs/benchmark-<ts>
"""

from __future__ import annotations

import argparse
import base64
import io
import json
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from core.logging import get_logger

logger = get_logger("scripts.contact_sheet")

COLUMN_WIDTH = 340
THUMB_WIDTH = 320
THUMB_HEIGHT = 200
CAPTION_HEIGHT = 46
HEADER_HEIGHT = 54
PADDING = 10

COLORS = {
    "accepted": (23, 122, 62),
    "uncertain": (166, 106, 12),
    "rejected": (160, 40, 40),
    "pending": (90, 100, 110),
}


@dataclass
class SheetEntry:
    decision: str
    label: str
    image: Image.Image | None
    detail: str = ""


def slug(text: str, limit: int = 44) -> str:
    cleaned = "".join(ch if ch.isalnum() else "-" for ch in text.lower())
    while "--" in cleaned:
        cleaned = cleaned.replace("--", "-")
    return cleaned.strip("-")[:limit] or "topic"


def decode_thumbnail(payload: str | None) -> Image.Image | None:
    if not payload:
        return None
    try:
        raw = base64.b64decode(payload)
        with Image.open(io.BytesIO(raw)) as image:
            return image.convert("RGB")
    except Exception:
        return None


def entries_from_report(report: dict, *, max_rejected: int = 8) -> list[SheetEntry]:
    entries: list[SheetEntry] = []
    groups = (
        ("accepted", report.get("accepted", [])),
        ("uncertain", report.get("uncertain", [])),
        ("rejected", report.get("rejected", [])[:max_rejected]),
        ("rejected", report.get("rejected", [])[:0]),  # placeholder, never used
    )
    for decision, candidates in groups:
        for candidate in candidates:
            title = candidate.get("title") or candidate.get("media_url") or "untitled"
            label = _truncate(title, 46)
            detail = _detail_line(candidate, decision)
            entries.append(
                SheetEntry(
                    decision=decision,
                    label=label,
                    image=decode_thumbnail(candidate.get("thumbnail_b64")),
                    detail=detail,
                )
            )
    return [entry for entry in entries if entry.decision != "pending"]


def _detail_line(candidate: dict, decision: str) -> str:
    bits = [str(candidate.get("provider") or "?")]
    if candidate.get("rank"):
        bits.append(f"#{candidate['rank']}")
    if decision == "rejected":
        reason = candidate.get("rejection_reason") or ",".join(
            candidate.get("rejection_reasons") or []
        )
        bits.append(str(reason or "rejected")[:48])
    else:
        score = candidate.get("final_score")
        if score is not None:
            bits.append(f"{float(score):.2f}")
    provenance = (candidate.get("provenance") or {}).get("status")
    if provenance and provenance != "not_applicable":
        bits.append(provenance)
    return "  ".join(bits)


def _truncate(text: str, limit: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1] + "\u2026"


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def build_sheet(
    entries: list[SheetEntry],
    path: Path,
    *,
    title: str,
    columns: int = 4,
) -> Path | None:
    """Render entries into a single labelled JPEG."""
    if not entries:
        return None
    columns = max(1, min(columns, len(entries)))
    rows = (len(entries) + columns - 1) // columns
    cell_height = THUMB_HEIGHT + CAPTION_HEIGHT
    width = PADDING + columns * (COLUMN_WIDTH + PADDING)
    height = HEADER_HEIGHT + PADDING + rows * (cell_height + PADDING)
    sheet = Image.new("RGB", (width, height), (247, 248, 250))
    draw = ImageDraw.Draw(sheet)
    draw.text((PADDING, 16), _truncate(title, 90), fill=(20, 30, 40), font=_font(20))
    draw.text(
        (PADDING, 38),
        f"{sum(1 for e in entries if e.decision == 'accepted')} accepted, "
        f"{sum(1 for e in entries if e.decision == 'uncertain')} uncertain, "
        f"{sum(1 for e in entries if e.decision == 'rejected')} rejected shown",
        fill=(90, 100, 110),
        font=_font(12),
    )

    for index, entry in enumerate(entries):
        row, column = divmod(index, columns)
        x = PADDING + column * (COLUMN_WIDTH + PADDING)
        y = HEADER_HEIGHT + PADDING + row * (cell_height + PADDING)
        color = COLORS.get(entry.decision, COLORS["pending"])
        draw.rectangle([x, y, x + COLUMN_WIDTH, y + cell_height], fill=(255, 255, 255))
        draw.rectangle([x, y, x + COLUMN_WIDTH, y + cell_height], outline=color, width=3)

        if entry.image is not None:
            thumb = entry.image.copy()
            thumb.thumbnail((THUMB_WIDTH, THUMB_HEIGHT))
            offset_x = x + (COLUMN_WIDTH - thumb.width) // 2
            offset_y = y + (THUMB_HEIGHT - thumb.height) // 2
            sheet.paste(thumb, (offset_x, offset_y))
        else:
            draw.rectangle(
                [x + 8, y + 8, x + COLUMN_WIDTH - 8, y + THUMB_HEIGHT],
                fill=(238, 241, 245),
            )
            draw.text(
                (x + 16, y + THUMB_HEIGHT // 2 - 6),
                "no preview",
                fill=(120, 130, 140),
                font=_font(13),
            )

        draw.text(
            (x + 8, y + THUMB_HEIGHT + 4),
            _truncate(entry.label, 48),
            fill=(20, 30, 40),
            font=_font(12),
        )
        draw.text(
            (x + 8, y + THUMB_HEIGHT + 22),
            _truncate(entry.detail, 52),
            fill=color,
            font=_font(11),
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, format="JPEG", quality=86, optimize=True)
    return path


def generate_for_report(report_path: Path, out_dir: Path) -> Path | None:
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    entries = entries_from_report(report, max_rejected=8)
    if not entries:
        return None
    return build_sheet(
        entries,
        out_dir / f"contact-{slug(report.get('topic') or report_path.parent.name)}.jpg",
        title=report.get("topic") or report_path.parent.name,
    )


def generate_for_benchmark(directory: Path) -> list[Path]:
    """Generate one contact sheet per topic referenced by benchmark.json."""
    directory = Path(directory)
    payload_path = directory / "benchmark.json"
    if not payload_path.exists():
        return []
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    sheets_dir = directory / "sheets"
    produced: list[Path] = []
    for entry in payload.get("topics", []):
        run_dir = Path(entry.get("run_dir") or "")
        report_path = run_dir / "report.json"
        if not report_path.exists():
            continue
        sheet = generate_for_report(report_path, sheets_dir)
        if sheet is not None:
            produced.append(sheet)
    return produced


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build contact sheets for benchmark runs")
    parser.add_argument("directory", type=Path, help="benchmark directory or a run directory")
    parser.add_argument("--out", type=Path, default=None, help="output directory")
    args = parser.parse_args(argv)

    target = args.directory
    report = target / "report.json"
    if report.exists():
        out_dir = args.out or target
        sheet = generate_for_report(report, out_dir)
        print(sheet or "no entries")
        return 0
    produced = generate_for_benchmark(target)
    print(json.dumps({"sheets": [str(path) for path in produced]}, indent=2))
    return 0 if produced else 2


if __name__ == "__main__":
    raise SystemExit(main())
