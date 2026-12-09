"""Contact sheets must include accepted and rejected candidates."""

from __future__ import annotations

import base64
import io

from PIL import Image

from scripts.contact_sheet import SheetEntry, build_sheet, decode_thumbnail, entries_from_report


def _thumb(color: tuple[int, int, int]) -> str:
    buffer = io.BytesIO()
    Image.new("RGB", (64, 40), color).save(buffer, format="JPEG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def test_decode_thumbnail_roundtrip():
    image = decode_thumbnail(_thumb((10, 120, 200)))
    assert image is not None
    assert image.size == (64, 40)


def test_build_sheet_contains_all_decisions(tmp_path):
    entries = [
        SheetEntry("accepted", "Titanic at Cobh", Image.new("RGB", (80, 60), (0, 120, 0))),
        SheetEntry("uncertain", "Generic manuscript", Image.new("RGB", (80, 60), (150, 100, 0))),
        SheetEntry("rejected", "Modern cruise ship", Image.new("RGB", (80, 60), (120, 0, 0))),
    ]
    path = build_sheet(entries, tmp_path / "sheet.jpg", title="Test topic", columns=2)
    assert path is not None and path.exists()
    with Image.open(path) as sheet:
        assert sheet.width > 600
        assert sheet.height > 250


def test_entries_from_report_includes_rejected():
    report = {
        "topic": "Titanic",
        "accepted": [
            {"title": "Titanic", "provider": "wikimedia", "thumbnail_b64": _thumb((0, 120, 0))}
        ],
        "uncertain": [],
        "rejected": [
            {
                "title": "Cruise ship",
                "provider": "openverse",
                "rejection_reason": "subject_mismatch",
                "thumbnail_b64": _thumb((120, 0, 0)),
            }
        ],
    }
    entries = entries_from_report(report)
    assert [entry.decision for entry in entries] == ["accepted", "rejected"]
    assert "subject_mismatch" in entries[1].detail


def test_empty_entries_produce_no_sheet(tmp_path):
    assert build_sheet([], tmp_path / "none.jpg", title="empty") is None
