"""Technical validation and media sniffing tests."""

from __future__ import annotations

import pytest

from core.exceptions import MediaValidationError
from media.validator import sniff_mime, validate_image, validate_video


def test_sniff_mime_types():
    assert sniff_mime(b"\xff\xd8\xff\xe0") == "image/jpeg"
    assert sniff_mime(b"\x89PNG\r\n\x1a\n") == "image/png"
    assert sniff_mime(b"GIF89a") == "image/gif"
    assert sniff_mime(b"RIFF\x00\x00\x00\x00WEBP") == "image/webp"
    assert sniff_mime(b"\x00\x00\x00\x18ftypmp42") == "video/mp4"
    assert sniff_mime(b"\x1a\x45\xdf\xa3") == "video/webm"
    assert sniff_mime(b"OggS\x00\x02\x00\x00") == "video/ogg"
    assert sniff_mime(b"<html>") is None


def test_valid_image_passes(config, sharp_image):
    info = validate_image(sharp_image, config.settings)
    assert info.width == 1280
    assert info.mime_type == "image/jpeg"


def test_corrupted_image_rejected(config, corrupted_image):
    with pytest.raises(MediaValidationError):
        validate_image(corrupted_image, config.settings)


def test_low_resolution_rejected(config, tiny_image):
    with pytest.raises(MediaValidationError, match="resolution"):
        validate_image(tiny_image, config.settings)


def test_extreme_aspect_ratio_rejected(config, tmp_path):
    from PIL import Image

    path = tmp_path / "wide.png"
    Image.new("RGB", (4000, 800), (10, 10, 10)).save(path)
    config.settings.validation.max_aspect_ratio = 3.0
    with pytest.raises(MediaValidationError, match="aspect"):
        validate_image(path, config.settings)


def test_landscape_is_not_rejected_for_orientation(config, sharp_image):
    info = validate_image(sharp_image, config.settings)
    assert info.width > info.height


def test_video_probe(config, sample_video):
    info = validate_video(sample_video, config.settings)
    assert 1.5 <= info.duration <= 3.0
    assert info.width == 640
    assert info.codec in {"h264", "vp9", "av1"}


def test_video_duration_limit(config, sample_video):
    config.settings.download.max_video_duration_s = 1.0
    with pytest.raises(MediaValidationError, match="too long"):
        validate_video(sample_video, config.settings)


def test_non_media_file_rejected(config, tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("hello", encoding="utf-8")
    with pytest.raises(MediaValidationError):
        validate_image(path, config.settings)
