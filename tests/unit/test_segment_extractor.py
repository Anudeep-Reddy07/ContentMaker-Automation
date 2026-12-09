"""Bounded long-video handling: no silent rejection of useful long sources."""

from __future__ import annotations

import shutil
import subprocess

import pytest

from core.config import load_config
from media.segment_extractor import _suffix_and_mime, segment_command
from media.validator import LongVideoError, validate_video

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


def _make_video(path, seconds: int = 4) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=size=640x360:rate=24:duration={seconds}",
            "-pix_fmt",
            "yuv420p",
            "-c:v",
            "libx264",
            "-y",
            str(path),
        ],
        check=True,
        capture_output=True,
    )


def test_segment_command_is_bounded(tmp_path):
    command = segment_command(
        "https://cdn.example.org/long.mp4",
        tmp_path / "out.mp4",
        start_s=12.5,
        duration_s=120,
        max_bytes=10 * 1024 * 1024,
        user_agent="test-agent",
        read_timeout_s=30,
    )
    joined = " ".join(command)
    assert "-ss 12.500" in joined
    assert "-t 120.000" in joined
    assert "-fs" in command
    assert command[command.index("-fs") + 1] == str(10 * 1024 * 1024)
    assert "-c copy" in joined


def test_local_segment_cut_yields_shorter_clip(tmp_path):
    source = tmp_path / "long.mp4"
    _make_video(source, seconds=4)
    segment = tmp_path / "segment.mp4"
    command = segment_command(
        str(source),
        segment,
        start_s=1.0,
        duration_s=2.0,
        max_bytes=10 * 1024 * 1024,
        user_agent="test",
        read_timeout_s=30,
    )
    subprocess.run(command, check=True, capture_output=True)
    settings = load_config().settings
    info = validate_video(segment, settings)
    assert 1.5 <= info.duration <= 2.6


def test_long_video_raises_recoverable_error(tmp_path):
    source = tmp_path / "long.mp4"
    _make_video(source, seconds=4)
    settings = load_config().settings
    settings.download.max_video_duration_s = 2.0
    with pytest.raises(LongVideoError) as excinfo:
        validate_video(source, settings)
    assert excinfo.value.duration > 2.0
    assert "bounded segment" in str(excinfo.value)


def test_segment_container_matches_stream_copy_codec():
    """Stream copy cannot put Theora/VP8 into MP4; the container is preserved."""
    assert _suffix_and_mime("https://x/y.webm") == (".webm", "video/webm")
    assert _suffix_and_mime("https://x/y.ogv") == (".ogv", "video/ogg")
    assert _suffix_and_mime("https://x/y.ogg?x=1") == (".ogv", "video/ogg")
    assert _suffix_and_mime("https://x/y.mp4") == (".mp4", "video/mp4")


def test_short_video_still_validates(tmp_path):
    source = tmp_path / "short.mp4"
    _make_video(source, seconds=3)
    settings = load_config().settings
    settings.download.max_video_duration_s = 10.0
    info = validate_video(source, settings)
    assert info.duration > 2.0
