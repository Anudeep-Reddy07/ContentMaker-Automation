"""Technical validation of downloaded media.

Images are validated with Pillow (decode + re-encode safety check, dimensions,
aspect ratio). Videos are validated with FFprobe. Landscape media is *not*
rejected for being landscape: vertical cropping suitability is scored later.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from core.config import Settings
from core.exceptions import MediaValidationError
from core.logging import get_logger

logger = get_logger(__name__)

MIME_BY_FORMAT = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp",
    "GIF": "image/gif",
    "MPO": "image/jpeg",
}

EXTENSION_BY_MIME = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
    "image/gif": ".gif",
    "video/mp4": ".mp4",
    "video/webm": ".webm",
    "video/ogg": ".ogv",
    "video/quicktime": ".mov",
}

SUPPORTED_VIDEO_CODECS = {"h264", "vp8", "vp9", "av1", "hevc", "mpeg4", "theora"}


class LongVideoError(MediaValidationError):
    """Raised when a valid video exceeds the full-analysis duration limit.

    The pipeline catches this and retries with a bounded segment instead of
    rejecting the asset outright.
    """

    def __init__(self, duration: float, limit: float) -> None:
        super().__init__(
            f"video is too long ({duration:.1f}s, limit {limit:.1f}s); "
            "a bounded segment can be analysed instead"
        )
        self.duration = duration
        self.limit = limit


def extension_for_mime(mime: str) -> str | None:
    return EXTENSION_BY_MIME.get(mime)


def sniff_mime(head: bytes) -> str | None:
    """Detect media type from magic bytes; never trusts the header alone."""
    if head.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if head.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp"
    if head[4:8] == b"ftyp":
        brand = head[8:12]
        if brand in {b"qt  "}:
            return "video/quicktime"
        if brand in {b"avif", b"avis"}:
            return "image/avif"
        return "video/mp4"
    if head.startswith(b"\x1a\x45\xdf\xa3"):
        return "video/webm"
    if head.startswith(b"OggS"):
        # Ogg Theora is common for public-domain NASA footage on Commons.
        # Audio-only Ogg is rejected later: ffprobe finds no video stream.
        return "video/ogg"
    if head.startswith(b"%PDF"):
        return "application/pdf"
    return None


@dataclass
class ImageInfo:
    width: int
    height: int
    format: str
    mime_type: str
    mode: str

    @property
    def pixels(self) -> int:
        return self.width * self.height


@dataclass
class VideoInfo:
    width: int
    height: int
    duration: float
    codec: str
    size_bytes: int
    fps: float | None = None


def validate_image(path: Path, settings: Settings) -> ImageInfo:
    validation = settings.validation
    limit = settings.download
    try:
        with Image.open(path) as probe:
            probe.verify()  # detects truncated/corrupt files
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise MediaValidationError(f"corrupted or unsupported image: {exc}") from exc

    try:
        with Image.open(path) as image:
            image.load()
            width, height = image.size
            fmt = (image.format or "").upper()
            mode = image.mode
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise MediaValidationError(f"image failed to decode: {exc}") from exc

    mime = MIME_BY_FORMAT.get(fmt)
    if mime is None:
        raise MediaValidationError(f"unsupported image format {fmt or 'unknown'}")
    if width < limit.min_image_width or height < limit.min_image_height:
        raise MediaValidationError(
            f"resolution {width}x{height} below minimum "
            f"{limit.min_image_width}x{limit.min_image_height}"
        )
    if width * height > validation.max_pixels:
        raise MediaValidationError(f"image has too many pixels ({width}x{height})")
    aspect = width / height if height else 0
    if aspect > validation.max_aspect_ratio or aspect < validation.min_aspect_ratio:
        raise MediaValidationError(f"extreme aspect ratio {aspect:.2f}:1")
    return ImageInfo(width=width, height=height, format=fmt, mime_type=mime, mode=mode)


def probe_video(path: Path) -> dict:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=60, check=False)
    except FileNotFoundError as exc:  # pragma: no cover - environment issue
        raise MediaValidationError("ffprobe is not installed") from exc
    except subprocess.TimeoutExpired as exc:
        raise MediaValidationError("ffprobe timed out") from exc

    if completed.returncode != 0:
        raise MediaValidationError(f"ffprobe failed: {completed.stderr.strip()[:300]}")
    try:
        return json.loads(completed.stdout)
    except ValueError as exc:
        raise MediaValidationError("ffprobe returned invalid JSON") from exc


def validate_video(path: Path, settings: Settings) -> VideoInfo:
    probe = probe_video(path)
    streams = [s for s in probe.get("streams", []) if s.get("codec_type") == "video"]
    if not streams:
        raise MediaValidationError("no video stream found")
    stream = streams[0]
    width = int(stream.get("width") or 0)
    height = int(stream.get("height") or 0)
    codec = (stream.get("codec_name") or "").lower()

    if codec and codec not in SUPPORTED_VIDEO_CODECS:
        raise MediaValidationError(f"unsupported video codec {codec}")

    duration = _first_float(stream.get("duration"), probe.get("format", {}).get("duration"))
    if duration is None or duration <= 0:
        raise MediaValidationError("video duration could not be determined")

    limit = settings.download
    if duration < limit.min_video_duration_s:
        raise MediaValidationError(f"video is too short ({duration:.1f}s)")
    if duration > limit.max_video_duration_s:
        raise LongVideoError(duration, limit.max_video_duration_s)
    if width < limit.min_video_width or height < limit.min_video_height:
        raise MediaValidationError(f"video resolution {width}x{height} is too low")

    fps = None
    rate = stream.get("avg_frame_rate") or stream.get("r_frame_rate")
    if isinstance(rate, str) and "/" in rate:
        numerator, _, denominator = rate.partition("/")
        try:
            denom = float(denominator)
            fps = float(numerator) / denom if denom else None
        except ValueError:
            fps = None

    size = path.stat().st_size
    return VideoInfo(
        width=width, height=height, duration=duration, codec=codec, size_bytes=size, fps=fps
    )


def _first_float(*values: object) -> float | None:
    for value in values:
        try:
            if value is None:
                continue
            return float(value)
        except (TypeError, ValueError):
            continue
    return None
