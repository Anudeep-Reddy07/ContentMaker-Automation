"""Bounded segment extraction for long videos.

A 40-minute documentary can contain a useful 20-second shot, but downloading all
of it is wasteful and breaks the per-asset byte budget. FFmpeg can read a
byte-range segment directly over HTTP, so long sources are reduced to a bounded
window *before* analysis. The relevance gates are not changed: the sampled
frames are still scored by CLIP and must pass the same semantics as any other
asset.

The URL is validated (scheme, DNS, private-network addresses, every redirect
hop) before FFmpeg is invoked. FFmpeg writes at most ``max_bytes`` and only the
requested duration, so both the disk and time budgets stay bounded.
"""

from __future__ import annotations

import asyncio
import hashlib
import subprocess
from dataclasses import dataclass
from pathlib import Path

from core.exceptions import DownloadError, MediaValidationError
from core.logging import get_logger
from media.downloader import SafeDownloader

logger = get_logger(__name__)


@dataclass
class SegmentResult:
    path: Path
    url: str
    sha256: str
    size_bytes: int
    mime_type: str
    start_s: float
    requested_seconds: float


def segment_command(
    url: str,
    target: Path,
    *,
    start_s: float,
    duration_s: float,
    max_bytes: int,
    user_agent: str,
    read_timeout_s: float,
) -> list[str]:
    """Build the FFmpeg command (exposed separately so tests can assert it)."""
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin"]
    if url.startswith(("http://", "https://")):
        # These AVIO options only exist for network protocols.
        command += [
            "-user_agent",
            user_agent,
            "-rw_timeout",
            str(int(max(1.0, read_timeout_s) * 1_000_000)),
        ]
    command += [
        "-ss",
        f"{max(0.0, start_s):.3f}",
        "-i",
        url,
        "-t",
        f"{max(0.1, duration_s):.3f}",
        "-map",
        "0:v:0?",
        "-c",
        "copy",
        "-fs",
        str(max(1, max_bytes)),
        "-y",
        str(target),
    ]
    return command


async def extract_http_segment(
    downloader: SafeDownloader,
    url: str,
    *,
    out_dir: Path,
    start_s: float,
    duration_s: float,
    max_bytes: int,
    timeout_s: float = 180.0,
) -> SegmentResult:
    """Download a bounded, validated segment of a remote video."""
    await downloader.validate_url(url)
    final_url = await downloader.resolve_final_url(url)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix, mime = _suffix_and_mime(final_url)
    target = out_dir / (f"segment-{hashlib.sha256(final_url.encode()).hexdigest()[:16]}{suffix}")
    command = segment_command(
        final_url,
        target,
        start_s=start_s,
        duration_s=duration_s,
        max_bytes=max_bytes,
        user_agent=downloader.settings.app.user_agent,
        read_timeout_s=downloader.settings.http.read_timeout_s,
    )
    try:
        completed = await asyncio.to_thread(
            subprocess.run,
            command,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except FileNotFoundError as exc:  # pragma: no cover - environment issue
        raise MediaValidationError("ffmpeg is not installed; cannot cut a segment") from exc
    except subprocess.TimeoutExpired as exc:
        target.unlink(missing_ok=True)
        raise DownloadError("segment extraction timed out", detail=final_url[:200]) from exc

    if completed.returncode != 0 or not target.exists() or target.stat().st_size == 0:
        target.unlink(missing_ok=True)
        raise DownloadError(
            "segment extraction failed", detail=(completed.stderr or "").strip()[:300]
        )
    size = target.stat().st_size
    if size > max_bytes:
        target.unlink(missing_ok=True)
        raise DownloadError(f"segment exceeded {max_bytes // (1024 * 1024)} MB limit")

    return SegmentResult(
        path=target,
        url=final_url,
        sha256=_sha256_file(target),
        size_bytes=size,
        mime_type=mime,
        start_s=round(start_s, 3),
        requested_seconds=round(duration_s, 3),
    )


def _suffix_and_mime(url: str) -> tuple[str, str]:
    """Stream-copy keeps the source codec, so the container must match it."""
    path = url.split("?")[0].lower()
    if path.endswith(".webm"):
        return ".webm", "video/webm"
    if path.endswith((".ogv", ".ogg")):
        return ".ogv", "video/ogg"
    if path.endswith(".mov"):
        return ".mov", "video/quicktime"
    return ".mp4", "video/mp4"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
