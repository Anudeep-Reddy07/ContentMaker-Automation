"""Representative frame extraction with FFmpeg.

Frames are sampled across the clip rather than at a single point, written as
JPEGs to a bounded temporary directory, and never loaded as a whole video into
memory.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

from core.logging import get_logger

logger = get_logger(__name__)

DEFAULT_MAX_DIMENSION = 512


@dataclass
class ExtractedFrame:
    timestamp_s: float
    path: Path


def sample_timestamps(
    duration_s: float, count: int, *, start_ratio: float = 0.05, end_ratio: float = 0.95
) -> list[float]:
    """Evenly distributed timestamps that avoid the very start/end of a clip."""
    if count <= 0 or duration_s <= 0:
        return []
    start = duration_s * start_ratio
    end = duration_s * end_ratio
    span = max(end - start, 0.1)
    if count == 1:
        return [round(start + span / 2, 3)]
    step = span / (count - 1)
    return [round(start + step * index, 3) for index in range(count)]


def extract_frames(
    video_path: Path,
    timestamps: list[float],
    out_dir: Path,
    *,
    max_dimension: int = DEFAULT_MAX_DIMENSION,
    threads: int = 1,
    timeout_s: float = 60.0,
) -> list[ExtractedFrame]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames: list[ExtractedFrame] = []
    scale = (
        f"scale='min({max_dimension},iw)':'min({max_dimension},ih)'"
        f":force_original_aspect_ratio=decrease"
    )
    for index, timestamp in enumerate(timestamps):
        target = out_dir / f"frame-{index:02d}.jpg"
        command = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-threads",
            str(max(1, threads)),
            "-ss",
            f"{timestamp:.3f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-vf",
            scale,
            "-q:v",
            "3",
            "-y",
            str(target),
        ]
        try:
            completed = subprocess.run(
                command, capture_output=True, text=True, timeout=timeout_s, check=False
            )
        except FileNotFoundError:  # pragma: no cover - environment issue
            logger.error("ffmpeg is not installed; cannot extract frames")
            return frames
        except subprocess.TimeoutExpired:
            logger.warning("ffmpeg timed out at %.2fs for %s", timestamp, video_path.name)
            continue
        if completed.returncode != 0 or not target.exists() or target.stat().st_size == 0:
            logger.debug(
                "frame extraction failed at %.2fs: %s", timestamp, completed.stderr.strip()[:200]
            )
            target.unlink(missing_ok=True)
            continue
        frames.append(ExtractedFrame(timestamp_s=float(timestamp), path=target))
    return frames
