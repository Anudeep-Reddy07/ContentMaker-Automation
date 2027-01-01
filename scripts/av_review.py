"""Inspect the decoded edit. Raw source motion is measured separately in scripts.shots."""

import itertools
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageColor


def sample_indexes(shots):
    return sorted(
        {
            n
            for s in shots
            for n in (
                s["start_frame"],
                s["start_frame"] + s["transition_frames"],
                (s["start_frame"] + s["end_frame"]) // 2,
                s["end_frame"] - 1,
            )
            if n < s["end_frame"]
        }
    )


def magnitudes(a, b):
    """Track visible texture, rejecting weak and unrecoverable matches."""
    points = cv2.goodFeaturesToTrack(a, 180, 0.006, 5)
    if points is None or len(points) < 4:
        return []
    forward, found, _ = cv2.calcOpticalFlowPyrLK(a, b, points, None, winSize=(15, 15), maxLevel=2)
    back, valid, _ = cv2.calcOpticalFlowPyrLK(b, a, forward, None, winSize=(15, 15), maxLevel=2)
    keep = (found * valid).ravel().astype(bool) & (
        np.linalg.norm(points - back, axis=2).ravel() < 1.25
    )
    return np.linalg.norm(points - forward, axis=2).ravel()[keep].tolist()


def motion(shot, gray, width, caption_min):
    # Ignore the transition and the entire region which can contain caption pixels.
    start = shot["start_frame"] + shot["transition_frames"]
    end = shot["end_frame"]
    # Keep the disclosure region out of both the motion and freeze measurement.
    # gray holds only the top 44% of the canvas. Use the full 9:16
    # height to mask the overlay at 10.8% of the encoded image.
    top = round(gray.shape[2] * 16 / 9 * 0.16) if shot.get("illustrative_label") else 0
    view = gray[start:end, top:caption_min]
    spans = []
    stride = min(6, len(view) - 1)
    if stride > 0:
        for n in range(0, len(view) - stride, stride):
            delta = magnitudes(view[n], view[n + stride])
            if delta:
                spans.append(np.percentile(delta, 65) * width / view.shape[2] * 30 / stride)
    longest = 0
    run = 0
    for a, b in itertools.pairwise(view):
        run = run + 1 if cv2.absdiff(a, b).mean() < 0.15 else 0
        longest = max(run, longest)
    return dict(
        measured_intervals=len(spans),
        motion_px_s=round(float(np.median(spans)), 2) if spans else None,
        near_duplicate_seconds=round(longest / 30, 3),
    )


def inspect_frames(path, shots, size, checks, color, output=None):
    """Read a bounded stream, compare visible active glyphs against their scheduled frames."""
    w, h = size
    count = shots[-1]["end_frame"]
    if count >= 1800 or count < 1:
        raise ValueError("frame duration outside allowed range")
    grid = 270, 480
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-xerror",
        "-i",
        str(path),
        "-an",
        "-vf",
        "scale=270:480",
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "-",
    ]
    # One luma plane, upper half only, under 100 MiB for 60 seconds.
    top = round(grid[1] * 0.44)
    gray = np.empty((count, top, grid[0]), np.uint8)
    accent = np.array(ImageColor.getrgb(color), dtype=np.int16)
    samples = sample_indexes(shots)
    frames = {}
    visible = set()
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        for n in range(count):
            data = proc.stdout.read(270 * 480 * 3)
            if len(data) != 270 * 480 * 3:
                raise ValueError("short decode during motion review")
            rgb = np.frombuffer(data, np.uint8).reshape(480, 270, 3)
            gray[n] = cv2.cvtColor(rgb[:top], cv2.COLOR_RGB2GRAY)
            if n in samples:
                frames[n] = Image.fromarray(rgb)
            if n in checks:
                token, (lft, t, r, b) = checks[n]
                region = rgb[
                    int(t * 480 / h) : int(b * 480 / h) + 1,
                    int(lft * 270 / w) : int(r * 270 / w) + 1,
                ]
                if np.any(np.max(np.abs(region.astype(np.int16) - accent), axis=2) < 80):
                    visible.add(token)
        if proc.stdout.read(1) or proc.wait(timeout=20):
            raise ValueError("unexpected decoded frame count")
    expected = {t for t, _ in checks.values()}
    if visible != expected:
        raise ValueError(f"missing visible word highlights: {sorted(expected - visible)}")
    stats = []
    # Three panels per row, one row per shot. Include a separate start if dissolving.
    sheet = Image.new("RGB", (270 * 3, 480 * len(shots)))
    for i, s in enumerate(shots):
        row = motion(s, gray, w, top)
        row.update(media_id=s["media_id"], start_frame=s["start_frame"], end_frame=s["end_frame"])
        stats.append(row)
        for j, n in enumerate(
            [
                min(s["start_frame"] + s["transition_frames"], s["end_frame"] - 1),
                (s["start_frame"] + s["end_frame"]) // 2,
                s["end_frame"] - 1,
            ]
        ):
            sheet.paste(frames[n], (270 * j, 480 * i))
    sheet.save((output or path.parent) / "shots.jpg", quality=93)
    return dict(
        shots=stats,
        highlighted_words=len(visible),
        motion_region="upper 44% of decoded frame, excluding transitions and top 16% on labeled shots",
        warnings=[
            f"Check low motion on shot {i + 1}"
            for i, row in enumerate(stats)
            if row["near_duplicate_seconds"] > 0.45
            or row["motion_px_s"] is None
            or row["motion_px_s"] < 8
        ],
    )


def baseline(root, out):
    """Reproduce legacy shot metrics using the actual MP4 and historical input geometry."""
    root = Path(root)
    topic = (root / "chosen.txt").read_text().strip()
    audio = json.loads((root / "phase4" / topic / "audio_production_package.json").read_text())
    mp4 = root / "release" / "short.mp4"
    plan = json.loads((root / "video" / topic / "video_package.json").read_text())
    if plan["schema_version"] != 1:
        raise ValueError("baseline requires legacy video")
    shots = []
    for s in audio["scenes"]:
        m = audio["media"][s["media_id"]]
        width, height = m["width"], m["height"]
        scale = min(1080 * 0.88 / width, 1920 * 0.56 / height)
        shots.append(
            dict(
                start_frame=round(s["start"] * 30),
                end_frame=round(s["end"] * 30),
                media_id=s["media_id"],
                transition_frames=round(s["transition"]["duration"] * 30),
                duration=s["duration"],
                base_area_pct=round(width * height * scale**2 / 1080 / 1920 * 100, 2),
            )
        )
    shots[-1]["end_frame"] = plan["quality"]["decoded_frames"]
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    stats = inspect_frames(mp4, shots, (1080, 1920), {}, "yellow", output=out)
    (out / "before.json").write_text(json.dumps(dict(plan=shots, stats=stats), indent=2))


if __name__ == "__main__":
    import sys

    baseline(*sys.argv[1:])
