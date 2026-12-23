"""Render a sealed narration and its approved visuals using CPU Pillow and FFmpeg."""

import argparse
import html
import json
import math
import os
import resource
import subprocess
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps

from core.config import load_config
from database.connection import Database
from scripts.run_phase4 import handoff, readwav, sha, write
from storytelling.integrity import digest

FPS = 30
VERSION = 1


def frame(seconds):
    return math.ceil(seconds * FPS - 1e-8)


def intervals(audio):
    result = {}
    for group in audio["subtitles"]:
        for i, word in enumerate(group["words"]):
            start, stop = frame(word["start"]), frame(word["end"])
            if stop <= start or any(n in result for n in range(start, stop)):
                raise ValueError("caption overlap or word shorter than a display frame")
            for n in range(start, stop):
                result[n] = group, i, n - start
    if [w["display"] for g in audio["subtitles"] for w in g["words"]] != [
        w["display"] for w in audio["words"]
    ]:
        raise ValueError("incomplete caption coverage")
    return result


@lru_cache(maxsize=32)
def font(size, face):
    return ImageFont.truetype(face, size)


def caption(im, group, active, elapsed, face, color):
    w, h = im.size
    size = round(w * 0.061)
    words = group["tokens"]
    for pt in range(size, size // 2, -1):
        normal, big = font(pt, face), font(round(pt * 1.08), face)
        widths = [math.ceil(big.getlength(word)) + 4 for word in words]
        gap = round(pt * 0.26)
        lines = [[]]
        for i, width in enumerate(widths):
            if lines[-1] and sum(widths[j] + gap for j in lines[-1]) + width > w * 0.82:
                lines.append([])
            lines[-1].append(i)
        if len(lines) <= group["max_lines"] and max(widths) <= w * 0.82:
            break
    else:
        raise ValueError("caption exceeds safe layout")
    draw = ImageDraw.Draw(im)
    for row, line in enumerate(lines):
        x = (w - sum(widths[j] for j in line) - gap * (len(line) - 1)) / 2
        y = h * 0.725 + (row - (len(lines) - 1) / 2) * pt * 1.35
        for j in line:
            selected = j == active
            face_now = (
                big if selected and elapsed < 3 and j in group["emphasis_indices"] else normal
            )
            draw.text(
                (x + widths[j] / 2, y),
                words[j],
                anchor="mm",
                font=face_now,
                fill=color if selected else "white",
                stroke_fill="#10131b",
                stroke_width=max(2, pt // 16),
            )
            x += widths[j] + gap


def visual(image, size, motion, progress, background):
    w, h = size
    t = progress * progress * (3 - 2 * progress)
    preset = motion["preset"]
    scale = min(max(motion["max_scale"] - 1, 0), 0.08)
    travel = min(max(motion["pan_fraction"], 0), 0.04)
    zoom = 1 + scale * (t if preset == "push_in" else 1 - t if preset == "pull_out" else 0)
    ratio = min(w * 0.88 / image.width, h * 0.56 / image.height) * zoom
    fg = image.resize(
        (max(1, round(image.width * ratio)), max(1, round(image.height * ratio))),
        Image.Resampling.LANCZOS,
    )
    x = w * (0.5 + ((2 * t - 1) * travel if preset == "pan_horizontal" else 0))
    y = h * (0.42 + ((2 * t - 1) * travel if preset == "pan_vertical" else 0))
    canvas = background.copy()
    canvas.paste(fg, (round(x - fg.width / 2), round(y - fg.height / 2)))
    return canvas


def media_path(root, m):
    if (
        m["license_status"] != "verified"
        or m["decision"] != "accepted"
        or not m["attribution_text"]
    ):
        raise ValueError("invalid media approval")
    path = (root / m["artifact_path"]).resolve()
    if (
        not path.is_relative_to(root.resolve())
        or not path.is_file()
        or sha(path) != m["content_sha256"]
    ):
        raise ValueError("missing or altered media: " + m["candidate_id"])
    return path


def clip_start(asset, duration):
    frames = asset.get("frame_evidence", [])
    if not frames:
        return 0.0
    best = max(frames, key=lambda f: f["subject_score"] + f["semantic_score"] + f["quality_score"])
    if asset.get("clip_window"):
        start, length = asset["clip_window"]
        if duration > length:
            raise ValueError("scene longer than visually verified clip")
        return max(start, min(best["timestamp_s"] - duration / 2, start + length - duration))
    available = asset.get("analysis_window_seconds") or asset.get("duration") or duration
    return max(0, min(best["timestamp_s"] - duration / 2, available - duration - 0.1))


def images(path, media_type, count, offset=0):
    if media_type == "image":
        with Image.open(path) as source:
            im = ImageOps.exif_transpose(source).convert("RGB")
            im.thumbnail((2048, 2048))
            for _ in range(count):
                yield im
    else:
        # FFmpeg applies rotation metadata and converts variable-rate footage to CFR.
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-ss",
            str(offset),
            "-i",
            str(path),
            "-an",
            "-vf",
            "fps=30,scale=1080:1080:force_original_aspect_ratio=decrease",
            "-frames:v",
            str(count),
            "-pix_fmt",
            "rgb24",
            "-c:v",
            "ppm",
            "-f",
            "image2pipe",
            "-",
        ]
        with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
            try:
                for _ in range(count):
                    if proc.stdout.readline(16).strip() != b"P6":
                        raise ValueError("source video insufficient or corrupt")
                    width, height = map(int, proc.stdout.readline(32).split())
                    if not (
                        0 < width <= 1080
                        and 0 < height <= 1080
                        and proc.stdout.readline(16).strip() == b"255"
                    ):
                        raise ValueError("invalid decoded dimensions")
                    data = proc.stdout.read(width * height * 3)
                    if len(data) != width * height * 3:
                        raise ValueError("source video insufficient or corrupt")
                    yield Image.frombytes("RGB", (width, height), data)
            finally:
                proc.stdout.close()
                proc.terminate()


def status(db, topic, record):
    with db.cursor() as c:
        row = c.execute(
            "SELECT payload FROM production_status WHERE topic_id=?", (topic,)
        ).fetchone()
        payload = json.loads(row["payload"])
        payload["video"] = record
        c.execute(
            "UPDATE production_status SET payload=? WHERE topic_id=?", (json.dumps(payload), topic)
        )


def video_handoff(out, source, db):
    p = json.loads((source / "input_production_package.json").read_text())
    a = handoff(source, p, db)
    pkg = json.loads((out / "video_package.json").read_text())
    record = json.loads(
        db.query("SELECT payload FROM production_status WHERE topic_id=?", (p["topic_id"],))[0][
            "payload"
        ]
    )["video"]
    if (
        record["status"] != "video_ready"
        or record["seal"] != digest(pkg)
        or pkg["audio_digest"] != digest(a)
        or pkg["sha256"] != sha(out / "short.mp4")
    ):
        raise ValueError("invalid video approval")
    return pkg


def narration_correlation(original, decoded):
    """MP4 edit lists can round the 48 kHz tail to milliseconds. Only lose silence."""
    overlap = min(len(original), len(decoded))
    tail = original[overlap:]
    if not overlap or len(tail) > 48 or (len(tail) and np.max(np.abs(tail.astype(float))) > 32):
        raise ValueError("truncated encoded narration")
    return float(np.corrcoef(original[:overlap], decoded[:overlap])[0, 1])


def qc(mp4, size, count, audio, wav, reference):
    probe = json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(mp4)],
            timeout=30,
        )
    )
    v, s = probe["streams"]
    if (
        (v["width"], v["height"]) != size
        or v["codec_name"] != "h264"
        or v["pix_fmt"] != "yuv420p"
        or v["avg_frame_rate"] != "30/1"
        or int(v["nb_frames"]) != count
        or s["codec_name"] != "aac"
        or float(probe["format"]["duration"]) >= 60
        or abs(float(s["duration"]) - audio["duration"]) > 0.025
        or abs(float(v["duration"]) - audio["duration"]) > 1 / FPS
    ):
        raise ValueError("stream metadata or duration mismatch")
    cmd = ["ffmpeg", "-v", "error", "-xerror", "-i", str(mp4)]
    raw = subprocess.check_output(
        [*cmd, "-vn", "-ac", "1", "-ar", "48000", "-f", "s16le", "-"], timeout=60
    )
    original = readwav(wav)
    decoded = np.frombuffer(raw, dtype="<i2")[: len(original)]
    corr = narration_correlation(original, decoded)
    if not corr > 0.97:
        raise ValueError("encoded narration differs from master")
    pixels = subprocess.check_output(
        [*cmd, "-an", "-vf", "scale=90:160", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"],
        timeout=120,
    )
    frames = np.frombuffer(pixels, np.uint8).reshape(count, 160, 90, 3)
    for n, im in enumerate(reference):
        if frames[n].max() < 40 or np.abs(frames[n].astype(float) - im).mean() > 12:
            raise ValueError(f"unexpected encoded frame {n}")
    return dict(
        duration=float(v["duration"]),
        audio_duration=float(s["duration"]),
        audio_correlation=corr,
        decoded_frames=count,
    )


def render(source, root, out, db, size, face, color, run_id):
    p = json.loads((source / "input_production_package.json").read_text())
    a = handoff(source, p, db)
    topic = p["topic_id"]
    status(db, topic, {"status": "video_rendering"})
    try:
        timeline = intervals(a)
        count = frame(a["duration"])
        refs = []
        selections = []
        credits = {}
        samples = {0, count - 1, count // 2}
        for scene in a["scenes"]:
            samples.update([frame(scene["start"]), max(0, frame(scene["end"]) - 1)])
        samples.update(frame(g["words"][0]["start"]) for g in a["subtitles"])
        sheet = Image.new("RGB", (180 * 5, 320 * math.ceil(len(samples) / 5)))
        mp4 = out / "short.mp4"
        wav = source / "narration.wav"
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{size[0]}x{size[1]}",
            "-r",
            "30",
            "-i",
            "-",
            "-i",
            str(wav),
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-c:v",
            "libx264",
            "-threads",
            "2",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-vf",
            "scale=out_color_matrix=bt709",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            "-movflags",
            "+faststart",
            str(mp4),
        ]
        last = None
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
            try:
                for s in a["scenes"]:
                    start, end = frame(s["start"]), frame(s["end"])
                    m = a["media"][s["media_id"]]
                    path = media_path(root, m)
                    credits[s["media_id"]] = m["attribution_text"]
                    bg = None
                    previous = last
                    duration = (end - start) / FPS
                    offset = clip_start(m, duration)
                    selections.append(
                        dict(
                            media_id=s["media_id"],
                            kind=m["media_type"],
                            duration=duration,
                            local_start=offset,
                            source_start=(m.get("analysis_window_start_s") or 0) + offset,
                        )
                    )
                    for i, image in enumerate(images(path, m["media_type"], end - start, offset)):
                        if bg is None:
                            backdrop = ImageOps.fit(image, (135, 240)).filter(
                                ImageFilter.GaussianBlur(12)
                            )
                            bg = ImageEnhance.Brightness(backdrop).enhance(0.38).resize(size)
                        canvas = visual(image, size, s["motion"], i / max(1, end - start - 1), bg)
                        blend = frame(s["transition"]["duration"])
                        if (
                            previous is not None
                            and s["transition"]["preset"] == "crossfade"
                            and i < blend
                        ):
                            canvas = Image.blend(previous, canvas, (i + 1) / blend)
                        last = canvas.copy() if i == end - start - 1 else last
                        n = start + i
                        if n in timeline:
                            caption(canvas, *timeline[n], face, color)
                        draw = ImageDraw.Draw(canvas)
                        if m.get("context_only"):
                            draw.text(
                                (size[0] / 2, size[1] * 0.12),
                                "Illustrative footage",
                                font=font(round(size[0] * 0.034), face),
                                anchor="mm",
                                fill="white",
                                stroke_width=2,
                                stroke_fill="black",
                            )
                        credit = s["attribution"]
                        f = font(round(size[0] * 0.023), face)
                        while f.getlength(credit) > size[0] * 0.84 and f.size > 9:
                            f = font(f.size - 1, face)
                        draw.text(
                            (size[0] / 2, size[1] * 0.84),
                            credit,
                            font=f,
                            anchor="mm",
                            fill="#e0e2e7",
                            stroke_width=1,
                            stroke_fill="#111111",
                        )
                        refs.append(np.asarray(canvas.resize((90, 160))).astype(np.int16))
                        enc.stdin.write(canvas.tobytes())
            finally:
                enc.stdin.close()
            if enc.wait(timeout=90):
                raise ValueError("video encoding failed")
        metrics = qc(mp4, size, count, a, wav, refs)
        # Extract review frames from the encoded file, not the compositor.
        select = "+".join(f"eq(n\\,{n})" for n in sorted(samples))
        raw = subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(mp4),
                "-vf",
                f"select='{select}',scale=180:320",
                "-fps_mode",
                "passthrough",
                "-pix_fmt",
                "rgb24",
                "-f",
                "rawvideo",
                "-",
            ],
            timeout=60,
        )
        for j in range(len(samples)):
            stride = 180 * 320 * 3
            sheet.paste(
                Image.frombytes("RGB", (180, 320), raw[j * stride : (j + 1) * stride]),
                ((j % 5) * 180, (j // 5) * 320),
            )
        sheet.save(out / "frames.jpg", quality=92)
        pkg = dict(
            selections=selections,
            schema_version=VERSION,
            topic_id=topic,
            audio_digest=digest(a),
            sha256=sha(mp4),
            file="short.mp4",
            size_bytes=mp4.stat().st_size,
            dimensions=size,
            fps=FPS,
            quality=metrics,
            credits=credits,
            credit_note="Reframed with background extension, motion and captions.",
            scene_plan=a["scenes"],
            subtitles=a["subtitles"],
            font=Path(face).name,
            active_color=color,
            run_id=run_id,
        )
        write(out / "video_package.json", pkg)
        (out / "report.html").write_text(
            '<meta charset=utf-8><title>Render review</title><video width="360" controls src="short.mp4"></video><p>'
            + html.escape(p["narration"])
            + '</p><img src="frames.jpg" alt="Decoded video frames"><pre>'
            + html.escape(json.dumps(pkg, indent=2))
            + "</pre>"
        )
        status(
            db,
            topic,
            dict(
                status="video_ready",
                seal=digest(pkg),
                run_id=run_id,
                sha256=pkg["sha256"],
                duration=metrics["duration"],
                audio_digest=digest(a),
            ),
        )
        video_handoff(out, source, db)
    except Exception as exc:
        status(db, topic, dict(status="video_deferred", reason=str(exc)))
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("media_root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--font", default="/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
    parser.add_argument("--color", default="#85ede3")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    try:
        with Database(load_config().database_path) as db:
            render(
                args.source,
                args.media_root,
                args.out,
                db,
                (540, 960) if args.preview else (1080, 1920),
                args.font,
                args.color,
                os.getenv("GITHUB_RUN_ID", "local"),
            )
    except Exception as exc:
        (args.out / "failure.txt").write_text(str(exc))
        raise
    finally:
        write(
            args.out / "performance.json",
            dict(
                seconds=time.monotonic() - started,
                self_peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                child_peak_rss=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
            ),
        )


if __name__ == "__main__":
    main()
