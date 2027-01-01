"""Render a sealed narration and its approved visuals using CPU Pillow and FFmpeg."""

import argparse
import html
import json
import math
import os
import resource
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from core.config import load_config
from core.review import require_duration
from database.connection import Database
from media.licensing import classify_license
from scripts.av_review import inspect_frames, sample_indexes
from scripts.captions import ACCENT, bold_face, caption, font
from scripts.diversity import audit
from scripts.run_phase4 import handoff, readwav, sha, write
from scripts.shots import active_photo, cover, plan
from scripts.soundtrack import inspect_mix, mix
from storytelling.integrity import digest

FPS = 30
VERSION = 2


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


def transition(previous, current, shot, index):
    """Blend clean frames within the incoming shot. Never hold or blend captions."""
    frames = shot["transition_frames"]
    kind = shot["transition"]
    if kind not in ("cut", "zoom", "directional", "crossfade") or not 0 <= frames <= 6:
        raise ValueError("unknown transition or duration")
    if previous is None or index >= frames or kind == "cut":
        return current
    t = (index + 1) / frames
    t = t * t * (3 - 2 * t)
    w, h = current.size
    if kind == "zoom":
        margin = 0.036 * t
        previous = previous.resize(
            current.size,
            Image.Resampling.BICUBIC,
            (margin * w, margin * h, w * (1 - margin), h * (1 - margin)),
        )
    if kind == "directional":
        # Feathered reveal without sliding the subject out of frame.
        ramp = np.clip((t * 1.35 - np.arange(w) / w) * 255 / 0.35, 0, 255).astype(np.uint8)
        return Image.composite(
            current, previous, Image.fromarray(ramp.reshape(1, w)).resize(current.size)
        )
    return Image.blend(previous, current, t)


def visual(image, size, motion, progress, background):
    """Legacy diagnostic inset. The production compositor calls shots.cover."""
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
            im = active_photo(ImageOps.exif_transpose(source).convert("RGB"))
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
            "-threads",
            "2",
            "-i",
            str(path),
            "-an",
            "-vf",
            "fps=30,scale='min(2048,iw)':'min(2048,ih)':force_original_aspect_ratio=decrease",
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
                        0 < width <= 2048
                        and 0 < height <= 2048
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


def previous_score(db, topic):
    rows = db.query(
        """SELECT json_extract(payload, '$.video.soundtrack') AS score
           FROM production_status
           WHERE topic_id != ? AND status='script_ready'
             AND json_extract(payload, '$.video.status') = 'video_ready'
           ORDER BY CAST(json_extract(payload, '$.video.run_id') AS INTEGER) DESC LIMIT 1""",
        (topic,),
    )
    return rows[0]["score"] if rows else None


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
    if pkg.get("schema_version", 1) >= 2:
        if p.get("story_profile"):
            require_duration(pkg["quality"]["duration"])
            require_duration(pkg["quality"]["audio_duration"])
        if pkg["music"]["clean_sha256"] != a["audio_sha256"] or pkg["quality"]["edit"][
            "highlighted_words"
        ] != len(a["words"]):
            raise ValueError("invalid soundtrack or subtitle evidence")
        check_shots(pkg["selections"], a, frame(a["duration"]))
        if p.get("editorial_plan") and pkg["quality"].get("diversity") != audit(
            pkg["selections"],
            a["media"],
            pkg["quality"]["decoded_frames"],
            pkg["quality"]["edit"]["shots"],
        ):
            raise ValueError("changed visual timeline")
    return pkg


def check_shots(shots, audio, count):
    cursor = 0
    for shot in shots:
        asset = audio["media"][shot["media_id"]]
        if (
            shot["start_frame"] != cursor
            or shot["end_frame"] <= cursor
            or shot["kind"] != asset["media_type"]
            or shot["layout"] not in ("cover", "diagram")
            or abs(shot["duration"] - (shot["end_frame"] - cursor) / FPS) > 1e-6
        ):
            raise ValueError("invalid shot timing, source or composition")
        if shot["kind"] == "video":
            if use := asset.get("visual_use"):
                active = [
                    s
                    for s in audio["scenes"]
                    if frame(s["start"]) < shot["end_frame"] and frame(s["end"]) > cursor
                ]
                if (
                    [s["scene_id"] for s in active] != shot["scene_ids"]
                    or (
                        use["segments"]
                        and any(not set(s["segment_ids"]) <= set(use["segments"]) for s in active)
                    )
                    or abs(
                        shot["source_start"]
                        - shot["local_start"]
                        - (asset.get("analysis_window_start_s") or 0)
                    )
                    > 1e-6
                ):
                    raise ValueError("shot disagrees with approved beat or source time")
            if asset.get("activity_claims") and (
                not cursor
                or shot["depiction"] != "contextual"
                or not set(shot["claim_ids"]).intersection(asset["activity_claims"])
            ):
                raise ValueError("activity footage outside its approved context")
            start, span = asset.get("clip_window") or (
                0,
                asset.get("analysis_window_seconds") or asset["duration"],
            )
            if (
                shot["local_start"] < start
                or shot["local_start"] + shot["duration"] > start + span + 1e-6
            ):
                raise ValueError("shot outside approved source window")
        cursor = shot["end_frame"]
    if cursor != count:
        raise ValueError("incomplete visual coverage")
    if any(a.get("visual_use") for a in audio["media"].values()):
        audit(shots, audio["media"], count)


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
        mix_correlation=corr,
        decoded_frames=count,
    )


def render(source, root, out, db, size, face, color, run_id, caption_y=0.665):
    p = json.loads((source / "input_production_package.json").read_text())
    a = handoff(source, p, db)
    topic = p["topic_id"]
    status(db, topic, {"status": "video_rendering"})
    try:
        require_duration(a["duration"])
        timeline = intervals(a)
        count = frame(a["duration"])
        refs = []
        paths = {}
        for key, asset in a["media"].items():
            license_decision = classify_license(asset["license_name"], asset["license_url"])
            if not license_decision.allowed or (
                license_decision.requires_attribution and not asset.get("creator")
            ):
                raise ValueError("missing rights for shot source")
            paths[key] = media_path(root, asset)
        selections = plan(a, paths, topic=p["brief"]["topic"])
        check_shots(selections, a, count)
        write(out / "shots.json", selections)
        credits = {s["media_id"]: a["media"][s["media_id"]]["attribution_text"] for s in selections}
        checks = {}
        samples = set(sample_indexes(selections))
        samples.update(frame(g["words"][0]["start"]) for g in a["subtitles"])
        samples = {n for n in samples if 0 <= n < count}
        sheet = Image.new("RGB", (180 * 5, 320 * math.ceil(len(samples) / 5)))
        mp4 = out / "short.mp4"
        clean = source / "narration.wav"
        wav, music = mix(clean, out, p["brief"]["topic"], previous=previous_score(db, topic))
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
                for s in selections:
                    start, end = s["start_frame"], s["end_frame"]
                    path = paths[s["media_id"]]
                    previous = last
                    for i, image in enumerate(
                        images(path, s["kind"], end - start, s["local_start"])
                    ):
                        canvas = cover(image, size, s, i / max(1, end - start - 1), caption_y)
                        canvas = transition(previous, canvas, s, i)
                        if i == end - start - 1:
                            last = canvas.copy()
                        n = start + i
                        if s.get("illustrative_label"):
                            draw = ImageDraw.Draw(canvas)
                            draw.text(
                                (round(size[0] * 0.075), round(size[1] * 0.108)),
                                "Illustrative footage",
                                font=font(round(size[0] * 0.034), face),
                                fill="white",
                                stroke_fill="#11161d",
                                stroke_width=max(1, round(size[0] * 0.003)),
                            )
                        if n in timeline:
                            group, j, elapsed = timeline[n]
                            box = caption(
                                canvas, group, j, elapsed, face, color, y_fraction=caption_y
                            )
                            checks[n] = (group["words"][j]["token_id"], box)
                        refs.append(np.asarray(canvas.resize((90, 160))).astype(np.int16))
                        enc.stdin.write(canvas.tobytes())
            finally:
                enc.stdin.close()
            if enc.wait(timeout=90):
                raise ValueError("video encoding failed")
        metrics = qc(mp4, size, count, a, wav, refs)
        require_duration(metrics["duration"])
        require_duration(metrics["audio_duration"])
        metrics["mix"] = inspect_mix(mp4, clean, wav)
        metrics["edit"] = inspect_frames(mp4, selections, size, checks, color)
        if p.get("editorial_plan"):
            metrics["diversity"] = audit(
                selections, a["media"], metrics["decoded_frames"], metrics["edit"]["shots"]
            )
            write(out / "visual_diversity.json", metrics["diversity"])
        if metrics["edit"]["highlighted_words"] != len(a["words"]):
            raise ValueError("word coverage mismatch in output")
        metrics["edit"]["max_quantization_ms"] = round(
            max(frame(w[k]) / FPS - w[k] for w in a["words"] for k in ("start", "end")) * 1000, 2
        )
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
            credit_note="Vertically reframed with motion and captions. Source audio excluded.",
            music=music,
            caption_y=caption_y,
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
                soundtrack=music["title"],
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
    parser.add_argument("--font", default=bold_face())
    parser.add_argument("--color", default=ACCENT)
    parser.add_argument("--caption-y", type=float, default=0.665)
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
                args.caption_y,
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
