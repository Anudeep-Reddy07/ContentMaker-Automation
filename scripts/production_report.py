"""Inspect measured media selection and decoded frames without changing sealed content."""

import html
import json
import subprocess
from pathlib import Path

from scripts.run_phase4 import write


def summarize(root):
    root = Path(root)
    rows = []
    for path in root.glob("research/media/*/provider_stats.json"):
        assets = []
        for file in path.parent.glob("*_media.json"):
            assets.extend(json.loads(file.read_text()))
        for stats in json.loads(path.read_text()):
            clips = [
                a
                for a in assets
                if a["media_type"] == "video" and a["provider"] == stats["provider"]
            ]
            rows.append(
                dict(
                    topic=path.parent.name,
                    provider=stats["provider"],
                    queries=stats["queries_sent"],
                    status=stats["status"],
                    videos=len(clips),
                    qualified_beyond_limit=sum(
                        a.get("rejection_reasons") == ["budget_exceeded"] for a in clips
                    ),
                    unevaluated=sum(a.get("semantic_score") is None for a in clips),
                    sampled_windows=[
                        dict(
                            id=a["candidate_id"],
                            window=a.get("clip_window"),
                            scores=[
                                {
                                    key: f.get(key)
                                    for key in (
                                        "timestamp_s",
                                        "clip_similarity",
                                        "subject_similarity",
                                        "negative_similarity",
                                        "subject_score",
                                    )
                                }
                                for f in a.get("frames", [])
                            ],
                        )
                        for a in clips
                    ],
                    downloaded=sum(a.get("download_status") == "downloaded" for a in clips),
                    accepted=sum(a["decision"] == "accepted" for a in clips),
                    rejections=[
                        a.get("rejection_reasons") for a in clips if a["decision"] != "accepted"
                    ],
                )
            )
    write(root / "media_selection_report.json", rows)
    if not (root / "chosen.txt").exists():
        return
    ident = (root / "chosen.txt").read_text().strip()
    release = root / "release"
    video = json.loads((root / "video" / ident / "video_package.json").read_text())
    audio = json.loads((root / "phase4" / ident / "audio_production_package.json").read_text())
    scenes = video["scene_plan"]
    clips = [s for s in scenes if s["media_type"] == "video"]
    seconds = sum(s["duration"] for s in clips)
    footage = dict(
        video_seconds=seconds,
        still_seconds=audio["duration"] - seconds,
        percentage=100 * seconds / audio["duration"],
        video_assets=len({s["media_id"] for s in clips}),
        still_assets=len({s["media_id"] for s in scenes if s["media_type"] == "image"}),
        windows=video.get("selections", []),
        fallback=None if clips else "No video selected by approved plan",
    )
    write(release / "video_footage_report.json", footage)
    frames = release / "selected_frames"
    frames.mkdir(exist_ok=True)
    points = {0, video["quality"]["decoded_frames"] - 1}
    points.update(int(30 * (s["start"] + s["end"]) / 2) for s in scenes)
    select = "+".join(f"eq(n\\,{n})" for n in sorted(points))
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(release / "short.mp4"),
            "-vf",
            f"select='{select}'",
            "-fps_mode",
            "passthrough",
            "-q:v",
            "2",
            str(frames / "sample-%02d.jpg"),
        ],
        check=True,
        timeout=90,
    )
    report = release / "report.html"
    original = report.read_text().split("<!-- production review -->")[0]
    report.write_text(
        original
        + "<!-- production review --><h2>Narration</h2>"
        + html.escape((release / "narration.txt").read_text())
        + '<img src="contact_sheet.jpg" alt="Decoded frames"><pre>'
        + html.escape(
            json.dumps(
                [footage, video["quality"], [(g["start"], g["text"]) for g in audio["subtitles"]]],
                indent=2,
                ensure_ascii=False,
            )
        )
        + "</pre>"
    )


if __name__ == "__main__":
    summarize("outputs")
