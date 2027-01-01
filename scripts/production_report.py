"""Inspect measured media selection and decoded frames without changing sealed content."""

import html
import json
import re
import shutil
import subprocess
from pathlib import Path

from scripts.run_phase4 import write


def write_review(release, footage=None, subtitles=()):
    """Rebuild only the review page from the existing package, also on a resumed run."""
    pkg = json.loads((release / "publishing_package.json").read_text())
    cover = pkg["thumbnail"]
    if not re.fullmatch(r"thumbnail-[1-9][0-9]*\.jpg", cover):
        raise ValueError("invalid local cover filename")

    def esc(value):
        return html.escape(str(value))

    def details(title, data):
        text = esc(json.dumps(data, indent=2, ensure_ascii=False))
        return f"<details><summary>{title}</summary><pre>{text}</pre></details>"

    meta = pkg["metadata"]
    findings = {k: pkg[k] for k in ("technical", "factual_audit", "editorial", "human_review")}
    warnings = pkg["editorial"].get("validation", {}).get("warnings", [])
    page = [
        """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Publishing review</title><style>
*{box-sizing:border-box}
body{max-width:960px;margin:auto;padding:clamp(14px,4vw,40px);font:16px/1.5 system-ui;
color:#eef2f4;background:#101417;overflow-wrap:anywhere}
h1,h2{line-height:1.1;letter-spacing:-.03em}h1{font-size:clamp(28px,5vw,48px)}
small,a{color:#ffda58}summary{font-weight:bold;cursor:pointer;padding:.75rem 0}
details{border-top:1px solid #43515b}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:inherit}
video,img,audio{max-width:100%;display:block;border-radius:.5rem}
video{max-height:80vh;aspect-ratio:9/16}
.pair,.tracks{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1rem}
.pair{max-width:720px}.pair>*{width:100%}.pair img{width:100%}
@media(max-width:600px){.pair,.tracks{grid-template-columns:1fr}.pair video{width:auto;margin:auto}}
</style><body>""",
        f"<small>{esc(pkg['status'])} · Human review {esc(pkg['human_review']['status'])}</small>",
        f"<h1>{esc(meta['title'])}</h1>",
        '<div class="pair"><video controls playsinline preload="metadata" src="short.mp4"></video>'
        f'<a href="{cover}"><img src="{cover}" alt="Selected cover"></a></div>',
        '<p><a href="short.mp4">MP4</a> · <a href="publishing_package.json">Package</a></p>',
        f"<h2>Editorial review · {esc(pkg['editorial']['score'])}/100</h2>",
        "".join(f"<p>{esc(w)}</p>" for w in warnings),
        "<p>Playback records no approval.</p>",
    ]
    if footage is not None:
        if footage.get("diversity"):
            page.append(details("Source diversity and time on screen", footage["diversity"]))
            page.append(details("First-time viewer checks", pkg["editorial"].get("clarity", {})))
        page += [
            "<h2>Narration</h2>",
            esc((release / "narration.txt").read_text()),
            '<h2>Delivery and soundtrack</h2><div class="tracks">',
        ]
        for title, filename in (
            ("Baseline", "voice_samples/baseline"),
            ("Selected", "voice_samples/delivery"),
            ("Alternate", "voice_samples/alternate"),
            ("Clean narration", "narration"),
            ("Instrumental", "music"),
            ("Mix", "mix"),
        ):
            if (release / (filename + ".wav")).is_file():
                page.append(
                    f'<label>{title}<audio controls preload="none" src="{filename}.wav"></audio></label>'
                )
        page.append("</div>")
        if (release / "shots.jpg").is_file():
            page.append(
                '<h2>Every shot</h2><img src="shots.jpg" loading="lazy" alt="Opening, middle and end">'
            )
        page.append(
            '<h2>Decoded frames</h2><img src="contact_sheet.jpg" loading="lazy" alt="Contact sheet">'
        )
        page.append(
            details(
                "Footage and caption timings",
                [footage, [(g["start"], g["text"]) for g in subtitles]],
            )
        )
    page += [
        '<h2>Cover candidates</h2><img src="thumbnail-preview.jpg" alt="Cover candidates">',
        "<h2>Description and credits</h2><pre>" + esc(meta["description"]) + "</pre>",
        details("Validation, factual evidence and review checklist", findings),
        "</body></html>",
    ]
    (release / "report.html").write_text("\n".join(page))


def usage_report(root):
    """Aggregate cumulative ledgers once. Candidate and workflow views overlap."""
    research = root / "research" / "performance.json"
    story = root / "phase3" / "story" / "usage_history.json"
    ledgers = [json.loads(research.read_text())["groq"]]
    revision = root / "av_revision.json"
    if revision.exists():
        # The research ledger belongs to the previous production. Keep it
        # alongside the previous story, without charging it to this revision.
        baseline = [*ledgers, *json.loads(revision.read_text())["history"].values()]
        ledgers = []
    if story.exists():
        ledgers.extend(json.loads(story.read_text()).values())
    # Older fallback runs could inherit the failed topic's billing suffix.
    # A batch assessment always belongs to the common pool. Keep raw attempts intact.
    events = [
        dict(e, topic_id=None) if e.get("schema") == "AssessmentBatch" else e
        for ledger in ledgers
        for e in ledger["attempts"]
    ]
    chosen = (root / "chosen.txt").read_text().strip() if (root / "chosen.txt").exists() else None
    first = next((e["workflow"] for e in events if e.get("workflow")), None)

    def totals(group):
        return dict(
            requests=len(group),
            reported_tokens=sum(e.get("reported_tokens") or 0 for e in group),
            unknown_reserved=sum(e.get("reserved_tokens", 0) for e in group),
            rate_limits=sum(e.get("status") == 429 for e in group),
        )

    def breakdown(field):
        return {
            value: totals([e for e in events if (e.get(field) or "shared") == value])
            for value in dict.fromkeys(e.get(field) or "shared" for e in events)
        }

    return dict(
        topic_id=chosen,
        **(
            {"inherited_usage": totals([e for ledger in baseline for e in ledger["attempts"]])}
            if revision.exists()
            else {}
        ),
        total=totals(events),
        by_provider=breakdown("provider"),
        by_topic=breakdown("topic_id"),
        by_workflow=breakdown("workflow"),
        by_purpose=breakdown("schema"),
        other_candidates=totals(
            [e for e in events if e.get("topic_id") and e["topic_id"] != chosen]
        ),
        subsequent_runs=totals([e for e in events if e.get("workflow") != first]),
        cache_hits=sum(ledger.get("cache_hits", 0) for ledger in ledgers),
        note="Subtotals overlap. Only total is additive across independent productions. An unmetered reservation is not reported usage.",
    )


def summarize(root):
    root = Path(root)
    if (root / "research" / "queue.json").is_file():
        usage = usage_report(root)
        write(root / "production_costs.json", usage)
        if (root / "release" / "publishing_package.json").is_file():
            write(root / "release" / "production_costs.json", usage)
    rows = []
    for path in (
        *root.glob("research/media/*/provider_stats.json"),
        *root.glob("phase3/story/*/media/activity/provider_stats.json"),
        *root.glob("phase3/story/*/media/director/*/provider_stats.json"),
    ):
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
    edit = video.get("schema_version") == 2
    if edit:
        shots = video["selections"]
        length = video["quality"]["decoded_frames"]
        moving = sum(
            s["end_frame"] - s["start_frame"] for s in shots if s["moving"] and s["kind"] == "video"
        )
        footage.update(
            diversity=video["quality"].get("diversity"),
            video_seconds=moving / 30,
            still_seconds=sum(s["duration"] for s in shots if s["kind"] == "image"),
            percentage=moving * 100 / length,
            shot_count=len(shots),
            longest_still=max((s["duration"] for s in shots if s["kind"] == "image"), default=0),
            video_assets=len(
                {s["media_id"] for s in shots if s["moving"] and s["kind"] == "video"}
            ),
            still_assets=len({s["media_id"] for s in shots if s["kind"] == "image"}),
            fallback=None if moving else "No verified moving segment suitable for this edit",
            fill_pct=100
            * sum(s["end_frame"] - s["start_frame"] for s in shots if s["layout"] == "cover")
            / length,
        )
        for directory, files in [
            ("video", ("shots.jpg", "music_manifest.json", "mix.wav", "music.wav", "shots.json")),
            (
                "phase4",
                ("narration.wav", "delivery_plan.json", "timed_subtitles.json", "subtitles.srt"),
            ),
        ]:
            for name in files:
                if name == "delivery_plan.json" and not (root / directory / ident / name).is_file():
                    continue
                shutil.copyfile(root / directory / ident / name, release / name)
        if (root / "phase4" / ident / "voice_samples").is_dir():
            shutil.copytree(
                root / "phase4" / ident / "voice_samples",
                release / "voice_samples",
                dirs_exist_ok=True,
            )
        write(release / "quality.json", video["quality"])
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-y",
                "-i",
                str(release / "short.mp4"),
                "-vf",
                "scale=360:640",
                "-c:v",
                "libx264",
                "-threads",
                "2",
                "-preset",
                "veryfast",
                "-crf",
                "21",
                "-c:a",
                "copy",
                "-movflags",
                "+faststart",
                str(release / "motion_preview.mp4"),
            ],
            check=True,
            timeout=120,
        )
    write(release / "video_footage_report.json", footage)
    frames = release / "selected_frames"
    frames.mkdir(exist_ok=True)
    points = {0, video["quality"]["decoded_frames"] - 1}
    points.update(int(30 * (s["start"] + s["end"]) / 2) for s in scenes)
    if edit:
        from scripts.av_review import sample_indexes

        points.update(sample_indexes(shots))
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
    write_review(release, footage, audio["subtitles"])


if __name__ == "__main__":
    summarize("outputs")
