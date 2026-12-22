"""Build an offline review bundle from sealed production artifacts."""

import argparse
import html
import json
import os
import re
import resource
import shutil
import subprocess
import time
from pathlib import Path
from urllib.parse import urlsplit

from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageStat

from core.config import load_config
from core.review import POLICY
from database.connection import Database
from media.licensing import classify_license
from scripts.run_phase4 import sha, write
from scripts.run_phase5 import media_path, video_handoff
from storytelling.integrity import digest

CHECKLIST = [
    "Pronunciation",
    "Voice naturalness",
    "Subtitle readability and timing",
    "Visual framing and motion",
    "Thumbnail relevance",
    "Title accuracy",
    "Description accuracy",
    "Overall viewing quality",
]
MEDIA_TRANSFORM = "Media reframed for vertical display with captions and background treatment. Source audio excluded."
TRANSFORM = "Images reframed for vertical display with motion, text and background treatment."


def link(url):
    if (
        not url
        or urlsplit(url).scheme not in {"https", "http"}
        or not urlsplit(url).hostname
        or any(c.isspace() for c in url)
    ):
        raise ValueError("missing or invalid source or license URL")
    return url


def rights(m):
    decision = classify_license(m["license_name"], m["license_url"])
    if (
        not decision.allowed
        or m["license_status"] != "verified"
        or not m["attribution_text"]
        or (decision.requires_attribution and not m["creator"])
    ):
        raise ValueError("insufficient rights evidence")
    link(m["source_page_url"])
    if decision.requires_attribution or m["license_url"]:
        link(m["license_url"])
    return {
        k: m[k]
        for k in (
            "provider",
            "creator",
            "source_page_url",
            "title",
            "license_name",
            "license_url",
            "content_sha256",
            "attribution_text",
        )
    }


def typeface(size):
    for name in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    ]:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    raise ValueError("no suitable installed bold font")


def plate(path, subject, layout, target):
    with Image.open(path) as source:
        im = ImageOps.exif_transpose(source).convert("RGB")
    if min(im.size) < 180:
        raise ValueError("image too small for a thumbnail")
    bg = ["#0a141e", "#11191c", "#121329"][layout]
    accent = ["#8ef1df", "#ffcf87", "#c8baff"][layout]
    canvas = Image.new("RGB", (1080, 1920), bg)
    draw = ImageDraw.Draw(canvas)
    # Keep all source pixels within the photograph, including original labels.
    fit = ImageOps.contain(im, [(1000, 1120), (940, 1040), (970, 1170)][layout])
    cy = [760, 1090, 780][layout]
    canvas.paste(fit, ((1080 - fit.width) // 2, cy - fit.height // 2))
    lines = []
    for pt in range(132, 51, -2):
        face = typeface(pt)
        lines = [""]
        for token in subject.split():
            phrase = (lines[-1] + " " + token).strip()
            if lines[-1] and face.getlength(phrase) > 900:
                lines.append(token)
            else:
                lines[-1] = phrase
        if len(lines) <= 2 and all(face.getlength(s) <= 900 for s in lines):
            break
    else:
        raise ValueError("thumbnail label does not fit safe area")
    top = [1410, 235, 1440][layout]
    draw.rectangle((90, top - 48, 230, top - 39), fill=accent)
    for i, line in enumerate(lines):
        draw.text((85, top + i * pt), line, font=face, fill="white", anchor="lt")
    canvas.save(target, quality=94, subsampling=0)
    return round(
        min(1, fit.width / 1000) * 0.35
        + min(1, fit.height / 1000) * 0.25
        + min(1, ImageStat.Stat(fit.convert("L")).stddev[0] / 55) * 0.25
        + pt / 132 * 0.15,
        3,
    )


def metadata(
    p,
    credits,
    budget=85,
    concise=False,
    reviewed_hook=False,
    story_title=False,
    media_credits=False,
):
    brief = p["brief"]
    subject = brief["topic"]["primary_subject"]
    category = brief["topic"]["category"]
    # Only complete reviewed sentences with an explicit subject may become a standalone title.
    options = [
        s["text"].rstrip(".")
        for s in p["script"]["segments"]
        if s["factual"]
        and subject.casefold() in s["text"].casefold()
        and s == p["script"]["segments"][0]
    ]
    opening = p["script"]["segments"][0]
    if (
        reviewed_hook
        and opening["claim_ids"]
        and opening["text"].endswith("?")
        and re.search(r"\b" + re.escape(subject) + r"(?:es|s)?\b", opening["text"], re.I)
    ):
        options.insert(0, opening["text"])
    if story_title:
        # No invented subtitle or title claim. Use the sealed question or independently reviewed title.
        question = opening["text"]
        if (
            question.endswith("?")
            and opening["claim_ids"]
            and not re.search(r"\b(this|that|they|it|these|those|here)\b", question, re.I)
            and set(re.findall(r"\w{4,}", subject.casefold()))
            & set(re.findall(r"\w{4,}", question.casefold()))
        ):
            options.append(question)
        title = p["script"]["title"]
        if any(
            d["assertion_id"] == "title" and d["supported"] for d in p["full_review"]["decisions"]
        ) and set(re.findall(r"\w{4,}", title.casefold())) & set(
            re.findall(r"\w{4,}", p["narration"].casefold())
        ):
            options.append(title)
        options.extend(["A closer look at " + subject, subject])
    else:
        options.extend([subject + " in focus", "A closer look at " + subject, subject])
    titles = [
        t for t in dict.fromkeys(options) if len(t) <= min(100, budget) and not re.search("[<>]", t)
    ]
    if not titles:
        raise ValueError("no eligible title")
    sources = list(
        dict.fromkeys(
            link(e["url"])
            for s in p["script"]["segments"]
            for cid in s["claim_ids"]
            for e in brief["claims"][cid]["supporting"]
            if e["excerpt"].strip()
        )
    )
    if not sources:
        raise ValueError("missing approved citations")
    tags = [word for word in dict.fromkeys([subject, category]) if 2 <= len(word) <= 75]
    hashtags = ["#" + "".join(re.findall(r"\w+", word)) for word in tags]
    credit_lines = [
        f"{(m['title'] or m['provider']) if media_credits else m['title']} — {m['creator'] or m['provider']}. {m['license_name']}. {m['source_page_url']}"
        + (f" · {m['license_url']}" if m["license_url"] else "")
        for m in credits.values()
    ]
    # Use contiguous approved narration for context and preserve all qualifiers.
    description = "\n\n".join(
        [
            " ".join(s["text"] for s in p["script"]["segments"][:2]) if concise else p["narration"],
            "Source\n" + "\n".join(sources),
            ("Media credits\n" if media_credits else "Image credits\n")
            + "\n".join(credit_lines)
            + "\n"
            + (MEDIA_TRANSFORM if media_credits else TRANSFORM),
            " ".join(hashtags),
        ]
    )
    if len(description.encode()) > 5000 or re.search("[<>]", description):
        raise ValueError("description exceeds platform constraints")
    return dict(
        title=titles[0],
        title_candidates=titles,
        description=description,
        hashtags=hashtags,
        tags=tags,
        categoryId="27",
        language="en",
        visibility="private",
        made_for_kids=None,
        age_restriction=None,
        synthetic_disclosure=None,
        audience_review="required",
        provenance="Local synthetic narration over licensed documentary imagery.",
        sources=sources,
    )


def editorial(p):
    segments = p["script"]["segments"]
    sets = [tuple(sorted(s["claim_ids"])) for s in segments if s["factual"]]
    warnings = []
    quality = p.get("quality", {})
    score = round(100 * quality.get("total", 0.85))
    warnings.extend(quality.get("issues", []))

    def terms(text):
        return set(re.findall(r"[a-z]{4,}", text.casefold())) - {
            "that",
            "this",
            "with",
            "have",
            "they",
            "from",
            "their",
            "what",
            "where",
        }

    if len(segments) > 2:
        closing = terms(segments[-1]["text"])
        prior = set().union(*(terms(s["text"]) for s in segments[:-1]))
        if closing and len(closing & prior) / len(closing) >= 0.5:
            warnings.append(
                "Ending reuses much of the setup. Verify the final reveal adds information."
            )
            score -= 12
    if (
        len(set(sets)) < POLICY.preferred_facts
        and len(segments) >= 3
        and len(p["narration"].split()) < 45
    ):
        warnings.append(
            "Limited factual progression. Check whether the opening question is fully answered."
        )
        score -= 6
    if len(sets) >= 3 and len(set(sets)) == 1:
        warnings.append(
            "All factual segments draw on one approved claim. Check for repeated setup and payoff."
        )
        score -= 23
    if len(set(sets)) == 1 and len(sets) >= 3 and p["estimated_seconds"] < 15:
        warnings.append("Very compact delivery leaves little room for a distinct payoff.")
        score -= 8
    if re.match(r"(did you know|you won.t believe|here are)", segments[0]["text"], re.I):
        warnings.append("Generic hook")
        score -= 10
    if len(sets) > 1 and len(set(sets)) > 1 and sets[-1] == sets[0]:
        warnings.append("Closing claim repeats the hook. Check for an additional payoff.")
        score -= 10
    if len(segments) >= 3 and segments[0]["text"].endswith("?"):
        setup = set(segments[0]["claim_ids"])
        if (
            setup
            and setup.intersection(segments[1]["claim_ids"])
            and setup.isdisjoint(segments[-1]["claim_ids"])
        ):
            warnings.append(
                "Question answered early. Check whether the ending develops that answer or changes subject."
            )
            score -= 7
    if p["estimated_seconds"] < 12 and len(sets) <= 2 and len(segments) > 2:
        warnings.append("Very brief explanation. Review pacing and connection between facts.")
        score -= 7
    return dict(
        score=max(0, score),
        kind="editorial heuristic",
        warnings=warnings,
        dimensions=quality.get("scores", {}),
    )


def record(db, topic, value):
    with db.cursor() as c:
        row = c.execute(
            "SELECT payload FROM production_status WHERE topic_id=?", (topic,)
        ).fetchone()
        payload = json.loads(row["payload"])
        payload["release"] = value
        c.execute(
            "UPDATE production_status SET payload=? WHERE topic_id=?", (json.dumps(payload), topic)
        )


def exclude_published(db, topic, checksum):
    for row in db.query("""SELECT t.topic_id,t.state,p.status,p.payload FROM topics t
                        JOIN production_status p ON t.topic_id=p.topic_id"""):
        payload = json.loads(row["payload"])
        if "published" in {row["state"], row["status"], payload.get("status")} and (
            row["topic_id"] == topic
            or checksum
            in {
                payload.get("video", {}).get("sha256"),
                payload.get("release", {}).get("video_sha256"),
            }
        ):
            raise ValueError("topic or video already published")


def validate(out, video, audio, db):
    v = video_handoff(video, audio, db)
    exclude_published(db, v["topic_id"], v["sha256"])
    pkg = json.loads((out / "publishing_package.json").read_text())
    p = json.loads((audio / "input_production_package.json").read_text())
    row = json.loads(
        db.query("SELECT payload FROM production_status WHERE topic_id=?", (v["topic_id"],))[0][
            "payload"
        ]
    )["release"]
    if (
        row.get("seal") != digest(pkg)
        or row.get("status") != pkg["status"]
        or pkg["video_digest"] != digest(v)
    ):
        raise ValueError("stale release decision")
    if (
        pkg["metadata"]
        != metadata(
            p,
            pkg["credits"],
            concise=pkg.get("copy_version") in (2, 3, 4, 5),
            reviewed_hook=pkg.get("copy_version") in (3, 4, 5),
            story_title=pkg.get("copy_version") in (4, 5),
            media_credits=pkg.get("copy_version") == 5,
        )
        or sha(out / "short.mp4") != v["sha256"]
    ):
        raise ValueError("altered metadata or video")
    for item in pkg["thumbnails"]:
        if sha(out / item["file"]) != item["sha256"]:
            raise ValueError("altered thumbnail")
    return pkg


def build(video, audio, media, out, db, source_run, policy):
    v = video_handoff(video, audio, db)
    p = json.loads((audio / "input_production_package.json").read_text())
    topic = v["topic_id"]
    exclude_published(db, topic, v["sha256"])
    try:
        used = list(dict.fromkeys(s["media_id"] for s in v["scene_plan"]))
        subject = p["brief"]["topic"]["primary_subject"]
        credits = {}
        candidates = []
        images = []
        times = {}
        for mid in used:
            m = p["brief"]["media"][mid]
            path = media_path(media, m)
            credits[mid] = rights(m)
            if m.get("context_only"):
                continue
            if m["media_type"] == "image":
                images.append((mid, path))
            elif m["media_type"] == "video":
                still = out / f"frame-{len(images)}.jpg"
                times[mid] = next(
                    (
                        part["local_start"] + part["duration"] / 2
                        for part in v.get("selections", [])
                        if part["media_id"] == mid
                    ),
                    0.5,
                )
                subprocess.run(
                    [
                        "ffmpeg",
                        "-v",
                        "error",
                        "-y",
                        "-ss",
                        str(times[mid]),
                        "-i",
                        str(path),
                        "-frames:v",
                        "1",
                        str(still),
                    ],
                    check=True,
                    timeout=30,
                )
                images.append((mid, still))
        if not images:
            raise ValueError("no eligible thumbnail photograph; review required")
        for layout in range(3):
            mid, path = images[layout % len(images)]
            file = f"thumbnail-{layout + 1}.jpg"
            score = plate(path, subject, layout, out / file)
            candidates.append(
                dict(
                    file=file,
                    media_id=mid,
                    label=subject,
                    source_seconds=times.get(mid),
                    layout=["portrait", "heading above photograph", "color field"][layout],
                    score=score,
                    sha256=sha(out / file),
                )
            )
        chosen = max(candidates, key=lambda c: c["score"])
        sheet = Image.new("RGB", (540, 320))
        for i, c in enumerate(candidates):
            with Image.open(out / c["file"]) as im:
                sheet.paste(im.resize((180, 320), Image.Resampling.LANCZOS), (180 * i, 0))
        sheet.save(out / "thumbnail-preview.jpg", quality=94)
        meta = metadata(
            p, credits, concise=True, reviewed_hook=True, story_title=True, media_credits=True
        )
        review = editorial(p)
        audio_data = json.loads((audio / "audio_production_package.json").read_text())
        warnings = list(review["warnings"])
        if any(p["brief"]["media"][mid].get("context_only") for mid in used):
            warnings.append("Review labeled environmental footage for possible misidentification")
        if len(used) < POLICY.preferred_assets:
            warnings.append("Limited distinct visuals")
        if not any(s["media_type"] == "video" for s in v["scene_plan"]):
            warnings.append("Still imagery only")
        if not POLICY.preferred_seconds[0] <= audio_data["duration"] <= POLICY.preferred_seconds[1]:
            warnings.append("Outside preferred duration; review completeness")
        if review["score"] < POLICY.editorial_review:
            warnings.append("Editorial review recommended")
        warnings.extend(reason for w in audio_data["words"] for reason in w.get("warnings", []))
        review["validation"] = dict(
            outcome="WARNING" if warnings else "PASS", warnings=list(dict.fromkeys(warnings))
        )
        write(out / "review_warnings.json", review["validation"])
        state = (
            "release_deferred"
            if policy == "defer_weak" and review["score"] < 60
            else "review_required"
        )
        package = dict(
            schema_version=1,
            copy_version=5,
            topic_id=topic,
            release_id=digest([topic, v["sha256"]]),
            duplicate_key=v["sha256"],
            video_digest=digest(v),
            source_run=source_run,
            video_file="short.mp4",
            status=state,
            technical=v["quality"],
            factual_audit=dict(
                status="passed",
                basis="Sealed script and unchanged complete narration. Standalone title is approved wording or subject label.",
                claims=p["brief"]["claims"],
            ),
            rights_status="passed",
            credits=credits,
            transformations=MEDIA_TRANSFORM,
            metadata=meta,
            metadata_digest=digest(meta),
            thumbnails=candidates,
            thumbnail=chosen["file"],
            fallback_frame=0,
            thumbnail_application="Verified desktop Studio eligibility required; API eligibility unverified.",
            editorial=review,
            human_review=dict(status="NOT TESTED", checklist=CHECKLIST),
            publication_eligible=False,
        )
        shutil.copyfile(video / "short.mp4", out / "short.mp4")
        write(out / "publishing_package.json", package)
        write(out / "youtube_metadata.json", meta)
        (out / "description.txt").write_text(meta["description"])
        esc = html.escape
        (out / "report.html").write_text(
            "<meta charset=utf-8><title>Publishing review</title><style>body{max-width:950px;margin:auto;padding:2rem;font:16px system-ui;color:#eaf1f4;background:#111a22}video,img{max-width:100%}pre{white-space:pre-wrap}</style><h1>"
            + esc(meta["title"])
            + '</h1><video controls width="290" src="short.mp4"></video> <img width="290" src="'
            + chosen["file"]
            + '" alt="Selected cover"><p>'
            + state
            + '</p><img src="thumbnail-preview.jpg" alt="Three cover designs"><pre>'
            + esc(meta["description"])
            + "</pre><h2>Review findings</h2><pre>"
            + esc(
                json.dumps(
                    {
                        k: package[k]
                        for k in ["technical", "factual_audit", "editorial", "human_review"]
                    },
                    indent=2,
                    ensure_ascii=False,
                )
            )
            + "</pre>"
        )
        record(
            db,
            topic,
            dict(
                status=state,
                seal=digest(package),
                release_id=package["release_id"],
                video_sha256=v["sha256"],
                metadata_digest=digest(meta),
                title=meta["title"],
                run_id=os.getenv("GITHUB_RUN_ID"),
            ),
        )
        validate(out, video, audio, db)
    except Exception as exc:
        record(db, topic, dict(status="release_failed", reason=str(exc)))
        raise


def main():
    parser = argparse.ArgumentParser()
    for k in ["video", "audio", "media", "out"]:
        parser.add_argument(k, type=Path)
    parser.add_argument("--source-run", required=True)
    parser.add_argument("--policy", choices=["review", "defer_weak"], default="review")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    try:
        with Database(load_config().database_path) as db:
            build(args.video, args.audio, args.media, args.out, db, args.source_run, args.policy)
        (args.out / "execution.log").write_text(
            "Validated sealed video, generated covers, verified package and saved review decision."
        )
    except Exception as e:
        (args.out / "execution.log").write_text(str(e))
        raise
    finally:
        write(
            args.out / "performance.json",
            dict(
                seconds=time.monotonic() - start,
                peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                groq_requests=0,
                groq_tokens=0,
            ),
        )


if __name__ == "__main__":
    main()
