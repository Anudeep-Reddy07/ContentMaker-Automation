"""Build an offline review bundle from sealed production artifacts."""

import argparse
import json
import os
import re
import resource
import shutil
import subprocess
import time
from pathlib import Path
from urllib.parse import urlsplit

from PIL import (
    Image,
    ImageChops,
    ImageDraw,
    ImageEnhance,
    ImageFilter,
    ImageFont,
    ImageOps,
    ImageStat,
)

from core.config import load_config
from core.review import POLICY, require_duration
from database.connection import Database
from media.licensing import classify_license
from scripts.captions import bold_face
from scripts.production_report import write_review
from scripts.run_phase4 import sha, write
from scripts.run_phase5 import media_path, video_handoff
from scripts.shots import active_photo, named_sources, screen_photo, still_focus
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
        bold_face(),
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    ]:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    raise ValueError("no suitable installed bold font")


def cover_crop(image, asset=None):
    image = active_photo(image)
    focus = still_focus(image, asset)
    size = (1080, 1920)
    if screen_photo(asset or {}):
        # ImageOps.fit centering is a fraction of the excess width. The
        # tracker instead gives the position within the entire photograph.
        scale = min(image.width / size[0], image.height / size[1])
        center = tuple(
            min(1, max(0, (at * side - trim * scale / 2) / (side - trim * scale)))
            if side - trim * scale > 1
            else 0.5
            for side, trim, at in zip(image.size, size, focus, strict=True)
        )
    else:
        center = focus
    return ImageOps.fit(image, size, method=Image.Resampling.LANCZOS, centering=center), focus


def rank_mobile_detail(candidates, folder):
    """Keep relevance and typography primary, but distinguish fog from visible features."""
    details = []
    for candidate in candidates:
        with Image.open(folder / candidate["file"]) as cover:
            # Measure localized contrast between the two possible title areas.
            band = cover.convert("L").resize((180, 320)).crop((8, 91, 172, 204))
        edges = ImageChops.difference(band, band.filter(ImageFilter.GaussianBlur(2)))
        details.append(ImageStat.Stat(edges).rms[0])
    peak = max(details)
    for candidate, detail in zip(candidates, details, strict=True):
        factors = candidate.setdefault("selection_factors", {})
        base = factors.setdefault("layout_score", candidate["score"])
        factors["mobile_detail"] = detail
        if peak:
            candidate["score"] = 0.9 * base + 0.1 * detail / peak
    return max(candidates, key=lambda c: c["score"])


def plate(path, subject, layout, target, asset=None):
    with Image.open(path) as source:
        im = ImageOps.exif_transpose(source).convert("RGB")
    if min(im.size) < 180:
        raise ValueError("image too small for a thumbnail")
    width, height = 1080, 1920
    canvas, focus = cover_crop(im, asset)
    canvas = ImageEnhance.Contrast(canvas).enhance(1.07)
    canvas = ImageEnhance.Color(canvas).enhance(1.1)
    # The source still is never letterboxed. Fade only behind the headline.
    thumb = canvas.convert("L").resize((180, 320), Image.Resampling.LANCZOS)
    detail = ImageStat.Stat(thumb.crop((12, 60, 168, 242))).stddev[0]
    light = ImageStat.Stat(thumb).mean[0]
    top = layout == 1 if 0.34 <= focus[1] <= 0.66 else focus[1] > 0.66
    gradient = Image.new("L", (1, height))
    gradient.putdata(
        [
            round(208 * max(0, 1 - abs(y / height - (0.15 if top else 0.78)) / 0.38) ** 1.5)
            for y in range(height)
        ]
    )
    canvas = Image.composite(
        Image.new("RGB", canvas.size, "#050f21"), canvas, gradient.resize(canvas.size)
    )
    draw = ImageDraw.Draw(canvas)
    tokens = subject.upper().split()
    for pt in range(162, 55, -2):
        face = typeface(pt)
        splits = []
        for k in range(1, len(tokens) + 1):
            ends = (
                range(k + 1, len(tokens) + 1) if layout == 2 and len(tokens) >= 5 else [len(tokens)]
            )
            for j in ends:
                lines = [" ".join(part) for part in (tokens[:k], tokens[k:j], tokens[j:]) if part]
                widths = [face.getlength(line) for line in lines]
                if max(widths) <= 912:
                    splits.append((max(widths) - min(widths), lines))
        if splits:
            lines = min(splits)[1]
            break
    else:
        raise ValueError("thumbnail label does not fit safe area")
    y = round(height * (0.19 if top else 0.75) - (len(lines) - 1) * pt * 0.51)
    accent = ("#ffe155", "#b0ffdc", "#ffdf54")[layout]
    for i, line in enumerate(lines):
        x = width // 2 if layout != 2 else 87
        anchor = "mm" if layout != 2 else "lm"
        draw.text(
            (x + 3, y + 9),
            line,
            font=face,
            anchor=anchor,
            fill="#050c13",
            stroke_width=5,
            stroke_fill="#050c13",
        )
        draw.text(
            (x, y),
            line,
            font=face,
            anchor=anchor,
            fill=accent if i == len(lines) - 1 else "white",
            stroke_width=4,
            stroke_fill="#08121a",
        )
        y += round(pt * 1.04)
    canvas.save(target, quality=94, subsampling=0)
    return round(
        0.32 * min(1, detail / 62)
        + 0.20 * (1 - abs(light - 134) / 145)
        + 0.23 * min(1, im.width / 1080, im.height / 1920)
        + 0.25 * pt / 162,
        3,
    )


def cover_labels(p, meta):
    subject = p["brief"]["topic"]["primary_subject"]
    hook = p["script"]["segments"][0]["text"]
    # Keep entire approved titles / complete standalone questions. Never crop away a qualifier.
    options = [meta["title"]]
    # A complete reviewed story title can fit even when the opening question
    # is too long for mobile. Don't fall back to three identical subject labels.
    title = p["script"].get("title")
    if (
        title
        and any(
            d["assertion_id"] == "title" and d["supported"]
            for d in p.get("full_review", {}).get("decisions", [])
        )
        and not re.search(r"\bin focus\b|^a closer look at\b", title, re.I)
    ):
        options.append(title)
    options.append(subject)
    if hook.endswith("?") and not re.search(
        r"\b(it|they|those|these|this|that|here|them)\b", hook, re.I
    ):
        options.append(hook)
    return list(dict.fromkeys(t for t in options if 2 <= len(t.split()) <= 6 and len(t) <= 37)) or [
        subject
    ]


def metadata(
    p,
    credits,
    budget=85,
    concise=False,
    reviewed_hook=False,
    story_title=False,
    media_credits=False,
    soundtrack=None,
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
            if p.get("editorial_plan"):
                options.insert(0, title)
            else:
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
    if p.get("editorial_plan"):
        # Retain every linked license, source and creator. Avoid repeating an
        # identical license link a dozen times in a long production.
        groups = {}
        for key, m in credits.items():
            license = (m["license_name"], m["license_url"])
            role = brief["media"][key]["visual_use"]["role"]
            tag = {
                "action": "Illustration",
                "environment": "Setting",
                "process": "Illustration",
                "archive": "Archive",
            }.get(role, "")
            title = (m["title"] or "").strip()
            author = m["creator"] or m["provider"]
            groups.setdefault(license, []).append(
                " · ".join(filter(None, [tag, title, author, m["source_page_url"]]))
            )
        credit_lines = [
            f"{name} {url}\n" + "\n".join(lines) for (name, url), lines in groups.items()
        ]
        if any(brief["media"][k].get("context_only") for k in credits):
            credit_lines.insert(
                0,
                "Stock scenes illustrate actions and settings. They do not document the event or identify its participants.",
            )
    # Use contiguous approved narration for context and preserve all qualifiers.
    summary = (
        " ".join(s["text"] for s in p["script"]["segments"][:2]) if concise else p["narration"]
    )
    if p.get("story_profile") and any(
        d["assertion_id"] == "angle" and d["supported"] for d in p["full_review"]["decisions"]
    ):
        summary = p["script"]["angle"]
    description = "\n\n".join(
        [
            summary,
            "Source\n" + "\n".join(sources),
            ("Media credits\n" if media_credits else "Image credits\n")
            + "\n".join(credit_lines)
            + "\n"
            + (
                "Visuals cropped for vertical display, animated and captioned. Source audio excluded."
                if soundtrack
                else MEDIA_TRANSFORM
                if media_credits
                else TRANSFORM
            )
            + ("\n" + soundtrack["credit"] if soundtrack else ""),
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
        provenance="Local synthetic narration over licensed documentary imagery."
        + (
            " Original AI-generated instrumental background."
            if (soundtrack or {}).get("schema_version", 1) >= 2
            else ""
        ),
        sources=sources,
    )


def editorial(p):
    segments = p["script"]["segments"]
    sets = [tuple(sorted(s["claim_ids"])) for s in segments if s["factual"]]
    warnings = []
    quality = p.get("quality", {})
    score = round(100 * quality.get("total", 0.85))
    warnings.extend(quality.get("issues", []))
    if p.get("editorial_plan"):
        clarity = p["full_review"]["clarity"]
        for check, item in clarity.items():
            if item["status"] == "repair":
                raise ValueError("material editorial issue remains")
            if item["status"] == "warning":
                warnings.append(f"{check.replace('_', ' ')} · {item['note']}")
                score -= 4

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
        **({"clarity": clarity} if p.get("editorial_plan") else {}),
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
            concise=pkg.get("copy_version") in (2, 3, 4, 5, 6),
            reviewed_hook=pkg.get("copy_version") in (3, 4, 5, 6),
            story_title=pkg.get("copy_version") in (4, 5, 6),
            media_credits=pkg.get("copy_version") in (5, 6),
            soundtrack=v.get("music"),
        )
        or sha(out / "short.mp4") != v["sha256"]
    ):
        raise ValueError("altered metadata or video")
    for item in pkg["thumbnails"]:
        if sha(out / item["file"]) != item["sha256"]:
            raise ValueError("altered thumbnail")
    if p.get("story_profile"):
        require_duration(v["quality"]["duration"])
        if (
            len(pkg["thumbnails"]) != 3
            or pkg["thumbnail"] != max(pkg["thumbnails"], key=lambda c: c["score"])["file"]
        ):
            raise ValueError("incorrect ranked cover selection")
    return pkg


def build(video, audio, media, out, db, source_run, policy):
    v = video_handoff(video, audio, db)
    require_duration(v["quality"]["duration"])
    require_duration(v["quality"]["audio_duration"])
    p = json.loads((audio / "input_production_package.json").read_text())
    topic = v["topic_id"]
    exclude_published(db, topic, v["sha256"])
    try:
        used = list(dict.fromkeys(s["media_id"] for s in v.get("selections") or v["scene_plan"]))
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
                times[mid] += m.get("analysis_window_start_s") or 0
        if not images:
            raise ValueError("no eligible thumbnail photograph; review required")
        meta = metadata(
            p,
            credits,
            concise=True,
            reviewed_hook=True,
            story_title=True,
            media_credits=True,
            soundtrack=v.get("music"),
        )
        labels = cover_labels(p, meta)

        # Retain a distinctive action even when its caption names only a
        # broader class of subject. The shot has already cleared visual review.
        illustrated = {
            shot["media_id"] for shot in v.get("selections", []) if shot.get("matched_detail")
        }

        # Evaluate actual source image contrast, detail and subject fit before allocating designs.
        def rank_image(item):
            key, filename = item
            asset = p["brief"]["media"][key]
            with Image.open(filename) as pic:
                pic.thumbnail((200, 200))
                detail = min(1, ImageStat.Stat(pic.convert("L")).stddev[0] / 58.0)
            return (
                key in illustrated,
                detail * 0.4 + asset["final_score"] * 0.4 + 0.2 * min(1.0, asset["height"] / 1920),
            )

        explicit = named_sources(p["brief"]["topic"], p["brief"]["media"])
        images = [entry for entry in images if entry[0] in explicit | illustrated] or images
        images.sort(key=rank_image, reverse=True)
        for layout in range(3):
            mid, path = images[layout % len(images)]
            file = f"thumbnail-{layout + 1}.jpg"
            label = labels[layout % len(labels)]
            try:
                score = plate(path, label, layout, out / file, p["brief"]["media"][mid])
            except ValueError as exc:
                if "safe area" not in str(exc) or subject == label:
                    raise
                label = subject
                score = plate(path, label, layout, out / file, p["brief"]["media"][mid])
            score = 0.8 * score + 0.2 * p["brief"]["media"][mid]["final_score"]
            if illustrated:
                score = 0.84 * score + 0.16 * (mid in illustrated)
            if label.endswith("?"):
                score += 0.035
            if label == subject and len(labels) > 1:
                # The plain topic label is a fallback when the approved hook
                # cannot be typeset legibly at phone size.
                score *= 0.9
            candidates.append(
                dict(
                    file=file,
                    media_id=mid,
                    label=label,
                    source_seconds=times.get(mid),
                    layout=["cover", "upper cover", "left cover"][layout],
                    score=score,
                    selection_factors=dict(
                        source_relevance=p["brief"]["media"][mid]["final_score"],
                        illustrated=mid in illustrated,
                        question=label.endswith("?"),
                        plain_label=label == subject,
                    ),
                    sha256=sha(out / file),
                )
            )
        chosen = rank_mobile_detail(candidates, out)
        sheet = Image.new("RGB", (540, 320))
        for i, c in enumerate(candidates):
            with Image.open(out / c["file"]) as im:
                sheet.paste(im.resize((180, 320), Image.Resampling.LANCZOS), (180 * i, 0))
        sheet.save(out / "thumbnail-preview.jpg", quality=94)
        with Image.open(dict(images)[chosen["media_id"]]) as raw:
            clean = ImageOps.exif_transpose(raw).convert("RGB")
            cover_crop(clean, p["brief"]["media"][chosen["media_id"]])[0].save(
                out / "clean_frame.jpg", quality=95
            )

        review = editorial(p)
        if p.get("editorial_plan"):
            write(out / "visual_diversity.json", v["quality"]["diversity"])
            write(out / "editorial_plan.json", dict(p["editorial_plan"], clarity=review["clarity"]))
        audio_data = json.loads((audio / "audio_production_package.json").read_text())
        warnings = list(review["warnings"])
        if any(p["brief"]["media"][mid].get("context_only") for mid in used):
            warnings.append("Review labeled environmental footage for possible misidentification")
        if len(used) < POLICY.preferred_assets:
            warnings.append("Limited distinct visuals")
        warnings.extend(v["quality"].get("edit", {}).get("warnings", []))
        if not any(p["brief"]["media"][mid]["media_type"] == "video" for mid in used):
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
            copy_version=6,
            cover_version=3,
            music=v.get("music"),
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
            transformations=v.get("credit_note", MEDIA_TRANSFORM),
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
        write_review(out)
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
