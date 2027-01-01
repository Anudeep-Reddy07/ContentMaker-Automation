"""Deterministic storyboard construction and hard production acceptance gates."""

import re

from storytelling.grounding import check_quantities
from storytelling.models import WEIGHTS, Draft, ProductionPackage, Review, Settings, VisualPlan
from storytelling.timing import captions, estimate, speech_seconds, tokens
from topics.package import PackageError, validate_package


def assertions(draft):
    result = [
        dict(id="title", text=draft.title, claim_ids=[]),
        dict(id="angle", text=draft.angle, claim_ids=[]),
    ]
    result += [dict(id=h.hook_id, text=h.text, claim_ids=h.claim_ids) for h in draft.hooks]
    result += [dict(id=s.segment_id, text=s.text, claim_ids=s.claim_ids) for s in draft.segments]
    return result


def check_draft(draft, content):
    known = set(content["claims"])
    if len(known) == 1 and len(draft.segments) > 3:
        raise PackageError(
            "single-fact padding: use at most three concise segments without repeating the fact"
        )
    ids = [h.hook_id for h in draft.hooks] + [s.segment_id for s in draft.segments]
    if len(set(ids)) != len(ids) or set(ids) & {"title", "angle"}:
        raise PackageError("duplicate or reserved assertion ID")
    from storytelling.storyboard import HOOK_WORDS

    limit = HOOK_WORDS if content.get("audience_version") else 8
    if any(len(tokens(h.text)) > limit for h in draft.hooks):
        raise PackageError(f"hook too long: use at most {limit} spoken words")
    if any(not re.fullmatch(r"H[1-9][0-9]*", h.hook_id) for h in draft.hooks) or any(
        not re.fullmatch(r"S[1-9][0-9]*", s.segment_id) for s in draft.segments
    ):
        raise PackageError("invalid compact assertion ID")
    hooks = {h.hook_id: h for h in draft.hooks}
    if (
        draft.selected_hook_id not in hooks
        or draft.segments[0].text != hooks[draft.selected_hook_id].text
    ):
        raise PackageError("selected hook must exactly match first narration segment")
    for item in [*draft.hooks, *draft.segments]:
        if not set(item.claim_ids) <= known or (
            getattr(item, "factual", True) and not item.claim_ids
        ):
            raise PackageError("invalid claim reference")
        tokens(item.text)
        check_quantities(item.text, [content["claims"][key] for key in item.claim_ids])
    for text in [draft.title, draft.angle]:
        check_quantities(text, list(content["claims"].values()))
    if len({s.text.casefold() for s in draft.segments}) != len(draft.segments):
        raise PackageError("repeated narration segment")
    if any(
        re.search(r"welcome back|today we.{0,10}talk|like and subscribe", s.text, re.I)
        for s in draft.segments
    ):
        raise PackageError("generic introduction or engagement bait")


def build(draft, visuals, content, settings):
    check_draft(draft, content)
    visual_map = {v.segment_id: v for v in visuals.scenes}
    if len(visual_map) != len(visuals.scenes) or set(visual_map) != {
        s.segment_id for s in draft.segments
    }:
        raise PackageError("scene coverage mismatch")
    scenes, groups = [], []
    clock = 0.0
    for index, segment in enumerate(draft.segments):
        visual = visual_map[segment.segment_id]
        if visual.media_id not in content["media"]:
            raise PackageError("invalid media reference")
        asset = content["media"][visual.media_id]
        if settings.story_timing:
            duration = speech_seconds(segment.text)
        else:
            duration = estimate(segment.text, settings.words_per_minute)
            duration += settings.safety_seconds / len(draft.segments)
        end = round(clock + duration, 3)
        # Old approvals retain their original provisional framing and motion.
        cover = visual.framing == "cover"
        framing = (
            visual.framing
            if cover or visual.framing in {"contain", "fit_background"}
            else "contain"
        )
        scene = dict(
            scene_id=f"SC{index + 1}",
            order=index + 1,
            start=clock,
            end=end,
            duration=round(end - clock, 3),
            segment_ids=[segment.segment_id],
            narration=segment.text,
            claim_ids=segment.claim_ids,
            media_id=visual.media_id,
            media_type=asset["media_type"],
            purpose=visual.purpose,
            depiction="contextual",
            framing=framing,
            framing_fallback="protect subject; preserve essential diagram labels"
            if cover
            else "contain; preserve all labels; never stretch",
            motion=dict(
                preset=visual.motion if asset["media_type"] == "image" else "none",
                max_scale=1.20 if cover else 1.06,
                pan_fraction=0.15 if cover else 0.03,
                scope="full-screen shot plan" if cover else "contained image canvas",
            ),
            transition=dict(
                preset=visual.transition,
                duration=0.15 if visual.transition == "crossfade" else 0,
                overlap_inside_scene=True,
            ),
            attribution=asset["attribution"],
            timing="provisional_until_audio",
            subtitle_safe_area=dict(
                top=settings.safe_top, bottom=settings.safe_bottom, sides=settings.safe_sides
            ),
        )
        scenes.append(scene)
        groups.extend(
            captions(
                segment,
                {w.casefold() for w in visual.emphasis_words},
                balance=settings.balance_captions,
            )
        )
        clock = end
    if len({s["media_id"] for s in scenes}) < min(3, len(content["media"]), len(scenes)):
        raise PackageError("insufficient visual variety")
    if all(s["media_type"] == "image" and s["motion"]["preset"] == "none" for s in scenes):
        raise PackageError("static visual plan: add restrained image motion")
    if clock > settings.max_seconds:
        raise PackageError(f"excessive estimated duration: {clock:.2f}s > {settings.max_seconds}s")
    return scenes, groups, clock


def review_result(review, draft, settings):
    ids = {a["id"] for a in assertions(draft)}
    decisions = {d.assertion_id: d for d in review.decisions}
    if len(decisions) != len(review.decisions) or set(decisions) != ids:
        raise PackageError("incomplete factual review coverage")
    unused_hooks = {h.hook_id for h in draft.hooks if h.hook_id != draft.selected_hook_id}
    failures = [
        d.assertion_id + ": " + d.reason
        for d in review.decisions
        if not d.supported and d.assertion_id not in unused_hooks
    ]
    if failures:
        raise PackageError("unsupported factual assertion: " + "; ".join(failures))
    if set(review.scores) != set(WEIGHTS) or any(not 0 <= s <= 1 for s in review.scores.values()):
        raise PackageError("invalid editorial scores")
    total = sum(settings.editorial_weights[k] * v for k, v in review.scores.items())

    return dict(
        scores=review.scores,
        rejected_hook_ids=[
            d.assertion_id
            for d in review.decisions
            if not d.supported and d.assertion_id in unused_hooks
        ],
        total=total,
        outcome="WARNING" if total < settings.min_quality else "PASS",
        issues=review.issues,
        decisions=[d.model_dump() for d in review.decisions],
        interpretation="Editorial heuristics; not measured audience retention",
    )


def validate_production(package):
    from storytelling.content import brief

    if package.get("schema_version") != 1 or package.get("validation_status") != "ready":
        raise PackageError("production package not ready/version unsupported")
    ProductionPackage.model_validate(package)
    validate_package(package["input_package"])
    content = package["brief"]
    if content != brief(package["input_package"]):
        raise PackageError("content brief differs from validated input evidence/media")
    draft = Draft.model_validate(package["script"])
    if content.get("audience_version") or "editorial_plan" in package:
        from storytelling.storyboard import check_direction

        if not content.get("audience_version") or "editorial_plan" not in package:
            raise PackageError("missing narrative review")
        check_direction(package, draft)
    from storytelling.integrity import comparison_issue

    for row in assertions(draft):
        if row["id"].startswith("H") and row["id"] != draft.selected_hook_id:
            continue
        claims = [content["claims"][k] for k in row["claim_ids"] if k in content["claims"]]
        issue = comparison_issue(row["text"], claims or content["claims"].values())
        if issue:
            raise PackageError(issue)
    settings = Settings.model_validate(package["settings"])
    visuals = VisualPlan.model_validate(package["visual_plan"])
    expected, groups, duration = build(draft, visuals, content, settings)
    if expected != package["scenes"] or groups != package["subtitles"]:
        raise PackageError("timeline or subtitle coverage mismatch")
    if duration != package["estimated_seconds"] or package["narration"] != " ".join(
        s.text for s in draft.segments
    ):
        raise PackageError("narration/timing mismatch")
    review_result(Review.model_validate(package["review"]), draft, settings)
    full_review = Review.model_validate(package["full_review"])
    claim_decisions = [d for d in full_review.decisions if d.assertion_id in content["claims"]]
    if {d.assertion_id for d in claim_decisions} != set(content["claims"]) or any(
        not d.supported for d in claim_decisions
    ):
        raise PackageError("approved claim failed final evidence audit")
    visual_ids = {"V" + v.segment_id for v in visuals.scenes}
    visual_decisions = [d for d in full_review.decisions if d.assertion_id in visual_ids]
    if len(visual_decisions) != len(visual_ids) or any(not d.supported for d in visual_decisions):
        raise PackageError("missing or unsupported visual review")
    if package["audio"]["narration"] != package["narration"]:
        raise PackageError("audio planning narration differs from canonical script")
    if len({s["media_id"] for s in expected}) < min(3, len(content["media"]), len(expected)):
        raise PackageError("insufficient visual variety")
    return package


def select_supported_hook(draft, review):
    """Choose a previously generated, independently supported candidate; re-review is required."""
    decisions = {d.assertion_id: d for d in review.decisions}
    current = decisions.get(draft.selected_hook_id)
    if current is None or current.supported:
        return False
    candidates = [
        h for h in draft.hooks if decisions.get(h.hook_id) and decisions[h.hook_id].supported
    ]
    if not candidates:
        return False
    hook = candidates[0]
    draft.selected_hook_id = hook.hook_id
    draft.segments[0].text = hook.text
    draft.segments[0].claim_ids = list(hook.claim_ids)
    draft.segments[0].factual = True
    return True


def canonical_punctuation(draft):
    """Keep spoken words unchanged while giving TTS explicit sentence boundaries."""
    selected = next((h for h in draft.hooks if h.hook_id == draft.selected_hook_id), None)
    matched = selected is not None and draft.segments[0].text == selected.text
    for hook in draft.hooks:
        if not hook.text.endswith((".", "?", "!")):
            hook.text += "?" if hook.style == "question" else "."
    for segment in draft.segments:
        if not segment.text.endswith((".", "?", "!")):
            segment.text += "."
    if matched:
        draft.segments[0].text = selected.text
    return draft
