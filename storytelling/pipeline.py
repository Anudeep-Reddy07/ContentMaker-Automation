"""Checkpointed storytelling with independent evidence review and bounded correction."""

import hashlib
import html
import itertools
import json
import os
import re
import resource
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import urlsplit

from core.exceptions import PipelineError
from database.repository import Repository
from media.deduplicator import Deduplicator
from media.licensing import classify_license
from storytelling.content import (
    bibliography_only,
    brief,
    compact,
    complete_passages,
    enrich,
    literal_repair,
    omitted_actions,
    restore_media,
    retained_findings,
    scope_problem,
    source_context,
    stronger_than_evidence,
    suggested_omissions,
)
from storytelling.development import (
    CHECK,
    CHECK_EDITS,
    EDIT,
    LINE_EDIT,
    SCOPE,
    WRITE,
    BeatEdits,
    SpokenStory,
    anchor_time_clause,
    apply_duration_edit,
    compact_review,
    duration_edit,
    edit_review,
    evidence_cut,
    evidence_edits,
    line_request,
    narrative_order,
    prepare_numbers,
    qualification_edits,
    relation_edits,
    restore_predicates,
    scope_request,
    single_passage,
    tighten_links,
)
from storytelling.grounding import check_quantities, numerical_gap
from storytelling.integrity import (
    POLICY,
    MeaningDecision,
    MeaningReview,
    check_meaning,
    digest,
    repeated_proposition,
    restore_comparison_scope,
    seal,
)
from storytelling.models import Draft, PhraseRepairs, Review, VisualPlan
from storytelling.planning import (
    assertions,
    build,
    canonical_punctuation,
    check_draft,
    review_result,
    select_supported_hook,
    validate_production,
)
from storytelling.timing import estimate, tokens
from topics.assets import location_matches
from topics.llm import Deferred
from topics.models import ClaimDraft, EvidenceReview, ResearchDraft, Source, Topic, now
from topics.package import PackageError, validate_package, web_url
from topics.research import verify
from topics.store import Store

DRAFT_PROMPT = """Write a vertical Short as if telling a friend about a discovery. Deliver one surprising contrast or puzzle in everyday spoken English. Start fast. Use vivid, concrete nouns, active verbs and short, varied sentences. Let the viewer guess once if helpful. Reveal a clue at a time, then finish with a clear answer. Avoid formal summaries, hype, 'hidden secrets', statistics not in the claims, stage directions, generic hooks and filler.
Use ONLY the supplied C claims. When available, make the discovery process the story. Let the viewer follow the evidence to the result. Keep 'may' in tentative conclusions. Possible equal importance never means one factor wins. Never compare things unless a claim explicitly compares them. Preserve the exact subject, population, degree of certainty, comparisons, numbers and mechanism. Don't transfer a general feature to a named example. An alias identifies the source's subject only. Never diagnose a pictured example or rule out other causes. Ask why only if a cause is verified. Describe the action in plain language instead of naming an abstract behavior. Paraphrase and spell numbers and units aloud.
Write a short, specific title (2-5 words) people can read on a phone. Angle is the story's actual supported question or idea. Give three distinct hooks H1,H2,H3 of up to seven words. S1 repeats the selected hook exactly. Each following segment S2,S3,... is one spoken thought, usually 6-15 words. Use C IDs for all facts and implied premises, even in questions. Pure transitions may use factual=false and no IDs. Aim for 55-95 words when there are enough distinct facts. Shorten rather than repeat. End with a concrete payoff, never a new question."""
VISUAL_PROMPT = """Prefer actual accepted video for motion when duration permits, aiming for 40–70 percent footage for active subjects. Plan exactly one scene per narration segment, preserve its ID, and choose actual M-number assets. Use three distinct assets when available and enough segments, otherwise vary the available ones. Never reuse a clip. Match subject context honestly; no invented visuals or footage. Preserve comparison labels. Use cover with subject tracking except for diagrams whose labels need protection. Vary restrained motion to serve the story. An image-only story must use a slow push-in, pull-out or pan in at least one scene. Assets marked context_only can only illustrate that environment in a supporting scene, never as subject identification. No explanatory text beyond narration. emphasis_words must be words actually spoken; use sparingly. A cut or short crossfade must stay within the timeline. Do not generate code."""
REVIEW_PROMPT = """Fact check each C claim against the verbatim source_passages keyed by its ID. For title, angle, hooks H and spoken lines S, check meaning against their C claims. Title and angle have the entire evidence pool to draw from, not a requirement to mention every fact. Check implications across S lines, question premises and the selected hook. Preserve subgroup limits across sentences. Accept faithful paraphrases and harmless transitions.
Reject changes to period, place, certainty, quantities, group or causality. Similar is not identical. Possible parity cannot establish a winner or a definite cause. Some is not all. Do not transfer a trait to a named example. Give each ID a verdict and a short reason naming the supported or changed detail, never just "matches C1". Include changed qualifier and possible fix. Uncertain fails. Score the selected story 0-1. Separate style issues."""
HOOK_REVIEW_PROMPT = REVIEW_PROMPT + " Reassess all implications after changing the opening."
REPAIR_PROMPT = """Fix only the listed line IDs, one replacement per ID. Keep the cited facts and their exact scope. Preserve uncertainty and qualifiers. Keep a general trait separate from any named example. Use simple spoken English. A hook (S1 or H ID) is a question answered by this story, seven words maximum. All other spoken lines are short declarative sentences. For 'title' return 2-5 words and for 'angle' return a concise supported question. Use the exact IDs required by the response schema. No added details."""


def review_body(rows, payload, identity, selected):
    """Bind all reviewer decisions to exact text, evidence, scope and selection."""
    claims = payload["claims"]
    targets = []
    source_passages = {}
    sources = {}
    for row in rows:
        key = row["id"]
        if fixed_directions([row]):
            continue
        if key in claims:
            claim = claims[key]
            ids = [
                sources.setdefault(name, len(sources) + 1) for name in dict.fromkeys(identity[key])
            ]
            source_passages[key] = dict(
                verbatim=list(dict.fromkeys(e["excerpt"] for e in claim["evidence"])),
                source=ids,
                risk=claim["risk"],
                uncertainty=claim["uncertainty"],
            )
            # A literal source sentence needs only one copy in the request.
            # Keep the actual passage, its attribution and an independent
            # verdict for that ID even when no paraphrase was made.
            if source_passages[key]["verbatim"] == [claim["text"]]:
                targets.append(dict(id=key, claim_is_verbatim_excerpt=True))
            else:
                targets.append(dict(id=key, text=claim["text"]))
        else:
            # Titles and angles can draw on any approved claim. Never present an
            # empty evidence list to the reviewer as a reason to reject either.
            targets.append(
                dict(row, claim_ids=list(claims) if key in ("title", "angle") else row["claim_ids"])
            )
    return dict(
        subject=payload["subject"],
        selected_hook=selected,
        sources={v: k for k, v in sources.items()},
        source_passages=source_passages,
        assertions=sorted(targets, key=lambda x: x["id"] not in claims),
    )


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temporary.replace(path)


def fixed_directions(rows):
    """Only the renderer's exact nonfactual constant is locally decidable."""
    return [
        MeaningDecision(
            assertion_id=r["id"],
            supported=True,
            verdict="supported",
            reason="Local check: fixed staging instruction contains no factual assertion.",
            changed_qualifier=None,
            corrected_wording=None,
        )
        for r in rows
        if re.fullmatch(r"VS[1-9][0-9]*", r["id"])
        and r["text"] == "Context only."
        and not r["claim_ids"]
    ]


def local_failures(draft, claims, subject, hook_limit=8):
    """Locate repairable defects before spending the independent review call."""
    problems = {}
    for row in assertions(draft):
        key, text = row["id"], row["text"]
        relevant = row["claim_ids"] if key not in {"title", "angle"} else list(claims)
        if not set(relevant) <= claims.keys():
            continue  # Unknown references must fail structural validation.
        facts = [claims[k] for k in relevant]
        try:
            if key.startswith("H") and len(tokens(text)) > hook_limit:
                raise PackageError(f"shorten to {hook_limit - 1} spoken words")
            check_quantities(text, facts)
            if key.startswith(("H", "S", "title", "angle")):
                check_meaning(text, facts)
            if re.search(
                r"\b(?:destined|certain|inevitable|total devastation)\b", text, re.I
            ) and not any(
                re.search(r"\b(?:destined|certain|inevitable|total devastation)\b", c["text"], re.I)
                for c in facts
            ):
                raise PackageError(
                    "A forecast is not a certainty. Describe exactly what the team did and state only confirmed outcomes."
                )
            if scope_problem(subject, text, claims.values()):
                raise PackageError("keep general facts separate from the named example")
            source = " ".join(c["text"] for c in facts).casefold()
            words = text.casefold()
            if (
                "this behavior" in words
                and "this behavior" not in source
                and subject.casefold() in words
            ):
                raise PackageError("avoid attributing a general behavior to a species")
            if "speed" in source and "acceleration" in words and "acceleration" not in source:
                raise PackageError("speed is not acceleration")
        except ValueError as exc:
            problems[key] = str(exc)
    # A targeted rewrite can accidentally duplicate the next, protected
    # sentence, even if that sentence cites one additional claim.
    spoken = " ".join(s.text for s in draft.segments).casefold()
    missing_actions = [
        word
        for word in re.findall(r"\b[a-z]{4,}ing\b", draft.title.casefold())
        if word[:-3] not in spoken
    ]
    for first, second in zip(draft.segments[1:-1], draft.segments[2:], strict=True):
        if not first.claim_ids or not set(first.claim_ids) <= set(second.claim_ids):
            continue
        # A repair can change a pronoun into an unqualified plural, silently
        # transferring the preceding subgroup's behaviour to a whole class.
        group = re.match(
            r"(?:the )?((?:large|small|young|adult|older|younger|dominant) (males|females|adults|individuals))\b",
            first.text,
            re.I,
        )
        if (
            group
            and re.match(rf"{group[2]}\b", second.text, re.I)
            and any(
                group[1].lower() in e["excerpt"].lower()
                for k in first.claim_ids
                for e in claims.get(k, {}).get("supporting", [])
            )
        ):
            problems.setdefault(
                second.segment_id,
                (
                    f"Preserve the subgroup '{group[1]}'. Start with They to refer back to that group. "
                    "Explain only the purpose or effect of the preceding action in everyday words. "
                    "Do not repeat the physical description or broaden who does it."
                ),
            )
        left, right = (re.findall(r"[a-z]{4,}", s.text.casefold()) for s in (first, second))
        # If the cover promises an action but the voice repeats the same
        # phrase twice, spend the earlier beat on the missing action.
        for action in missing_actions:
            if not any(
                action in claims.get(k, {}).get("text", "").casefold() for k in first.claim_ids
            ):
                continue
            a, b = [
                [w for w in line if w not in {"those", "these", "their", "this", "that", "they"}]
                for line in (left, right)
            ]
            other = set(zip(b, b[1:], b[2:], strict=False))
            phrase = next(
                (" ".join(t) for t in zip(a, a[1:], a[2:], strict=False) if t in other), None
            )
            if phrase:
                problems.setdefault(
                    first.segment_id,
                    (
                        f"Show how the action happens. Mention {action} explicitly, keep the exact subgroup "
                        f"and use can. Do not repeat '{phrase}' or the purpose from the following line. "
                        "Use one short sentence that sets up that line."
                    ),
                )
                problems.setdefault(
                    "title",
                    f"Write a short curiosity question about {action} and what it can mean. "
                    "Keep the answer a surprise. Do not assume an individual's intent.",
                )
        if (
            len((set(left) & set(right)) - {"that", "their", "they", "with", "this", "from"}) >= 4
            and set(itertools.pairwise(left)) & set(itertools.pairwise(right))
            and not re.search(
                r"\b(no|not|never|unlike|but|only|except)\b|\d",
                first.text + " " + second.text,
                re.I,
            )
        ):
            problems.setdefault(
                first.segment_id,
                "This gives away the next line twice. Name the specific subgroup and show HOW the action happens, using an unused visible detail from the claim. Save the purpose and consequence for the next line.",
            )
            if draft.title.casefold().startswith("why "):
                problems.setdefault(
                    "title",
                    "Use a short concrete title about the visible signal. Avoid implying one explanation for all cases.",
                )
    return problems


def repair_lines(draft, claims, failures):
    """Map rejected IDs to the smallest independently checkable changes."""
    lines = {}
    for row in assertions(draft):
        key = row["id"]
        if key not in failures:
            continue
        canonical = draft.segments[0].segment_id if key == draft.selected_hook_id else key
        ids = row["claim_ids"] if key not in {"title", "angle"} else list(claims)
        lines[canonical] = dict(
            line=row["text"], issue=failures[key], facts=[claims[k]["text"] for k in ids]
        )
    return lines


def apply_repairs(draft, lines, repair):
    updates = {row.segment_id: row.text.strip() for row in repair.repairs}
    if set(updates) != set(lines) or len(repair.repairs) != len(updates):
        raise PackageError("repair must cover only the requested IDs")
    result = draft.model_copy(deep=True)
    for key in ("title", "angle"):
        if key in updates:
            setattr(result, key, updates[key])
    for segment in result.segments:
        if segment.segment_id in updates:
            text = updates[segment.segment_id]
            if segment is not result.segments[0] and text.endswith("?"):
                facts = lines[segment.segment_id]["facts"]
                if (
                    len(facts) != 1
                    or len(facts[0].split()) > 20
                    or re.match(r"^(it|they|this|those)\b", facts[0], re.I)
                ):
                    raise PackageError("repair failed to answer the question")
                text = facts[0]
            segment.text = text
    for hook in result.hooks:
        if hook.hook_id == result.selected_hook_id:
            hook.text = result.segments[0].text
        elif hook.hook_id in updates:
            hook.text = updates[hook.hook_id]
        if hook.text.endswith("?"):
            hook.style = "question"
    return Draft.model_validate(result.model_dump())


def split_opening(draft):
    """Preserve the answer if the writer grouped hook and explanation in S1."""
    first = draft.segments[0]
    hook = next((h for h in draft.hooks if h.hook_id == draft.selected_hook_id), None)
    if not hook or not first.text.startswith(hook.text + " "):
        return False
    rest = first.text[len(hook.text) :].strip()
    if not rest or len(draft.segments) >= 12 or not hook.text.endswith(("?", ".", "!")):
        return False
    draft.segments.insert(1, first.model_copy(update=dict(text=rest)))
    first.text = hook.text
    for i, seg in enumerate(draft.segments, 1):
        seg.segment_id = f"S{i}"
    return True


def bind_opening(draft, claims):
    """Use the chosen hook as the opening before any checks or independent review."""
    split_opening(draft)
    selected = next((h for h in draft.hooks if h.hook_id == draft.selected_hook_id), None)
    opening = draft.segments[0]
    if (
        selected
        and set(selected.claim_ids) <= claims.keys()
        and set(opening.claim_ids) <= claims.keys()
    ):
        opening.text = selected.text
        opening.claim_ids = selected.claim_ids.copy()
        opening.factual = True
        if len(claims) == 1 and len(draft.segments) > 3 and selected.style == "question":
            # A padded single-answer draft is unusable. Retain the question and
            # supply only the approved answer, still subject to full review.
            key, claim = next(iter(claims.items()))
            if 0 < len(claim["text"]) <= 500:
                answer = draft.segments[1].model_copy(
                    update=dict(segment_id="S2", text=claim["text"], claim_ids=[key], factual=True)
                )
                draft.segments = [opening, answer]
                draft.structure = "compact"


def faithful_revision(draft, claims, failures):
    """Use reviewed propositions for rejected fields only. All changes return to review."""
    revised = draft.model_copy(deep=True)
    changed = False
    for segment in revised.segments:
        if segment.segment_id not in failures or not segment.claim_ids:
            continue
        text = " ".join(claims[key]["text"] for key in segment.claim_ids)
        if segment is revised.segments[0] and len(tokens(text)) > 8:
            return None  # Route to targeted rewriting instead of an invalid literal hook.
        if text != segment.text and len(text) <= 500:
            segment.text = text
            if segment is revised.segments[0]:
                for hook in revised.hooks:
                    if hook.hook_id == revised.selected_hook_id:
                        hook.text = text
            changed = True
    if "angle" in failures:
        central = next(
            (c["text"] for c in claims.values() if c.get("central")),
            next(iter(claims.values()))["text"],
        )
        if len(central) <= 250 and central != draft.angle:
            revised.angle = central
            changed = True
    if changed:
        # Several failed sentences can reduce to exactly the same supported proposition.
        protected = {s.text.casefold() for s in revised.segments if s.segment_id not in failures}
        kept = []
        for index, segment in enumerate(revised.segments):
            key = segment.text.casefold()
            if index and segment.segment_id in failures and key in protected:
                continue
            protected.add(key)
            kept.append(segment)
        if len(kept) < 2:
            return None
        revised.segments = kept
        return revised
    return None


def visual_brief(payload, content):
    media = {}
    for key, data in payload["media"].items():
        item = dict(data)
        if item.get("media_type") == "video" and not item.get("title"):
            path = urlsplit(content["media"][key].get("source_page_url") or "").path
            item["search_hint_only"] = path.rstrip("/").split("/")[-1][:100].replace("-", " ")
        media[key] = item
    return media


def plan_context(draft, media, settings):
    """Assign approved assets to compatible time slots, never assert visual proof."""
    scenes = []
    used = set()
    for i, segment in enumerate(draft.segments):
        words = set(re.findall(r"[a-z]{4,}", segment.text.lower()))
        seconds = estimate(segment.text, settings.words_per_minute) * 1.25 + 0.5
        options = []
        for key, item in media.items():
            video = item.get("media_type") == "video"
            activity = item.get("activity_claims")
            approved_for = item.get("visual_use", {}).get("segments")
            if approved_for:
                if segment.segment_id not in approved_for or (not i and activity):
                    continue
            elif activity:
                if (
                    not i
                    or not set(activity).intersection(segment.claim_ids)
                    or not location_matches(item, segment.text)
                ):
                    continue
            elif item.get("context_only") and item["context_only"] not in words:
                continue
            if video:
                length = (
                    item.get("clip_window")
                    or (0, item.get("analysis_window_seconds") or item.get("duration") or 0)
                )[1]
                if (
                    length < min(seconds, 1.5)
                    or len(item.get("frame_evidence", [])) < 3
                    or item.get("subject_status") != "verified"
                ):
                    continue
            label = (
                (item.get("title") or "") + " " + urlsplit(item.get("source_page_url") or "").path
            )
            common = words.intersection(re.findall(r"[a-z]{4,}", label.lower())) - {
                "from",
                "with",
                "into",
                "this",
                "when",
                "that",
                "their",
            }
            options.append(
                (
                    key not in used,
                    video and (i % 2 == 0 or bool(common) or bool(activity)),
                    -length if video else 0,
                    len(common),
                    item.get("final_score", 0),
                    key,
                )
            )
        if not options:
            raise PackageError("no suitable media reference for duration")
        key = max(options)[-1]
        used.add(key)
        scenes.append(
            dict(
                segment_id=segment.segment_id,
                media_id=key,
                purpose="Context only.",
                framing="cover",
                motion="none"
                if media[key]["media_type"] == "video"
                else ["push_in", "pull_out", "pan_horizontal"][i % 3],
                transition="cut" if i % 2 == 0 else "crossfade",
                emphasis_words=[max(words, key=lambda s: (len(s), s))] if words else [],
            )
        )
    return VisualPlan(scenes=scenes)


def prefer_matching_motion(visuals, draft, media, settings):
    """Prefer comparable, temporally verified subject footage over a still for an action."""
    if any(media.get(v.media_id, {}).get("media_type") != "image" for v in visuals.scenes):
        return
    pairs = []
    for segment in draft.segments:
        words = set(re.findall(r"[a-z]{4,}", segment.text.casefold()))
        visual = next((v for v in visuals.scenes if v.segment_id == segment.segment_id), None)
        if not visual:
            continue
        still = media[visual.media_id]
        for key, clip in media.items():
            if (
                clip.get("media_type") != "video"
                or clip.get("context_only")
                or clip.get("subject_status") != "verified"
                or len(clip.get("frame_evidence", [])) < 3
            ):
                continue
            label = " ".join(
                [clip.get("title") or "", urlsplit(clip.get("source_page_url") or "").path]
            )
            matches = words.intersection(re.findall(r"[a-z]{4,}", label.casefold())) - {
                "video",
                "with",
                "from",
                "this",
                "that",
                "their",
                "they",
                "when",
                "into",
            }
            if (
                not matches
                or clip["subject_score"] < still["subject_score"]
                or clip["final_score"] + 0.05 < still["final_score"]
            ):
                continue
            available = (
                clip.get("clip_window")
                or (0, clip.get("analysis_window_seconds") or clip.get("duration") or 0)
            )[1]
            duration = estimate(segment.text, settings.words_per_minute)
            if duration * 1.25 + 0.5 < available:
                pairs.append((len(matches), duration, key, visual))
    if pairs:
        _, _, key, visual = max(pairs, key=lambda pair: pair[:2])
        visual.media_id = key
        visual.motion = "none"
        if getattr(visual, "framing", None) != "cover":
            visual.framing = "contain"


def prior_claim_reviews(saved, previous, current):
    """Recover only identical evidence decisions bound to a prior independent request."""
    if previous["brief"]["claims"] != current or previous.get("approval", {}).get("digest") != seal(
        previous
    ):
        return []
    draft = Draft.model_validate(previous["script"])
    payload = compact(previous["brief"])
    rows = (
        assertions(draft)
        + [dict(id=k, text=c["text"], claim_ids=[k]) for k, c in payload["claims"].items()]
        + [
            dict(id="V" + v["segment_id"], text=v["purpose"], claim_ids=[])
            for v in previous["visual_plan"]["scenes"]
        ]
    )
    for key, value in saved.get("prior_reviews", {}).items():
        if value != previous["full_review"]:
            continue
        body = dict(assertions=rows, claims=payload["claims"], media_policy=payload["media_policy"])
        if key.startswith("hook_review_"):
            body["selected_hook_id"] = draft.selected_hook_id
        if saved.get("bindings", {}).get(key) == digest(
            [POLICY, HOOK_REVIEW_PROMPT if key.startswith("hook_review_") else REVIEW_PROMPT, body]
        ):
            return [
                d
                for d in MeaningReview.model_validate(value).decisions
                if d.assertion_id in current and d.supported
            ]
    return []


def missing_reviews(rows, review):
    expected = {r["id"] for r in rows}
    seen = [d.assertion_id for d in review.decisions]
    if len(set(seen)) != len(seen) or set(seen) - expected:
        raise PackageError("duplicate or unknown review decision")
    return [r for r in rows if r["id"] not in seen]


def merge_repeated_action(draft):
    """Join an exact repeated action to its purpose without generating any new words."""
    # Leave both the approved hook and the closing beat intact.
    for i in range(1, len(draft.segments) - 2):
        first, second = draft.segments[i : i + 2]
        if not (
            first.factual
            and second.factual
            and first.claim_ids
            and first.claim_ids == second.claim_ids
        ):
            continue
        action = re.search(r", ([a-z]{3,})ing (?:their )?([a-z]+)\.$", first.text)
        if not action or re.search(r"\b(?:never|no|not|without|unlike|except)\b", first.text, re.I):
            continue
        overlap = rf"They {action[1]} (?:their )?{action[2]} (to [a-z][^.!?]*\.)"
        purpose = re.fullmatch(overlap, second.text)
        if not purpose:
            continue
        joined = first.text[:-1] + " " + purpose[1]
        if len(tokens(joined)) <= 18:
            edited = draft.model_copy(deep=True)
            edited.segments[i].text = joined
            del edited.segments[i + 1]
            return edited
    return draft


def trim_answer(draft):
    """Keep a repeated answer for the payoff, then review the new sequence."""
    draft = merge_repeated_action(draft)
    if len(draft.segments) < 5 or not draft.segments[0].text.endswith("?"):
        return draft
    setup, payoff = draft.segments[1], draft.segments[-1]
    if not setup.claim_ids or not set(setup.claim_ids) <= set(payoff.claim_ids):
        return draft
    if re.search(
        r"\d|\b(?:no|not|never|instead|unlike|except|only)\b", setup.text + " " + payoff.text, re.I
    ):
        return draft

    def terms(s):
        return {
            t.removesuffix("s")
            for t in re.findall(r"[a-z]{4,}", s.text.casefold())
            if t
            not in {
                "that",
                "this",
                "they",
                "their",
                "with",
                "just",
                "much",
                "maybe",
                "might",
                "could",
                "would",
            }
        }

    answer = terms(payoff)
    if len(answer) < 3 or not answer <= terms(setup):
        return draft
    result = draft.model_copy(deep=True)
    del result.segments[1]
    return result


def recut_review(previous, draft, content, body):
    """Reuse only untouched claims and unused hooks of the exact approved source."""
    if (
        previous.get("approval") != dict(policy=POLICY, status="supported", digest=seal(previous))
        or previous["brief"]["claims"] != content["claims"]
        or trim_answer(Draft.model_validate(previous["script"])) != draft
    ):
        raise PackageError("stale recut source")
    validate_production(previous)
    inactive = {h.hook_id for h in draft.hooks if h.hook_id != draft.selected_hook_id}
    retained = inactive | set(content["claims"])
    decisions = [
        d
        for d in MeaningReview.model_validate(previous["full_review"]).decisions
        if d.assertion_id in retained
    ]
    payload = dict(
        subject=body["subject"],
        approved={
            key: dict(
                text=claim["text"],
                risk=claim["risk"],
                uncertainty=claim.get("contradictory", []),
                verbatim=body["source_passages"][key]["verbatim"],
            )
            for key, claim in content["claims"].items()
        },
        assertions=[row for row in body["assertions"] if row["id"] not in retained],
    )
    return payload, decisions


def unchanged_decisions(previous, draft, content):
    """Keep sealed evidence checks, never reuse approval of the spoken sequence."""
    if previous.get("approval") != dict(
        policy=POLICY, status="supported", digest=seal(previous)
    ) or any(previous["brief"][k] != content[k] for k in ("topic", "claims", "sources")):
        return []
    validate_production(previous)
    old = Draft.model_validate(previous["script"])
    keys = set(content["claims"]) | {
        h.hook_id
        for h in draft.hooks
        if h in old.hooks and h.hook_id not in (old.selected_hook_id, draft.selected_hook_id)
    }
    return [
        d
        for d in MeaningReview.model_validate(previous["full_review"]).decisions
        if d.assertion_id in keys and d.supported
    ]


def scoped_review(previous, draft, retained, body, *, whole_sequence=False):
    """A short recut can reuse only identical, validated decisions.

    A change of order, title, selected hook or evidence needs the normal review.
    S1 always receives a new contextual decision on the entire current story.
    """
    original = Draft.model_validate(previous["script"])
    old_ids = [s.segment_id for s in original.segments]
    if (
        not set(body["facts"]) <= {d.assertion_id for d in retained}
        or old_ids != [s.segment_id for s in draft.segments]
        or old_ids[0] != "S1"
        or original.model_dump(exclude={"segments"}) != draft.model_dump(exclude={"segments"})
    ):
        return None
    changed = {
        s.segment_id for s, old in zip(draft.segments, original.segments, strict=True) if s != old
    }
    prompt = edit_review(draft, body, set(old_ids) if whole_sequence else changed)
    check = {r["id"] for r in prompt["assertions"]}
    decisions = [
        d
        for d in MeaningReview.model_validate(previous["full_review"]).decisions
        if d.assertion_id not in check and not d.assertion_id.startswith("V")
    ]
    return prompt, decisions


class Pipeline:
    def __init__(self, settings, llm, db, core, client, output):
        self.settings, self.llm, self.db, self.core, self.client = settings, llm, db, core, client
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.started = time.perf_counter()
        self.stage = "load"
        self.saved = {}
        self.topic_id = None
        self.revisions = 0
        self.metrics = {}

    def checkpoint(self, status="script_generating"):
        self.saved.update(status=status, updated_at=now(), stage=self.stage)
        if self.topic_id:
            with self.db.cursor() as cursor:
                cursor.execute(
                    "INSERT INTO production_status(topic_id,status,payload) VALUES (?,?,?) ON CONFLICT(topic_id) DO UPDATE SET status=excluded.status,payload=excluded.payload",
                    (self.topic_id, status, json.dumps(self.saved)),
                )
        with (self.output / "execution.log").open("a") as log:
            log.write(f"{now()} {self.stage}: {status}\n")

    async def call(self, key, instruction, payload, schema):
        self.stage = key
        self.checkpoint()
        binding = digest([POLICY, instruction, payload])
        bindings = self.saved.setdefault("bindings", {})
        if key in self.saved and (
            bindings.get(key) == binding or (key == "draft" and key not in bindings)
        ):
            return schema.model_validate(self.saved[key])
        response = await self.llm.ask(instruction, payload, schema)
        bindings[key] = binding
        self.saved[key] = response.model_dump()
        self.checkpoint()
        return response

    async def audit_claim_edits(self, archive, claims, changes, key="scope_evidence"):
        """A suggested correction is untrusted until its exact passages are rechecked."""
        documents = [
            Source.model_validate(s)
            for r in json.loads(archive.read_text())
            if r["topic_id"] == self.topic_id
            for s in r["sources"]
            if s.get("credible")
        ]
        proposal = ResearchDraft(
            claims=[
                ClaimDraft(
                    text=changes[k],
                    central=claims[k]["central"],
                    risk=claims[k]["risk"],
                    supporting=claims[k]["supporting"],
                )
                for k in changes
            ]
        )
        pairs = [
            dict(id=f"{i}:s:{j}", claim=c.text, excerpt=e.excerpt)
            for i, c in enumerate(proposal.claims)
            for j, e in enumerate(c.supporting)
        ]
        verdict = await self.call(
            key,
            "Identify whole claims supported directly by the corresponding passage. Reject added details or changes in scope. Use the exact pair IDs.",
            dict(pairs=pairs),
            EvidenceReview,
        )
        audited = verify(proposal, documents, verdict, "adaptive")
        for key, c in zip(changes, audited, strict=True):
            if c.verification_status != "Supported" or stronger_than_evidence(c.model_dump()):
                raise PackageError("scope correction lacks independent evidence: " + key)
            claims[key] = c.model_dump()

    async def recover_actions(self, package, archive):
        """Independently review the missing actions before recutting an interrupted story."""
        claims = brief(package)["claims"]
        changes = {}
        for proposal in omitted_actions(self.output / "expanded_claims.json"):
            if any(c["text"] == proposal["text"] for c in claims.values()):
                continue
            key = f"C{len(claims) + 1}"
            claims[key] = proposal
            changes[key] = proposal["text"]
        if not changes:
            raise PackageError("No newly supported development available for the event")
        await self.audit_claim_edits(archive, claims, changes, "action_review")
        package["verified_claims"] = list(claims.values())
        validate_package(package)
        self.saved.pop("draft", None)
        self.saved.update(
            enriched=package["verified_claims"],
            new_development=len(changes),
            action_keys=list(changes),
        )
        self.checkpoint()

    async def reconsider_claims(self, archive):
        """On recovery, recheck a reviewer's narrow correction once, with a fresh story audit."""
        from topics.media import activity_query

        saved = self.saved
        reviews = sorted(k for k in saved if re.fullmatch(r"review_\d+", k))
        if not reviews or "before_omission" in saved or not saved.get("draft"):
            return
        original = saved["revised_evidence"]["verified_claims"]
        claims = {f"C{i}": claim for i, claim in enumerate(original, 1)}
        changes = suggested_omissions(claims, saved[reviews[-1]]["decisions"])
        if not changes:
            return
        draft = Draft.model_validate(saved["draft"])
        cue = activity_query(claims, draft.segments)
        prior_key = digest([cue, claims])
        await self.audit_claim_edits(archive, claims, changes)
        # Retain the complete failed decisions. Never reuse any of them as
        # approval for new claims, even when every spoken line stayed the same.
        rejected = {
            d["assertion_id"]
            for key in reviews
            for d in saved[key]["decisions"]
            if not d["supported"]
        }
        draft.segments = [
            line
            for line in draft.segments
            if line.factual
            or line.segment_id not in rejected
            or line in (draft.segments[0], draft.segments[-1])
        ]
        # Keep the scope of an earlier setup if its citations are identical.
        if saved.get("prior_scripts"):
            old = saved["prior_scripts"][-1]["script"]
            setup = Draft.model_validate(old["script"]).segments[1]
            if (
                re.match(r"In (?:a study|an experiment)\b", setup.text, re.I)
                and setup.segment_id == draft.segments[1].segment_id
                and setup.claim_ids == draft.segments[1].claim_ids
                and all(claims[k] == old["brief"]["claims"][k] for k in setup.claim_ids)
            ):
                draft.segments[1] = setup
        opening = draft.segments[0].text
        if opening.endswith("?") and len(opening) <= 38 and draft.title.endswith("?"):
            draft.title = opening
        search = saved.get("activity_pass", {})
        if cue and search.get("key") == prior_key and cue == activity_query(claims, draft.segments):
            search["key"] = digest([cue, claims])
        saved["before_omission"] = dict(
            claims=original, draft=saved["draft"], reviews={key: saved.pop(key) for key in reviews}
        )
        saved["enriched"] = saved["revised_evidence"]["verified_claims"] = list(claims.values())
        saved["draft"] = draft.model_dump()
        saved.setdefault("bindings", {}).pop("draft", None)
        self.checkpoint()

    async def repair_scope(self, package, archive):
        """Correct an unpublished cut in place. Recheck any narrowed optional claims first."""
        draft = Draft.model_validate(self.saved["draft"])
        content = brief(package)
        claims = content["claims"]
        issues = self.saved["repair_scope"].copy()
        for left, right in itertools.pairwise(draft.segments):
            if issues.get(right.segment_id, "").startswith("Preserve the subgroup"):
                # The same action supplies both the visual clue and its purpose.
                # Give the writer only that evidence and recheck both statements.
                right.claim_ids = left.claim_ids.copy()
                issues[left.segment_id] = (
                    "Keep this specific subgroup, 'can' and the visible action. "
                    "Make the sentence conversational. Show how it looks. Leave the purpose for the next beat."
                )
                issues["title"] = (
                    f"Turn this moment into a 2-5 word question for a phone screen: {left.text} "
                    "Name the action. No implied frequency or certainty. End with a question mark."
                )
                draft.angle = draft.segments[0].text
        lines = repair_lines(draft, claims, issues)
        if self.saved.get("line_revision"):
            request = line_request(draft, claims, issues)
            request["subject"] = content["topic"]["primary_subject"]
            if set(request["lines"]) != set(lines):
                raise PackageError("invalid line edit scope")
            patch = await self.call("line_patch", LINE_EDIT, request, PhraseRepairs)
            corrected = apply_repairs(draft, lines, patch)
            if "S1" in issues and corrected.segments[0].text.endswith("?"):
                # Never leave the prior opening's rejected premise in the teaser.
                corrected.angle = corrected.segments[0].text
            self.saved.update(draft=corrected.model_dump())
            self.saved.pop("repair_scope")
            self.saved.setdefault("bindings", {}).pop("draft", None)
            self.checkpoint()
            return
        # On a reopened comparison, fix clipped question grammar and any
        # estimate reported as direct measurement in the same patch request.
        subject = content["topic"]["primary_subject"]
        if any("ordinary material" in item["issue"] for item in lines.values()):
            # Keep the object's identity clear from the setup through the
            # payoff, particularly when the intervening line says "the move".
            draft.angle = draft.segments[0].text
            identities = source_context(package, archive)
            clarify = {}
            for s in draft.segments[1:]:
                if s.segment_id in lines:
                    continue
                if re.match(r"^(the|this) (move|action|motion|process)\b", s.text, re.I):
                    clarify[s.segment_id] = (
                        "Name the actual action. Say what it produces in simple spoken English."
                    )
                elif re.search(r"\b(?:surface|coating|lining) of\b", s.text, re.I):
                    names = {
                        item["identity_excerpt"]
                        for k in s.claim_ids
                        for item in identities.get(k, [])
                        if item.get("identity_excerpt")
                    }
                    clarify[s.segment_id] = (
                        "Name the specific subject here. Describe its surface layers plainly. "
                        "Leave out technical names for substances. Subject identification: "
                        + (next(iter(names)) if len(names) == 1 else subject)
                    )
            lines.update(repair_lines(draft, claims, clarify))
        if any("Contextual footage" in item["issue"] for item in lines.values()):
            # Fix the framing in the same request. Keep the named subgroup
            # and describe its actions without inferring an individual's motive.
            lines.update(
                repair_lines(
                    draft,
                    claims,
                    {
                        s.segment_id: (
                            "Describe what the specific subgroup can do in plain spoken English. "
                            "Keep the subgroup and replace the abstract label with a concrete detail."
                        )
                        for s in draft.segments
                        if s.segment_id not in lines
                        and re.search(
                            r"\bbehaviou?ral (?:display|response|pattern)\b", s.text, re.I
                        )
                    },
                )
            )
        if any("possible equality" in item["issue"] for item in lines.values()):
            extra_lines = {}
            for s in draft.segments:
                if s.segment_id in lines:
                    continue
                if re.search(r"\b(?:did|does|is|was) " + re.escape(subject) + r"\b", s.text, re.I):
                    extra_lines[s.segment_id] = (
                        "Use the natural article before the subject where needed. Ask about it without implying a cause."
                    )
                elif any("estimate" in claims[k]["text"] for k in s.claim_ids):
                    extra_lines[s.segment_id] = (
                        "Tell how researchers found this clue. Keep the sample and what it helped estimate distinct. Use conversational wording."
                    )
            lines.update(repair_lines(draft, claims, extra_lines))
        mapped = {
            m["claim_id"] for asset in content["media"].values() for m in asset["claim_mapping"]
        }
        revise = {}
        for key, c in claims.items():
            if c["claim_id"] in mapped or c.get("contradictory") or c["risk"] != "ordinary":
                continue
            excerpts = [e["excerpt"] for e in c["supporting"]]
            extra = [
                w
                for w in re.findall(
                    r"\b(?:military|secret|underground|significantly|necessary|permanent|exclusively)\b",
                    c["text"].casefold(),
                )
                if w not in " ".join(excerpts).casefold()
            ]
            if extra:
                revise[key] = dict(line=c["text"], omit=extra, passages=excerpts)
        ids = {k: s.claim_ids for s in draft.segments if (k := s.segment_id) in lines}
        instructions = REPAIR_PROMPT
        if "source_qualifiers" in self.saved:
            for key, problem in self.saved["source_qualifiers"].items():
                c = claims[key]
                revise[key] = dict(
                    line=c["text"], issue=problem, passages=[e["excerpt"] for e in c["supporting"]]
                )
            instructions += (
                " Correct C entries first, using their exact passages. For S entries use only those corrected facts and the unflagged facts supplied. "
                "Keep the same overall spoken length. Prefer an intriguing short question for the hook. "
                "Make each line conversational and specific. Translate jargon into plain words. For a proposed mechanism keep 'may' or 'likely' explicit. "
                "Preserve qualifiers naturally without padding. Keep the final concrete consequence connected to the story."
            )
        if revise:
            instructions += (
                " For any C fields return a narrowed version of the claim supported directly by its passages. Remove every listed modifier or incidental detail. "
                "No names absent from the evidence. For S fields use only the corresponding corrected claims, not the original overstatement. "
            )
        if package.get("story_profile"):
            instructions = SCOPE + (
                " For events: preserve a supported year if possible. Omit monetary figures and incidental measurements. Prefer ordinary words and the specific people at risk. Do not imply a hazard was certain, that a forecast was exact, or that all earlier activity began at the climax. Keep concrete figures for verified outcomes with qualifiers, and avoid technical acronyms."
                if package["story_profile"]["format"] == "chronology"
                else ""
            )
            request = scope_request(draft, claims, lines, revise)
        else:
            instructions += " Tell one connected story. Introduce clues before the explanation. Use no new numbers. Do not rewrite protected lines."
            request = dict(
                subject=content["topic"]["primary_subject"],
                lines={**lines, **revise},
                citations=ids,
                story=[s.text for s in draft.segments],
            )
        patches = await self.call("scope_patch", instructions, request, PhraseRepairs)
        changes = {p.segment_id: p.text for p in patches.repairs}
        if set(changes) != set(lines) | set(revise) or len(changes) != len(patches.repairs):
            raise PackageError("incomplete scope correction")
        draft = apply_repairs(
            draft,
            lines,
            patches.model_copy(
                update={"repairs": [p for p in patches.repairs if p.segment_id in lines]}
            ),
        )
        if revise:
            await self.audit_claim_edits(archive, claims, {key: changes[key] for key in revise})
            if package.get("story_profile") and any(numerical_gap(claims[k]) for k in revise):
                draft = await self.recover_composite(draft, claims, revise, archive)
            self.saved["corrected_links"] = {
                previous["claim_id"]: claims[f"C{i}"]["claim_id"]
                for i, previous in enumerate(package["verified_claims"], 1)
            }
            self.relink(package)
        package["verified_claims"] = list(claims.values())
        validate_package(package)
        self.saved.update(enriched=package["verified_claims"], draft=draft.model_dump())
        self.saved.pop("repair_scope")
        self.saved.setdefault("bindings", {}).pop("draft", None)
        self.checkpoint()

    async def recover_composite(self, draft, claims, revise, archive):
        """One extractive fallback if a rewrite still combined incompatible evidence."""
        exact = {}
        for key in revise:
            c = claims[key]
            if not numerical_gap(c) and len(c["supporting"]) < 2:
                continue
            if anchor := single_passage(c):
                claims[key] = dict(c, supporting=[anchor])
                exact[key] = anchor["excerpt"]
        if not exact:
            raise PackageError("revised quantity lacks consistent evidence")
        await self.audit_claim_edits(archive, claims, exact, "anchor_evidence")
        if any(numerical_gap(claims[k]) for k in revise):
            raise PackageError("conflicting quantities after exact passage check")
        problems = {
            s.segment_id: "Use the one verified event. Keep the period, location, people and their distinct roles accurate. Avoid stating the outcome early."
            for s in draft.segments
            if exact.keys() & set(s.claim_ids)
        }
        problems.update(local_failures(draft, claims, ""))
        for s in draft.segments:
            if s.claim_ids and any(claims[k]["risk"] == "quantitative" for k in s.claim_ids):
                problems.setdefault(
                    s.segment_id,
                    "Retain only the quantity and specific action in this fact. Drop other measurements or guesses.",
                )
        problems[draft.segments[-1].segment_id] = (
            "Resolve the stakes through the actual outcome. Give the human impact, preserving qualifiers like more than. Leave out financial details and hypotheticals."
        )
        lines = repair_lines(draft, claims, problems)
        edits = await self.call(
            "anchor_lines",
            REPAIR_PROMPT
            + " Speak as a storyteller. Preserve total story length. Use a verified year early. Keep one simple detail per beat. Avoid acronyms. Include real outcomes and stick to the sequence. No hype, invented certainty or invented danger. Paraphrase the facts in your own words.",
            scope_request(draft, claims, lines, {}),
            PhraseRepairs,
        )
        return apply_repairs(draft, lines, edits)

    def relink(self, package):
        """Only the claim identity changes. Preserve the original depiction and rights."""
        replacements = self.saved.get("corrected_links", {})
        for asset in package["accepted_media"]:
            for link in asset["claim_mapping"]:
                link["claim_id"] = replacements.get(link["claim_id"], link["claim_id"])

    def rebuild_declined_story(self, package):
        """Every assertion failed. Keep the ledger, mapped claims and distinct supported observations."""
        if self.saved.get("declined_audit") or not self.saved.get("scope_evidence"):
            return
        previous = self.saved["draft"]
        used = {k for s in previous["segments"] for k in s["claim_ids"]}
        mapped = {m["claim_id"] for a in package["accepted_media"] for m in a["claim_mapping"]}
        claims = brief(package)["claims"]
        keep = [c for c in claims.values() if c["claim_id"] in mapped]
        anchors = " ".join(e["excerpt"].casefold() for c in keep for e in c["supporting"])
        # For two paraphrases drawn from one passage, prefer the one explaining
        # the most new source material beyond the mandatory mapped claims.
        strongest = {}
        for key, c in claims.items():
            if c in keep or key not in used:
                continue
            citations = tuple(x["excerpt"] for x in c["supporting"])
            terms = set(re.findall(r"[a-z]{5,}", c["text"].casefold()))
            novelty = sum(t in " ".join(citations).casefold() and t not in anchors for t in terms)
            if citations not in strongest or novelty > strongest[citations][0]:
                strongest[citations] = (novelty, c)
        keep.extend(c for _, c in strongest.values())
        self.saved["declined_audit"] = {
            k: self.saved.pop(k) for k in ("draft", "review_0", "enriched", "bindings")
        }
        package["verified_claims"] = keep
        self.saved["enriched"] = keep
        self.checkpoint()

    async def event_photos(self, package):
        """Supplement generic present-day views with licensed event images."""
        from topics.assets import modern_stand_in, repeat_scans, same_species, species_identity
        from topics.media import event_images

        media = package["accepted_media"]
        profile = package.get("story_profile")
        if os.getenv("LOCAL_SCENES") != "1" or not profile:
            return
        species = species_identity(package["topic"])
        event = profile["format"] == "chronology"
        if not event and not species:
            return
        folder = self.output / "media" / "event"
        if (
            self.saved.get("event_photos") == []
            and (folder / "execution.log").is_file()
            and not (folder / "report.json").is_file()
            and not self.saved.get("event_retry")
        ):
            folder.rename(folder.with_name("interrupted-event"))
            self.saved.pop("event_photos")
            self.saved["event_retry"] = True
        pool = [
            m
            for m in media
            if (not species or same_species(m, species)) and (not event or not modern_stand_in(m))
        ]
        if len(pool) < 8 and "event_photos" not in self.saved:
            self.stage = "event_photos"
            self.saved["event_photos"] = []
            self.checkpoint()
            try:
                self.saved["event_photos"] = await event_images(
                    self.core, Repository(self.db), self.client, self.output, package["topic"]
                )
            except (PipelineError, OSError, ValueError) as exc:
                self.metrics["event_photos_warning"] = type(exc).__name__
            self.checkpoint()
        dedup = Deduplicator()
        before = len(media)
        for m in media:
            dedup.register(
                candidate_id=m["candidate_id"],
                url=m["media_url"],
                content_sha256=m["content_sha256"],
                phash=m.get("phash"),
            )
        links = [
            dict(claim_id=c["claim_id"], relation="subject_context", verified_fact_depiction=False)
            for c in package["verified_claims"]
            if c["central"]
        ]
        for m in self.saved.get("event_photos", []):
            path = (self.output / m["artifact_path"]).resolve()
            identity = dict(
                url=m["media_url"], content_sha256=m["content_sha256"], phash=m.get("phash")
            )
            if (
                not path.is_relative_to(self.output.resolve())
                or not path.is_file()
                or hashlib.sha256(path.read_bytes()).hexdigest() != m["content_sha256"]
                or dedup.check(**identity).is_duplicate
            ):
                continue
            if species and not same_species(m, species):
                continue
            item = dict(m, event_image=event, claim_mapping=links)
            try:
                validate_package(dict(package, accepted_media=[*media, item]))
            except PackageError:
                continue
            media.append(item)
            pool.append(item)
            dedup.register(candidate_id=m["candidate_id"], **identity)
        self.metrics["additional_event_images"] = len(media) - before
        repeated = repeat_scans(pool, self.output) if event else set()
        allowed = [m for m in pool if m["candidate_id"] not in repeated]
        self.metrics["excluded_visuals"] = {
            m["candidate_id"]: "alternate scan"
            if m["candidate_id"] in repeated
            else "unconfirmed species"
            if species
            else "present-day stock participant"
            for m in media
            if m not in allowed
        }
        package["accepted_media"] = allowed
        validate_package(package)

    async def illustrate(self, package, draft, plan):
        """An existing clip never suppresses a search for a different narrative beat."""
        from topics.illustration import attach, footage
        from topics.visual_roles import (
            cues,
            describe_subject,
            historical,
            identifies,
            safe_substitute,
            words,
        )

        self.stage = "illustrations"
        self.checkpoint()
        topic = package["topic"]
        claims = brief(package)["claims"]
        pool = []
        options = cues(topic, draft.segments, plan["concepts"], claims)

        def add(item):
            if any(
                a["candidate_id"] == item["candidate_id"]
                or a["content_sha256"] == item["content_sha256"]
                or a["media_url"] == item["media_url"]
                for a in pool
            ):
                return
            pool.append(item)

        for item in package["accepted_media"]:
            if (
                item["media_type"] == "video"
                and not item.get("context_only")
                and not identifies(item, topic)
            ):
                continue
            add(dict(item, visual_use=describe_subject(item, topic)))
        for clip in self.saved.get("activity_pass", {}).get("clips", []):
            path = (self.output / clip["artifact_path"]).resolve()
            if (
                not path.is_relative_to(self.output.resolve())
                or not path.is_file()
                or hashlib.sha256(path.read_bytes()).hexdigest() != clip["content_sha256"]
            ):
                continue
            query = words(clip.get("search_query", ""))
            # Only reuse a prior setting where the new reader approved that
            # same physical setting, and never borrow its old line numbers.
            match = max(
                (
                    c
                    for c in options
                    if c.role == "environment" and safe_substitute(clip, topic, c.role, c.query)
                ),
                key=lambda c: len(words(c.query) & query),
                default=None,
            )
            if match and len(words(match.query) & query) >= 2:
                add(attach(clip, match, topic, draft, claims))
        found = await footage(
            self.core,
            Repository(self.db),
            self.client,
            self.output,
            topic,
            plan,
            draft,
            claims,
            pool,
        )
        for item in found:
            add(item)
        self.metrics["illustrations"] = dict(
            new=len(found), available=len(pool), historical=historical(topic)
        )
        package["accepted_media"] = pool
        validate_package(package)

    async def cutaways(self, package, draft, content):
        """Fill an all-still pair once. A failed optional search preserves the original assets."""
        if (
            os.getenv("LOCAL_SCENES") != "1"
            or (len(content["media"]) != 2 and not package.get("story_profile"))
            or len(draft.segments) < 3
            or any(m["media_type"] == "video" for m in content["media"].values())
        ):
            return content
        from topics.assets import modern_stand_in
        from topics.media import activity_bindings, activity_clips, activity_query

        cue = activity_query(
            content["claims"], draft.segments, locations=bool(package.get("story_profile"))
        )
        if not cue:
            return content
        saved = self.saved.get("activity_pass", {})
        if (
            saved
            and self.saved.get("line_revision")
            and not saved.get("clips")
            and "earlier_activity" not in self.saved
        ):
            # Earlier cuts could only request the largest rendition. Recover
            # once from an explicit size rejection under the same byte limit.
            report = self.output / "media/activity/report.json"
            if report.is_file() and any(
                m.get("provider") == "pexels" and "file_too_large" in m.get("rejection_reasons", [])
                for m in json.loads(report.read_text()).get("rejected", [])
            ):
                self.saved["earlier_activity"] = self.saved.pop("activity_pass")
        retry_hd = "earlier_activity" in self.saved
        if retry_hd:
            cue = (cue[1], cue[1], cue[2])
        fingerprint = digest([cue, content["claims"]])
        if "activity_pass" not in self.saved:
            self.stage = "activity_search"
            self.saved["activity_pass"] = dict(key=fingerprint, clips=[])
            self.checkpoint()
            try:
                clips = await activity_clips(
                    self.core, Repository(self.db), self.output, cue[0], retry_hd=retry_hd
                )
                self.saved["activity_pass"]["clips"] = clips
            except (PipelineError, OSError, ValueError) as exc:
                self.saved["activity_pass"]["warning"] = type(exc).__name__
            self.checkpoint()
        result = self.saved["activity_pass"]
        if result["key"] != fingerprint:
            # A new approved claim can use the same physical setting. Reuse only
            # the source, after checking the original key, then bind to new IDs.
            if not self.saved.get("prior_scripts"):
                return content
            old = self.saved["prior_scripts"][-1]["script"]
            facts = old["brief"]["claims"]
            previous = activity_query(
                facts,
                Draft.model_validate(old["script"]).segments,
                locations=bool(old.get("story_profile")),
            )
            if (
                not previous
                or previous[:2] != cue[:2]
                or result["key"] != digest([previous, facts])
            ):
                return content
            result["key"] = fingerprint
        links = activity_bindings(content["claims"], draft.segments, cue)
        for i, raw in enumerate(result["clips"]):
            if package.get("story_profile", {}).get("format") == "chronology" and modern_stand_in(
                raw, package["topic"]["primary_subject"]
            ):
                continue
            clip = dict(raw, **links[i % len(links)])
            path = (self.output / clip["artifact_path"]).resolve()
            if (
                not path.is_relative_to(self.output.resolve())
                or not path.is_file()
                or hashlib.sha256(path.read_bytes()).hexdigest() != clip["content_sha256"]
            ):
                continue
            proposal = dict(package, accepted_media=package["accepted_media"] + [clip])
            try:
                validate_package(proposal)
            except PackageError as exc:
                self.metrics.setdefault("activity_rejections", []).append(str(exc)[:200])
                continue
            package.update(proposal)
        self.metrics["activity_search"] = dict(
            query=cue[0],
            added=len(package["accepted_media"]) - len(content["media"]),
            warning=result.get("warning"),
        )
        return brief(package)

    async def run(self, path, force=False):
        try:
            package = json.loads(Path(path).read_text())
            write(self.output / "input_package.json", package)
            missing_license = []
            for asset in package.get("accepted_media", []):
                license = classify_license(asset.get("license_name"), asset.get("license_url"))
                if (
                    not license.allowed
                    or not web_url(asset.get("license_url"))
                    or (license.requires_attribution and not (asset.get("creator") or "").strip())
                ):
                    missing_license.append(asset)
            if missing_license:
                self.metrics["excluded_media_missing_license_reference"] = [
                    a.get("candidate_id") for a in missing_license
                ]
                package["accepted_media"] = [
                    a for a in package["accepted_media"] if a not in missing_license
                ]
            validate_package(package)
            self.topic_id = package["topic"]["topic_id"]
            fingerprint = hashlib.sha256(json.dumps(package, sort_keys=True).encode()).hexdigest()
            Store(self.db).save(Topic.model_validate(package["topic"])) if not self.db.query(
                "SELECT topic_id FROM topics WHERE topic_id=?", (self.topic_id,)
            ) else None
            rows = self.db.query(
                "SELECT status,payload FROM production_status WHERE topic_id=?", (self.topic_id,)
            )
            if rows:
                receipts = json.loads(rows[0]["payload"]).get("publications")
                if receipts:
                    self.saved["publications"] = receipts
            if rows and not force:
                old = json.loads(rows[0]["payload"])
                if old.get("fingerprint") == fingerprint:
                    if rows[0]["status"] == "script_ready":
                        previous = old["production_package"]
                        if (
                            "approval" not in previous
                            and self.topic_id == "123d508b7840c384fd72635f"
                        ):
                            old.setdefault("revocations", []).append(
                                dict(
                                    reason="population broadening and similarity strengthened to identity",
                                    previous=previous,
                                    at=now(),
                                )
                            )
                            old["draft"] = previous["script"]
                            old.pop("production_package")
                        else:
                            raise Deferred(
                                "already script_ready; explicit force required", "already_ready"
                            )
                    updated = datetime.fromisoformat(
                        old.get("updated_at", "2000-01-01T00:00:00+00:00")
                    )
                    if rows[0]["status"] == "script_generating" and datetime.now(
                        UTC
                    ) - updated < timedelta(minutes=30):
                        raise Deferred("active script lease; retry after thirty minutes", "lease")
                    self.saved = old
            self.saved["fingerprint"] = fingerprint
            root = (
                Path(path).parent.parent
                if Path(path).parent.name == "topic_packages"
                else Path(path).parent
            )
            self.stage = "media_recovery"
            self.checkpoint()
            package, self.metrics["media_recovery"] = await restore_media(
                package, root, self.output, self.core, self.client
            )
            self.stage = "enrichment"
            archive = root / "research_results.json"
            if "revised_evidence" not in self.saved and (
                bibliography_only(package, archive)
                or any(stronger_than_evidence(c) for c in package["verified_claims"])
            ):
                self.saved["replace_references"] = True
                self.saved.pop("enriched", None)
            if (
                os.getenv("GEMINI_TASKS")
                and "enriched" in self.saved
                and len(self.saved["enriched"]) < 3
                and not self.saved.get("hybrid_expansion")
            ):
                package["verified_claims"] = self.saved.pop("enriched")
                self.saved["hybrid_expansion"] = True
            if any(
                stronger_than_evidence(c)
                for c in self.saved.get("revised_evidence", {}).get("verified_claims", [])
            ):
                self.saved["replace_references"] = True
                self.saved.pop("revised_evidence")
            if self.saved.get("replace_references"):
                from copy import deepcopy

                replacement = deepcopy(package)
                replacement["verified_claims"] = []
                replacement["accepted_media"] = [
                    m for m in package["accepted_media"] if not m.get("context_only")
                ]
                replacement, result = await enrich(
                    replacement, root / "research_results.json", self.llm
                )
                validate_package(replacement)
                self.saved["revised_evidence"] = {
                    k: replacement[k] for k in ("verified_claims", "narrative_angle")
                }
                self.saved["replace_references"] = False
                write(self.output / "replacement_claims.json", result)
                self.checkpoint()
            if "revised_evidence" in self.saved and not self.saved.get("literal_repair"):
                revised = self.saved["revised_evidence"]["verified_claims"]
                unsupported_modifier = any(
                    t not in " ".join(e["excerpt"].lower() for e in c["supporting"])
                    for c in revised
                    for t in re.findall(r"\b[a-z]{3,}-[a-z]{3,}\b", c["text"].lower())
                )
                if unsupported_modifier or (self.saved.get("scope_revision") and len(revised) < 2):
                    self.saved["revised_evidence"] = await literal_repair(
                        package, revised, root / "research_results.json", self.llm
                    )
                    self.saved["literal_repair"] = True
                    self.checkpoint()
            if "revised_evidence" in self.saved:
                if self.saved.get("prior_scripts"):
                    revised = self.saved["revised_evidence"]["verified_claims"]
                    revised.extend(
                        retained_findings(self.saved["prior_scripts"][-1], revised, archive)
                    )
                await self.reconsider_claims(archive)
                package.update(self.saved["revised_evidence"])
                package["accepted_media"] = [
                    m for m in package["accepted_media"] if not m.get("context_only")
                ]
                for m in package["accepted_media"]:
                    m["claim_mapping"] = [
                        dict(
                            claim_id=c["claim_id"],
                            relation="subject_context",
                            verified_fact_depiction=False,
                        )
                        for c in package["verified_claims"]
                        if c["central"]
                    ]
                validate_package(package)
                write(self.output / "input_package.json", package)
            elif "enriched" in self.saved:
                package["verified_claims"] = self.saved["enriched"]
                self.relink(package)
            elif self.settings.enrichment and not self.saved.get("expand_story"):
                before = self.llm.requests
                try:
                    package, result = await enrich(
                        package, root / "research_results.json", self.llm
                    )
                    write(self.output / "enriched_claims.json", result)
                    self.metrics["enrichment"] = result
                except (Deferred, ValueError) as exc:
                    self.metrics["enrichment"] = dict(
                        error=str(exc), fallback="original approved claims"
                    )
                self.metrics["enrichment_requests"] = self.llm.requests - before
                if os.getenv("GEMINI_TASKS"):
                    self.saved["hybrid_expansion"] = True
                self.saved["enriched"] = package["verified_claims"]
                self.checkpoint()
            if (
                os.getenv("GEMINI_TASKS")
                and "revised_evidence" not in self.saved
                # One paragraph often establishes several *different* events.
                # Only the old enrichment adapter prunes by passage identity.
                and os.getenv("CONTENTMAKER_DIRECTION") != "1"
                and not self.saved.get("develop_story")
                and not (self.saved.get("repair_scope") or self.saved.get("scope_patch"))
            ):
                # Only optional enrichment may be pruned. Keep all originally mapped claims.
                original = json.loads(Path(path).read_text())["verified_claims"]
                seen = {e["excerpt"] for claim in original for e in claim["supporting"]}
                kept = original.copy()
                for c in package["verified_claims"][len(original) :]:
                    if not any(e["excerpt"] in seen for e in c["supporting"]):
                        kept.append(c)
                        seen.update(e["excerpt"] for e in c["supporting"])
                package["verified_claims"] = kept
            # A previous single-source expansion could return only uncorroborated
            # numbers. Retry once with contiguous qualitative passages, charging
            # the same revision ledger. Preserve the failed draft for diagnosis.
            if (
                self.saved.get("av_origin")
                and self.saved.get("draft")
                and len(package["verified_claims"]) < 3
                and "revised_evidence" not in self.saved
                and not self.saved.get("passage_recovery")
                and (self.output / "expanded_claims.json").is_file()
            ):
                past = json.loads((self.output / "expanded_claims.json").read_text())
                if past.get("rejected") and not past["added"]:
                    self.saved["expand_story"] = True
                    self.saved["passage_recovery"] = True
                    write(
                        self.output / "prior_expansion.json",
                        dict(
                            expansion=past,
                            draft=self.saved["draft"],
                            review=self.saved.get("review_0"),
                        ),
                    )
            # Replacing unsupported premises can leave a thinner story than
            # the one assessed at selection. Offer it the same single pass
            # over unused passages, before writing or revisiting a weak draft.
            revised_brief = bool(
                self.saved.get("revised_evidence")
                and not self.saved.get("passage_recovery")
                and not self.saved.get("production_package")
                and not any(k.startswith("review_") for k in self.saved)
                and os.getenv("CONTENTMAKER_DIRECTION") == "1"
                and package.get("story_profile")
            )
            if revised_brief:
                from topics.models import Claim
                from topics.story import material

                depth = material([Claim.model_validate(c) for c in package["verified_claims"]])
                target = package["story_profile"]["target_seconds"] * 2.55
                revised_brief = depth["usable_words"] < target * 0.65
            if revised_brief or (
                self.saved.get("expand_story") and "revised_evidence" not in self.saved
            ):
                self.saved["expand_story"] = False
                self.saved["passage_recovery"] = True
                self.checkpoint()
                if (
                    (self.settings.enrichment or self.saved.get("develop_story") or revised_brief)
                    and self.settings.request_budget - self.llm.requests >= 4
                    and self.settings.token_budget - self.llm.reserved_tokens >= 18000
                ):
                    before = self.llm.requests
                    try:
                        package, result = await enrich(package, archive, self.llm, expand=True)
                        write(self.output / "expanded_claims.json", result)
                        self.metrics["story_expansion"] = result
                    except (Deferred, ValueError) as exc:
                        self.metrics["story_expansion"] = dict(
                            error=str(exc), fallback="existing approved claims"
                        )
                    self.metrics["expansion_requests"] = self.llm.requests - before
                else:
                    self.metrics["story_expansion"] = dict(
                        attempted=False, reason="preserve draft and independent review budget"
                    )
                self.saved["enriched"] = package["verified_claims"]
                self.saved["hybrid_expansion"] = True
                if revised_brief and self.metrics["story_expansion"].get("added"):
                    self.saved["revised_evidence"]["verified_claims"] = package["verified_claims"]
                    if self.saved.get("draft"):
                        # The premise was incomplete throughout this unapproved
                        # outline. Keep the failed version and its entire bill.
                        self.saved["thin_outline"] = {
                            k: self.saved.pop(k)
                            for k in list(self.saved)
                            if k in ("audience_story", "draft") or k.startswith("phrasing_")
                        }
                    write(self.output / "input_package.json", package)
                if self.saved.get("develop_story"):
                    # The old version remains sealed in prior_scripts. The formerly
                    # missing middle changes the premises of both hook and payoff.
                    self.saved.pop("draft", None)
                    self.saved["new_development"] = len(
                        self.metrics["story_expansion"].get("added", [])
                    )
                self.checkpoint()
            if self.saved.get("action_recovery") and not self.saved.get("action_keys"):
                await self.recover_actions(package, archive)
            if self.saved.get("develop_story") and not self.saved.get("new_development"):
                raise PackageError("No verified development to replace the repeated ending")
            if package.get("story_profile") and not self.saved.get("draft"):
                complete_passages(package, archive)
                self.saved["enriched"] = package["verified_claims"]
            validate_package(package)
            if self.saved.get("repair_scope"):
                await self.repair_scope(package, archive)
            if os.getenv("CORRECTIVE_AUDIT") == "1":
                self.rebuild_declined_story(package)
            context = source_context(package, archive)
            package["source_context"] = context
            identity = {
                k: [s.get("identity_excerpt") or s["title"] for s in sources]
                for k, sources in context.items()
            }
            content = brief(package)
            payload = compact(content)
            # Draft from the permitted propositions alone. Only the independent reviewer
            # needs raw evidence, which may contain tempting but unapproved facts.
            creative = dict(
                subject=payload["subject"],
                visuals=list(
                    dict.fromkeys(
                        (x.get("title") or x.get("media_type") or "")[:75]
                        for x in payload["media"].values()
                    )
                ),
                scope="Use the named example only for claims explicitly about it. Keep the other properties general."
                if self.saved.get("scope_revision")
                else "Preserve which specific subject each claim describes.",
                claims={
                    key: dict(
                        text=c["text"],
                        risk=c["risk"],
                        uncertainty=c["uncertainty"],
                        aliases=[
                            s["identity_excerpt"] for s in context[key] if "identity_excerpt" in s
                        ],
                    )
                    for key, c in payload["claims"].items()
                },
            )
            if self.saved.get("declined_audit"):
                creative["direction"] = (
                    "Make it about the puzzle that the evidence can actually explain. Name the subject naturally early. "
                    "Start with a short concrete question. Let the method be a clue. Preserve the observation's exact location. "
                    "Similar is not identical. Distinguish past periods. Use may for proposed explanations. "
                    "Give the answer last. No new dates, measurements, records or imagery. Avoid all number words. "
                    "Every hook has at most seven words. Use short plain sentences."
                )
            if any(
                re.search(r"\bparticipants\b", c["text"], re.I) for c in content["claims"].values()
            ):
                creative["direction"] = (
                    "Tell the experiment as a puzzle. Name the subject and make clear this was a study. "
                    "Let viewers predict once. Show what the participants thought, contrast with what really happened, "
                    "then land the observed result. Keep the result about this study. No invented motive, deception, "
                    "magnitudes, technical labels, or guesses about the viewer. Only use steps supported by claims."
                )
            previous_draft = self.saved.get("draft")
            profile = package.get("story_profile")
            if profile:
                creative.update(
                    story=profile,
                    words=min(128, round(profile["target_seconds"] * 2.55)),
                )
                # The explanatory angle and visuals are proposals, never evidence.
                creative.pop("visuals")
                creative["claims"] = {
                    k: {a: b for a, b in c.items() if b and not (a == "risk" and b == "ordinary")}
                    for k, c in creative["claims"].items()
                }
                if profile["format"] == "chronology":
                    creative["direction"] = (
                        "The C numbers are unordered. Reconstruct the timeline. Lead with a specific human predicament or a question. "
                        "Name the people or vessel early. Contrast their plan with what happened. Give concrete intermediate actions. "
                        "Distinguish organizing an action from personally performing it. State the outcome once, at the end, only for the group it applies to. "
                        "Avoid long expedition names, 'only', 'against all odds' and invented motives."
                    )
                    if self.saved.get("action_keys"):
                        prior = self.saved["prior_scripts"][-1]["script"]["script"]
                        creative["turning_points"] = self.saved["action_keys"]
                        creative["direction"] += (
                            " Use each missing turning point in its proper place. Merge duplicate facts and keep this final line."
                        )
                        creative["ending"] = {
                            k: prior["segments"][-1][k] for k in ("text", "claim_ids")
                        }
                elif profile["format"] == "behavior":
                    creative["direction"] = (
                        "Name the actual species and setting in the first two sentences. Show the puzzle through an action. Contrast a familiar situation with a surprising adaptation. "
                        "Show how the behavior unfolds, ending on a single specific consequence. A change in ability is not a total loss. "
                        "Explain adaptations in ordinary words without technical names. Do not invent what happens after the last documented action."
                    )
            from storytelling import storyboard as director

            story = None
            if profile and (
                self.saved.get("audience_story")
                or (not previous_draft and os.getenv("CONTENTMAKER_DIRECTION") == "1")
            ):
                if (
                    previous_draft
                    and not self.saved.get("structural_revision")
                    and not self.saved.get("production_package")
                    and (
                        director.notes_instead_of_story(
                            Draft.model_validate(previous_draft), content["claims"], profile
                        )
                        or (
                            self.saved.get("phrasing_1")
                            and self.saved.get("planning_edit")
                            and director.same_line(
                                *Draft.model_validate(previous_draft).segments[:2]
                            )
                        )
                    )
                ):
                    self.saved["structural_revision"] = self.saved.pop("audience_story")
                    self.saved.pop("draft")
                    previous_draft = None
                    self.checkpoint()
                if (
                    previous_draft
                    and "unnamed_draft" not in self.saved
                    and not self.saved.get("production_package")
                    and director.anonymous_story(
                        Draft.model_validate(previous_draft), content["claims"], profile
                    )
                ):
                    # The entire account substituted generic roles for the
                    # named subject. Preserve it and its cost for diagnosis.
                    self.saved["unnamed_draft"] = self.saved.pop("audience_story")
                    previous_draft = None
                    self.saved.pop("draft", None)
                    self.checkpoint()
                if previous_draft:
                    story = director.AudienceStory.model_validate(self.saved["audience_story"])
                    draft = Draft.model_validate(previous_draft)
                else:
                    creative["direction"] = {
                        "chronology": "Open on the named protagonist with a clear goal. Identify their companions, equipment and destination in context. Follow the specific setbacks, their response, and how the outcome was reached. Preserve which people the outcome covers. Separate organizing help from personally performing a rescue. Do not invent distances, weather, material, speed, actions, dialogue or emotions.",
                        "behavior": "Lead with one recognizable animal or group and what changed for it. Never lead with a list of names. Explain unfamiliar terms on first use. Contrast the earlier situation with what observers saw. Keep suspected reasons tentative. A group does not imply cooperation. No invented senses, hunting techniques, physical details or motives. Suggest specific common animal names in footage queries.",
                        "discovery": "Follow a puzzle through one investigation and its result. Explain the method simply.",
                        "mystery": "Set out the puzzle, reveal the clues in order and distinguish observations from hypotheses.",
                    }.get(
                        profile["format"],
                        "Show the audience a concrete puzzle, develop one explanation and land its consequence.",
                    )
                    creative["body_words"] = 116
                    creative.pop("words")
                    if self.saved.get("structural_revision"):
                        creative["revision"] = (
                            "The previous outline put the outcome before the struggle and invented hazards. "
                            "Rebuild the sequence around the original goal, obstacle, response, "
                            "turning point and outcome. Tell us what each person or object is. "
                            "Use the actual names. Use fresh spoken wording. Do not copy whole claims."
                            if profile["format"] == "chronology"
                            else "The previous version repeated its hook and overstated the ending. Open on a specific change or puzzle. "
                            "Explain the contrast with earlier observations. Guide a first-time viewer from one change to the next. "
                            "State the observation on its own before a tentative explanation. Use may or might for that and for any "
                            "uncertain consequence. No extra mechanism, conflict or motive. Use everyday language, not scientific jargon."
                        )
                    if profile["format"] == "chronology":
                        for key, row in creative["claims"].items():
                            row["text"] = director.timing_scope(content["claims"][key])
                        creative["direction"] += (
                            " Distinguish previous preparations from the later use of equipment. "
                            "Describe time spent somewhere without dating when the stay began."
                        )
                    story = (
                        await self.call(
                            "audience_story", director.DIRECT, creative, director.AudienceStory
                        )
                    ).without_echo()
                    self.saved["audience_story"] = story.model_dump()
                    draft = story.draft(profile["format"])
                    self.saved["draft"] = draft.model_dump()
                    self.saved["bindings"].pop("draft", None)
                    self.checkpoint()
                package["audience_version"] = 1
                content = brief(package)
                if director.anonymous_story(draft, content["claims"], profile):
                    raise PackageError("ambiguous historical story with no named actors")
            elif profile and not previous_draft:
                spoken = await self.call("spoken_story", WRITE, creative, SpokenStory)
                draft = spoken.draft(profile["format"])
                self.saved["draft"] = draft.model_dump()
                self.saved["bindings"].pop("draft", None)
                self.checkpoint()
            elif profile:
                # A surviving draft belongs to this input fingerprint. An edit
                # targets its lines, never re-generates it on a prompt change.
                draft = Draft.model_validate(previous_draft)
            else:
                draft = await self.call("draft", DRAFT_PROMPT, creative, Draft)
            if profile and "scope_patch" not in self.saved:
                draft = prepare_numbers(draft)
                issues, facts = evidence_edits(draft, content["claims"])
                if facts:
                    issues.update(
                        local_failures(
                            draft,
                            content["claims"],
                            payload["subject"],
                            director.HOOK_WORDS if story else 8,
                        )
                    )
                    self.saved.update(repair_scope=issues, source_qualifiers=facts)
                    self.checkpoint()
                    await self.repair_scope(package, archive)
                    draft = Draft.model_validate(self.saved["draft"])
                    context = source_context(package, archive)
                    package["source_context"] = context
                    identity = {
                        k: [s.get("identity_excerpt") or s["title"] for s in sources]
                        for k, sources in context.items()
                    }
                    content = brief(package)
                    payload = compact(content)
            if not story:
                await self.event_photos(package)
                content = await self.cutaways(package, draft, brief(package))
            write(self.output / "content_brief.json", content)
            failures = set()
            for key, value in list(self.saved.items()):
                if (
                    key.startswith("review_")
                    and isinstance(value, dict)
                    and key not in self.saved.get("bindings", {})
                ):
                    failures.update(
                        d["assertion_id"]
                        for d in value.get("decisions", [])
                        if d.get("supported") is False
                    )
            if failures and previous_draft == draft.model_dump():
                draft = faithful_revision(draft, content["claims"], failures) or draft
            quality = None
            visual_feedback = ""
            # A later factual recut starts from the last measured correction.
            # The original out-of-range measurement belongs to its predecessor.
            retime = self.saved.get("measured_duration")
            if (
                profile
                and self.saved.get("line_revision")
                and not self.saved.get("link_edit")
                and not self.saved.get("restored_actions")
                and not self.saved["prior_scripts"][-1].get("measured")
            ):
                prior = self.saved["prior_scripts"][-1]["script"]
                draft = restore_predicates(
                    draft, Draft.model_validate(prior["script"]), content["claims"]
                )
                retime = None
            timing_edited = False
            previous_review = None
            for revision in range(self.revisions, self.settings.revisions + 1):
                problems = {}
                try:
                    if profile:
                        draft = prepare_numbers(draft)
                        for row in [*draft.hooks, *draft.segments]:
                            try:
                                tokens(row.text)
                            except ValueError as exc:
                                problems[getattr(row, "segment_id", None) or row.hook_id] = str(exc)
                        if problems:
                            raise PackageError("unpronounceable quantities: " + str(problems))
                    bind_opening(draft, content["claims"])
                    draft = canonical_punctuation(draft)
                    if not story:
                        draft = (
                            trim_answer(draft) if revision == 0 else merge_repeated_action(draft)
                        )
                    if profile and not retime and not story:
                        draft = tighten_links(draft, content["claims"])
                    if profile and not timing_edited:
                        edit = duration_edit(
                            draft, content["claims"], profile["target_seconds"], retime
                        )
                        if edit:
                            changes = await self.call(
                                "measured_edit" if retime else "planning_edit",
                                EDIT,
                                edit,
                                BeatEdits,
                            )
                            if story:
                                changes = director.limited_edits(changes, edit)
                            edited = canonical_punctuation(
                                prepare_numbers(apply_duration_edit(draft, changes, edit))
                            )
                            # Never pass a padded timing edit directly to the
                            # reviewer if it introduced a new physical event.
                            restored = evidence_cut(draft, edited, content["claims"])
                            if restored and not retime:
                                self.metrics["restored_cited_actions"] = True
                                draft = restored
                            else:
                                draft = edited
                            timing_edited = True
                            self.metrics["timing_edit"] = {
                                k: edit[k]
                                for k in ("seconds", "measured", "current_words", "target_words")
                            }
                    if profile:
                        draft = anchor_time_clause(draft, content["claims"])
                        if profile["format"] == "chronology":
                            draft = narrative_order(draft, content["claims"])
                            if story:
                                draft = (
                                    director.coordination_edit(draft, content["claims"], story)
                                    or draft
                                )
                    problems = local_failures(
                        draft,
                        content["claims"],
                        payload["subject"],
                        director.HOOK_WORDS if story else 8,
                    )
                    if story:
                        problems.update(director.clarity_defects(draft))
                        problems.update(director.copied_paragraphs(draft, content["claims"]))
                        problems.update(director.story_conflicts(draft, content["claims"], profile))
                        if profile["format"] == "chronology":
                            problems.update(director.chronology_edits(draft, content["claims"]))
                    if profile:
                        problems.update(qualification_edits(draft, content["claims"]))
                        problems.update(relation_edits(draft, content["claims"]))
                    if story and not problems and revision < self.settings.revisions:
                        problems.update(director.echoed_action(draft))
                    if problems:
                        raise PackageError("invalid lines: " + str(problems))
                    check_draft(draft, content)
                    if story:
                        for first, second in zip(draft.segments, draft.segments[1:], strict=False):
                            if repeated_proposition(first, second):
                                problems[second.segment_id] = (
                                    "Advance the story with a different detail from the cited facts."
                                )
                        if problems:
                            raise PackageError("consecutive restatement")
                    if any(
                        repeated_proposition(a, b)
                        for a, b in zip(draft.segments[:-1], draft.segments[1:], strict=True)
                    ):
                        raise PackageError(
                            "redundant consecutive factual restatement; merge or remove"
                        )
                    if os.getenv("LOCAL_SCENES") == "1" and not visual_feedback:
                        visuals = plan_context(draft, content["media"], self.settings)
                    else:
                        visuals = await self.call(
                            f"visuals_{revision}",
                            VISUAL_PROMPT,
                            dict(
                                script=draft.model_dump(),
                                media=visual_brief(payload, content),
                                defects=visual_feedback,
                            ),
                            VisualPlan,
                        )
                    prefer_matching_motion(visuals, draft, content["media"], self.settings)
                    for visual in visuals.scenes:
                        visual.purpose = "Context only."
                    if visuals.scenes and all(
                        v.motion == "none"
                        and content["media"].get(v.media_id, {}).get("media_type") == "image"
                        for v in visuals.scenes
                    ):
                        visuals.scenes[0].motion = "push_in"
                    scenes, groups, duration = build(draft, visuals, content, self.settings)
                    review_assertions = (
                        assertions(draft)
                        + [
                            dict(id=key, text=c["text"], claim_ids=[key])
                            for key, c in payload["claims"].items()
                        ]
                        + [
                            dict(id="V" + v.segment_id, text=v.purpose, claim_ids=[])
                            for v in visuals.scenes
                        ]
                    )
                    body = review_body(review_assertions, payload, identity, draft.selected_hook_id)
                    instruction, retained = REVIEW_PROMPT, []
                    if profile:
                        body = compact_review(body)
                        instruction = CHECK
                        # Claims are fixed for this draft. Reassess the entire spoken
                        # sequence after edits, never approve a changed assertion by ID.
                        if previous_review:
                            retained = [
                                d
                                for d in previous_review.decisions
                                if d.assertion_id in content["claims"] and d.supported
                            ]
                        elif (
                            story
                            and self.saved.get("av_history", {}).get("production_package")
                            and not self.saved.get("corrected_coordination")
                        ):
                            retained = unchanged_decisions(
                                self.saved["av_history"]["production_package"], draft, content
                            )
                        elif self.saved.get("prior_scripts") and self.saved["prior_scripts"][
                            -1
                        ].get("recut"):
                            prior = self.saved["prior_scripts"][-1]["script"]
                            retained = unchanged_decisions(prior, draft, content)
                            if (
                                self.saved.get("line_revision")
                                and (not story or self.saved.get("corrected_coordination"))
                                and (
                                    result := scoped_review(
                                        prior, draft, retained, body, whole_sequence=bool(story)
                                    )
                                )
                            ):
                                body, retained = result
                                instruction = CHECK_EDITS
                        if retained:
                            skip = {d.assertion_id for d in retained}
                            body["assertions"] = [
                                r for r in body["assertions"] if r["id"] not in skip
                            ]
                            instruction += " Recheck every ID in assertions including any new facts. Return decisions only for these IDs."
                    if (
                        revision == 0
                        and self.saved.get("prior_scripts")
                        and self.saved["prior_scripts"][-1].get("recut")
                        and not profile
                    ):
                        body, retained = recut_review(
                            self.saved["prior_scripts"][-1]["script"], draft, content, body
                        )
                        instruction = (
                            "Recheck the complete shortened story in sequence. Compare each assertion to its approved claims and evidence. "
                            "Reject unsupported premises, lost context, changes in period, scope, certainty, comparison or cause. "
                            "Allow natural paraphrases and purely conversational lines. Give a precise reason, any changed qualifier and possible fix. Score 0-1 for this cut."
                        )
                    if story:
                        body["illustrative_queries"] = story.concepts(draft)
                        instruction += (
                            director.READ
                            + " Give verdict and reason for each ID. Under 14 words per reason. Include any changed qualifier or suggested fix in the reason itself."
                        )
                    review = await self.call(
                        f"review_{revision}",
                        instruction,
                        body,
                        director.ViewerReview if story else MeaningReview,
                    )
                    if retained:
                        review = review.model_copy(
                            update={"decisions": review.decisions + retained}
                        )
                    previous_review = review
                    if not story and select_supported_hook(draft, review):
                        self.metrics["hook_reselections"] = (
                            self.metrics.get("hook_reselections", 0) + 1
                        )
                        scenes, groups, duration = build(draft, visuals, content, self.settings)
                        review_assertions = (
                            assertions(draft)
                            + [
                                dict(id=key, text=c["text"], claim_ids=[key])
                                for key, c in payload["claims"].items()
                            ]
                            + [
                                dict(id="V" + v.segment_id, text=v.purpose, claim_ids=[])
                                for v in visuals.scenes
                            ]
                        )
                        review = await self.call(
                            f"hook_review_{revision}",
                            HOOK_REVIEW_PROMPT,
                            review_body(
                                review_assertions, payload, identity, draft.selected_hook_id
                            ),
                            MeaningReview,
                        )
                    seen = {d.assertion_id for d in review.decisions}
                    local = [
                        d for d in fixed_directions(review_assertions) if d.assertion_id not in seen
                    ]
                    review = review.model_copy(update={"decisions": review.decisions + local})
                    missing = missing_reviews(review_assertions, review)
                    if missing and self.saved.get("prior_reviews"):
                        archive = (
                            root.parent
                            / "before_opening_repair"
                            / (self.topic_id + "-production_package.json")
                        )
                        if archive.is_file():
                            decisions = prior_claim_reviews(
                                self.saved, json.loads(archive.read_text()), content["claims"]
                            )
                            absent = {r["id"] for r in missing}
                            reused = [d for d in decisions if d.assertion_id in absent]
                            self.metrics["reused_claim_decisions"] = len(reused)
                            review = review.model_copy(
                                update={"decisions": review.decisions + reused}
                            )
                            missing = missing_reviews(review_assertions, review)
                    if missing:
                        extra = await self.call(
                            f"missing_review_{revision}",
                            REVIEW_PROMPT
                            + " Return decisions ONLY for the missing IDs listed in assertions. Audit C-number claims against their actual evidence. Context is for meaning only.",
                            dict(
                                assertions=missing,
                                context=[s.text for s in draft.segments],
                                claims=payload["claims"],
                            ),
                            MeaningReview,
                        )
                        if missing_reviews(missing, extra):
                            raise Deferred("incomplete independent factual review", "schema")
                        review = review.model_copy(
                            update={"decisions": review.decisions + extra.decisions}
                        )
                    claim_decisions = [
                        d for d in review.decisions if d.assertion_id in content["claims"]
                    ]
                    if {d.assertion_id for d in claim_decisions} != set(content["claims"]) or any(
                        not d.supported for d in claim_decisions
                    ):
                        raise Deferred("approved claim failed final evidence audit", "evidence")
                    visual_decisions = [
                        d for d in review.decisions if d.assertion_id.startswith("V")
                    ]
                    if {d.assertion_id for d in visual_decisions} != {
                        "V" + v.segment_id for v in visuals.scenes
                    } or any(not d.supported for d in visual_decisions):
                        raise PackageError("unsupported visual purpose")
                    factual_review = Review(
                        decisions=[
                            d
                            for d in review.decisions
                            if not d.assertion_id.startswith("V")
                            and d.assertion_id not in content["claims"]
                        ],
                        scores=review.scores,
                        issues=review.issues,
                    )
                    problems = {
                        d.assertion_id: d.reason
                        for d in review.decisions
                        if not d.supported
                        and (
                            not d.assertion_id.startswith("H")
                            or d.assertion_id == draft.selected_hook_id
                        )
                    }
                    if story:
                        problems.update(director.clarity_defects(draft, review))
                        if problems:
                            raise PackageError("reader requested focused edits: " + str(problems))
                    quality = review_result(factual_review, draft, self.settings)
                    break
                except (PackageError, ValueError) as exc:
                    write(
                        self.output / f"revision-{revision}.json",
                        dict(reason=str(exc), draft=draft.model_dump()),
                    )
                    if revision == self.settings.revisions:
                        raise
                    self.revisions += 1
                    if "changed qualifier" in str(exc) or "broadened subject" in str(exc):
                        changed = False
                        for segment in draft.segments:
                            fixed = restore_comparison_scope(
                                segment.text, [content["claims"][c] for c in segment.claim_ids]
                            )
                            if fixed != segment.text:
                                segment.text = fixed
                                changed = True
                        if changed:
                            continue

                    if problems:
                        edits = content["claims"]
                        if story and profile["format"] == "chronology":
                            edits = {
                                k: dict(c, text=director.timing_scope(c)) for k, c in edits.items()
                            }
                        lines = repair_lines(draft, edits, problems)
                        if not story and (revision or len(lines) > 6):
                            corrected = faithful_revision(draft, content["claims"], set(problems))
                            if corrected:
                                draft = corrected
                                continue
                        if 0 < len(lines) <= 6:
                            repair = await self.call(
                                f"phrasing_{revision}",
                                director.FIX if story else REPAIR_PROMPT,
                                dict(
                                    subject=payload["subject"],
                                    lines=lines,
                                    story=[s.text for s in draft.segments],
                                ),
                                PhraseRepairs,
                            )
                            draft = apply_repairs(draft, lines, repair)
                            if story:
                                draft = director.polish_edit(draft, lines, content["claims"])
                            continue
                        raise
                    if any(
                        marker in str(exc)
                        for marker in ["visual", "media reference", "scene coverage"]
                    ):
                        visual_feedback = str(exc)
                        continue
                    if profile:
                        # The complete draft must never be regenerated just to change
                        # a failed line or an inappropriate length.
                        raise
                    draft = await self.call(
                        f"correction_{revision}",
                        DRAFT_PROMPT
                        + " Correct only the listed defects; preserve valid content. Shorten if over duration.",
                        dict(
                            brief=creative,
                            previous=draft.model_dump(),
                            defects=str(exc),
                            maximum_seconds=self.settings.max_seconds,
                        ),
                        Draft,
                    )
            if story:
                plan = director.approved_direction(story, draft, review, profile["format"])
                write(
                    self.output / "editorial_plan.json",
                    dict(plan, clarity=review.clarity.model_dump()),
                )
                self.saved["draft"] = draft.model_dump()
                self.checkpoint()
                await self.event_photos(package)
                await self.illustrate(package, draft, plan)
                content = brief(package)
                write(self.output / "content_brief.json", content)
                visuals = plan_context(draft, content["media"], self.settings)
                for visual in visuals.scenes:
                    visual.purpose = "Context only."
                scenes, groups, duration = build(draft, visuals, content, self.settings)
            narration = " ".join(s.text for s in draft.segments)
            audio = dict(
                language="en",
                voice_style=draft.voice,
                words_per_minute=self.settings.words_per_minute,
                narration=narration,
                pronunciation_hints=draft.pronunciation_hints,
                alignment_required=True,
                hard_render_limit_seconds=60,
                estimated_target_seconds=self.settings.max_seconds,
                pauses="Use sentence punctuation; estimated timing must be replaced after audio alignment.",
                synthesis="not generated; free local CPU TTS compatible plain text",
            )
            production = dict(
                schema_version=1,
                validation_status="ready",
                topic_id=self.topic_id,
                input_package=package,
                brief=content,
                script=draft.model_dump(),
                visual_plan=visuals.model_dump(),
                settings=self.settings.model_dump(),
                narration=narration,
                estimated_seconds=duration,
                scenes=scenes,
                subtitles=groups,
                audio=audio,
                quality=quality,
                review=factual_review.model_dump(),
                full_review=review.model_dump(),
                output_format=dict(width=1080, height=1920),
            )
            if profile:
                production["story_profile"] = profile
            if story:
                production["editorial_plan"] = plan
            production["approval"] = dict(
                policy=POLICY, status="supported", digest=seal(production)
            )
            validate_production(production)
            for name, value in dict(
                narrative_plan=dict(
                    title=draft.title,
                    angle=draft.angle,
                    structure=draft.structure,
                    profile=profile,
                    estimated_seconds=duration,
                    spoken_words=len(narration.split()),
                    beats=[
                        dict(
                            segment=s.segment_id,
                            claim_ids=s.claim_ids,
                            spoken=s.text,
                            visual=v.media_id,
                        )
                        for s, v in zip(draft.segments, visuals.scenes, strict=True)
                    ],
                ),
                hook_candidates=[h.model_dump() for h in draft.hooks],
                script=draft.model_dump(),
                scene_plan=scenes,
                subtitle_plan=groups,
                audio_plan=audio,
                media_manifest=content["media"],
                quality_report=quality,
                production_package=production,
            ).items():
                write(self.output / (name + ".json"), value)
            (self.output / "narration.txt").write_text(narration + "\n")
            self.preview(production)
            self.saved["production_package"] = production
            self.stage = "complete"
            self.checkpoint("script_ready")
            self.metrics.update(
                status="SCRIPT_READY",
                estimated_seconds=duration,
                claims=len(content["claims"]),
                scenes=len(scenes),
                subtitle_groups=len(groups),
            )
            return production
        except Exception as exc:
            self.metrics.update(
                status="SCRIPT_DEFERRED",
                failed_stage=self.stage,
                reason=str(exc),
                failure_category=getattr(exc, "code", type(exc).__name__),
            )
            write(self.output / "failure.json", self.metrics)
            if getattr(exc, "code", None) not in {"already_ready", "lease"}:
                self.checkpoint("script_deferred")
            (self.output / "report.html").write_text(
                "<h1>Phase 3 deferred</h1><pre>"
                + html.escape(json.dumps(self.metrics, indent=2))
                + "</pre>"
            )
            raise
        finally:
            self.metrics.update(
                total_seconds=time.perf_counter() - self.started,
                peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                / (1024**2 if sys.platform == "darwin" else 1024),
                billing_run=f"{os.getenv('GITHUB_RUN_ID', 'local')}-{os.getenv('GITHUB_RUN_ATTEMPT', '1')}-{os.getenv('STORY_BILLING_SUFFIX', '')}{os.getenv('STORY_EDIT_SUFFIX', '')}",
                groq=self.llm.metrics(),
                revisions=self.revisions,
            )
            write(self.output / "performance.json", self.metrics)

    def preview(self, p):
        def esc(value):
            return html.escape(str(value), quote=True)

        parts = [
            '<!doctype html><meta charset="utf-8"><title>Phase 3 storyboard</title><style>body{font:17px system-ui;max-width:1100px;margin:2em auto;background:#101722;color:#eee}article{display:inline-block;vertical-align:top;width:300px;margin:15px;padding:12px;background:#202c3d}img,video{width:100%;aspect-ratio:9/16;object-fit:contain;background:#070b11}a{color:#9dcfff}pre{white-space:pre-wrap}b{color:#ffd870}</style>',
            "<h1>"
            + esc(p["script"]["title"])
            + "</h1><p>Storyboard preview — not a rendered video. Timing is provisional.</p>",
            "<p>"
            + esc(p["narration"])
            + "</p><p>"
            + esc(p["estimated_seconds"])
            + " seconds estimated</p>",
        ]
        for scene in p["scenes"]:
            asset = p["brief"]["media"][scene["media_id"]]
            tag = "img" if asset["media_type"] == "image" else "video controls"
            parts.append(
                "<article><"
                + tag
                + ' src="'
                + esc(asset["artifact_path"])
                + '">'
                + ("</video>" if asset["media_type"] == "video" else "")
                + "<h2>"
                + esc(scene["scene_id"])
                + "</h2><p>"
                + esc(f"{scene['start']}–{scene['end']} s")
                + "</p><p>"
                + esc(scene["narration"])
                + "</p><p>"
                + esc(scene["framing"] + " / " + scene["motion"]["preset"] + " / contextual")
                + "</p>"
            )
            for group in p["subtitles"]:
                if group["segment_id"] in scene["segment_ids"]:
                    parts.append(
                        "<p>"
                        + " ".join(
                            "<b>" + esc(w) + "</b>" if i in group["emphasis_indices"] else esc(w)
                            for i, w in enumerate(group["tokens"])
                        )
                        + "</p>"
                    )
            parts.append("<small>" + esc(asset["attribution"]) + "</small></article>")
        parts.append(
            "<h2>Approved evidence and quality review</h2><pre>"
            + esc(json.dumps(dict(claims=p["brief"]["claims"], quality=p["quality"]), indent=2))
            + "</pre>"
        )
        (self.output / "report.html").write_text("".join(parts))
