"""Long-form Short writing instructions and small, claim-bound edits."""

from pydantic import Field

from storytelling.models import Draft, Model, Segment
from storytelling.timing import speech_seconds
from topics.package import PackageError

WRITE = """Tell a friend a complete story in spoken English. Follow the supplied story brief. Write 10-12 segments with consecutive S IDs. Aim for the requested TOTAL spoken word count including S1, excluding metadata and unused hooks.
Hook in the first breath. Give three different specific hooks H1-H3 of 4-7 words. Choose one and copy it exactly into S1, with its IDs. Vary hook style. Set the scene and make us wonder, without giving away the answer. Use the middle for distinct concrete steps. Show how one clue leads to the next and hold the decisive result for late in the story. Resolve the opening with a specific final image, consequence or discovery. No filler, repeated conclusions, generic hype or call to action.
Vary sentence lengths. Aim for ten more spoken thoughts averaging 11-12 words. Use plain active language, natural contractions and occasional questions. Avoid jargon, awkward compounds, abbreviations, numbered lists, invented dialogue, technical stage directions or references to particular footage. Describe concrete actions. Never add how often, how quickly, or how well something works without explicit evidence. Let the final action or contrast be the ending. No summaries about flexibility, ingenuity, importance or success. Avoid repeating a phrase across a cut.
Use ONLY the supplied C facts. Provide their exact C IDs per segment and per hook, including implied premises. Pure transitions may have no IDs and factual=false. Preserve actors, population, uncertainty, chronology, units and comparisons. Keep study-specific findings local. Do not invent motives, connections, causes, outcomes, measurements, dates or number words. Write out any supported quantities in spoken English.
Use a vivid title of 2-5 words naming the subject for the cover. Angle is a self-contained, specific one-sentence teaser for the description. Keep both strictly grounded. Choose the closest structure (story for chronology, explanation for discovery, mystery or counterintuitive where appropriate)."""

CHECK = """Audit all C keys against their quoted passages. Check each title, angle, hook and spoken line against the cited C facts. Read S lines together for changing actors, timeline errors, causal implications or a promise left factually unanswered. Titles and teasers can use any verified fact. Allow conversational devices and faithful paraphrases. Reject material changes to scope, certainty, place, time, population, quantities or cause. Similar is not identical, some is not all. Could contribute does not mean provides. An observation doesn't establish frequency, precision, efficiency or success. Keep hypotheses tentative. Never transfer a general behavior to a specific subject. Uncertain fails. Give a concrete brief reason per ID, changed qualifier and possible fix when rejected. Score the selected story 0-1 for hook, continuity, retention, naturalness, visual potential, payoff and originality. Flag padding, repetition and weak payoff as editorial issues."""

EDIT = """Edit only the middle of the attached spoken story to hit the target length. Return up to four replacement segments with the EXACT existing segment IDs. Unlisted lines stay unchanged. Leave the hook and ending intact. Each replacement must carry the correct approved C IDs. Expand with missing actions, context, investigation or consequences using the unused details first. For shortening, condense secondary details. Never repeat or pad. No generic transitions, invented links, extra numbers, altered sequence or lost qualifiers. Use clear sentences, at most two per replacement. Spell numbers out. No stage directions."""


class BeatEdits(Model):
    segments: list[Segment] = Field(min_length=1, max_length=4)


def duration_edit(draft, claims, target, measured=None):
    words = sum(len(s.text.split()) for s in draft.segments)
    seconds = measured or sum(speech_seconds(s.text) for s in draft.segments)
    if measured is None and 44 <= seconds <= 56.5:
        return None
    desired = round(words * target / seconds)
    used = {k for s in draft.segments[1:] for k in s.claim_ids}
    return dict(
        seconds=round(seconds, 2),
        measured=measured is not None,
        target_seconds=target,
        current_words=words,
        change_total_words_by=desired - words,
        target_words=desired,
        story={s.segment_id: [s.text, s.claim_ids] for s in draft.segments},
        eligible_ids=[s.segment_id for s in draft.segments[1:-1]],
        facts={k: c["text"] for k, c in claims.items()},
        unused=list(k for k in claims if k not in used),
    )


def apply_duration_edit(draft, edit, request):
    changes = {s.segment_id: s for s in edit.segments}
    if (
        len(changes) != len(edit.segments)
        or not set(changes) <= set(request["eligible_ids"])
        or any(
            not s.claim_ids or not set(s.claim_ids) <= request["facts"].keys() or not s.factual
            for s in changes.values()
        )
    ):
        raise PackageError("invalid development or evidence reference")
    updated = draft.model_copy(deep=True)
    updated.segments = [changes.get(s.segment_id, s) for s in updated.segments]
    after = sum(len(s.text.split()) for s in updated.segments)
    if abs(after - request["target_words"]) >= abs(request["change_total_words_by"]):
        raise PackageError("duration edit did not advance toward the measured target")
    return Draft.model_validate(updated.model_dump())


def compact_review(body):
    """One exact copy per quotation. All claim checks and qualifiers remain explicit."""
    rows = {r["id"]: r for r in body["assertions"]}
    excerpts = {}
    claims = {}
    for k, c in body["source_passages"].items():
        ids = [excerpts.setdefault(t, f"E{len(excerpts) + 1}") for t in c["verbatim"]]
        claims[k] = dict(
            text=rows[k].get("text", c["verbatim"][0]),
            evidence=ids,
            risk=c["risk"],
            source=c["source"],
            uncertainty=c["uncertainty"],
        )
    return dict(
        subject=body["subject"],
        selected_hook=body["selected_hook"],
        sources=body["sources"],
        quotes={v: k for k, v in excerpts.items()},
        facts=claims,
        assertions=[
            {"id": k}
            if k in claims
            else {
                "id": k,
                "text": r["text"],
                "claim_ids": r["claim_ids"] if k not in {"title", "angle"} else "any",
            }
            for k, r in rows.items()
        ],
    )
