"""Shared story brief for ranking, retrieval and writing. No topic-specific scripts."""

import re

from core.review import POLICY
from topics.links import terms

FORMATS = {
    "chronology": "Put events in order. Establish the situation, what people tried, the turn, the outcome and what changed. Never infer cause from sequence.",
    "discovery": "Show the puzzle, what was known, how it was investigated, the decisive observation, the result and why it matters in this case.",
    "behavior": "Open inside an action. Identify the subject and circumstances. Follow the behavior through concrete steps to a surprising detail and its supported consequence.",
    "mystery": "Start with a specific puzzle. Follow the clues. Distinguish alternatives. Close on the supported resolution or exactly what remains unknown.",
    "comparison": "Start with an unexpected contrast. Establish the basis of comparison, build through concrete examples and explain what makes the difference.",
}

SEQUENCE = r"\b(?:after|before|eventually|later|returned|began|discovered|rescued|finally|then|during|(?:1[0-9]|20)\d{2})\b"
INQUIRY = r"\b(?:study|researchers?|observed|experiment|discovery|measured|investigated|scientists?|examined)\b"


def story_brief(topic):
    text = (topic.narrative_angle + " " + topic.description).casefold()
    category = topic.category
    if category in {"History", "Real-life stories"} or (
        category in {"Human achievements", "Inventions and discoveries"}
        and re.search(SEQUENCE, text)
    ):
        shape, target = "chronology", 53
    elif category == "Mysteries":
        shape, target = "mystery", 52
    elif re.search(INQUIRY, text):
        shape, target = "discovery", 49
    elif category in {"Animals", "Nature"}:
        shape, target = "behavior", 48
    else:
        shape, target = "comparison", 46 if category == "Unusual facts" else 49
    return dict(
        format=shape,
        development=FORMATS[shape],
        target_seconds=target,
        preferred_seconds=list(POLICY.preferred_seconds),
        minimum_seconds=POLICY.minimum_seconds,
    )


def narrative_signal(topic):
    """Initial queue order only. An actual draft still requires verified evidence and media."""
    body = topic.description.casefold()
    cues = (
        SEQUENCE,
        INQUIRY,
        r"\b(?:because|while|but|yet|instead|although|however|despite|led to|result|revealed)\b",
        r"\b(?:hunt\w*|flight|migration|defen\w+|rescue\w*|recover\w*|ship\w*|expedition|journey|surviv\w*|erupt\w*|build\w*|ocean|forag\w*|river|forest|birds?|wildlife)\b",
    )
    return (sum(bool(re.search(c, body)) for c in cues) + min(1, len(terms(body)) / 45)) / 5


def material(claims):
    """Measure distinct usable detail and guard against inflation by paraphrase."""
    facts = [c for c in claims if c.verification_status == "Supported"]
    seen = set()
    passages = set()
    words = 0
    for claim in facts:
        passages.update(" ".join(c.excerpt.split()) for c in getattr(claim, "supporting", []))
        new = terms(claim.text) - seen
        words += min(len(claim.text.split()), len(new) * 3)
        seen.update(new)
    # A single anecdote split into many polished claims is still one anecdote.
    # Count contained quotations once. Allow ordinary expansion into spoken prose.
    source_words = sum(
        len(s.split()) for s in passages if not any(s != other and s in other for other in passages)
    )
    inflated = passages and words > 1.25 * source_words
    return dict(
        usable_words=words,
        distinct_terms=len(seen),
        source_words=source_words,
        sufficient=words >= 65 and len(seen) >= 29 and not inflated,
    )
