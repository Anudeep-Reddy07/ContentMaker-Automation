"""One writer, one independent reader. Visual ideas never become factual sources."""

import re
from typing import Literal

from pydantic import Field

from storytelling.development import SpokenLine, SpokenStory
from storytelling.integrity import MeaningReview, digest
from storytelling.models import Model
from topics.package import PackageError

HOOK_WORDS = 14

DIRECT = """Tell ONE story to someone who knows nothing about this subject. Work in order.
Outline first. Choose a thread the claims can actually explain. Pick the most interesting detail and a payoff. Drop tangents, even impressive facts. The supplied angle is optional. No invented stakes.
Then write for the ear. Three possible openings (only the first is spoken). Begin with a concrete subject doing something intriguing, up to 13 words. A statement often works better than a question. By sentence two establish who, where if relevant, the goal or puzzle and what is at stake. Introduce the role of a person, place, vessel or object before using its name alone. Never assume the viewer sees a title or picture.
Continue in natural beats, one or two short sentences per beat. Aim for 112-123 spoken words TOTAL including opening one. Use plain verbs and clear links so each change follows the last. Explain a technical idea through what we can see. Resolve the opening with a specific outcome in the last beat. No recap, lecture, list of facts, decorative numbers, generic engagement or artificial suspense.
C IDs are unordered. Use only these propositions. Attach exact IDs to each line including implied premises and questions. Preserve actor, subgroup, uncertainty, units and chronology. No invented causes, motives, conditions or dialogue. Spell out numbers. Use a specific short cover title (2-5 words) identifying the subject and an accurate teaser as angle.
For each beat supply an action or object and a physical setting as short filmable stock video search phrases (2-4 concrete words, English). Vary the actions, details, environments and conditions through the story. Use only faithful visual equivalents, no specific other event or place, people or lookalike species. Prefer anonymous equipment and environments over reenactments. An empty phrase is fine when none fits. Describe risky substitutions to avoid once in outline. These are illustrative search terms, never additional evidence."""

READ = """ Also listen as a first-time viewer, using ONLY S lines in order (never rely on the title, notes, visuals or unused hooks). Answer all eight clarity checks. Can you identify the subject from the opening? Does each beat follow logically? Are unfamiliar terms introduced? Are situation and stakes established? What sustains curiosity? Does the ending resolve the setup? Does it avoid disconnected research notes? Is the language easy to follow aloud? For each give a specific short observation, the affected S ID and pass, warning or repair. Repair material confusion, missing links, scope or chronology problems and unresolved endings. Warn only on minor polish. Give short precise reasons per factual decision. Flag any misleading illustrative query by its query ID in omit_visuals (e.g. S3a). Generic stock explicitly used as illustration is fine. Never treat queries as supporting evidence."""

FIX = """Edit only the listed IDs. Each replacement must be supported by that line's facts alone. Resolve the issue in context, keeping the story flowing. Introduce a subject by role before name. Use concrete spoken English, short declarative sentences, no new events or quantities, no causal inference. Opening (S1 or H) up to 13 words. Title 2-5 words, angle a short teaser. Keep all other lines similar in length. Don't repeat adjacent text."""


class Outline(Model):
    central_story: str = Field(min_length=8)
    takeaway: str = Field(min_length=5)
    interesting_detail: str = Field(min_length=5)
    setup: str = Field(min_length=5)
    turn: str = Field(min_length=5)
    payoff: str = Field(min_length=5)
    avoid: str


class Beat(SpokenLine):
    action: str
    setting: str


class AudienceStory(Model):
    outline: Outline
    title: str
    angle: str
    hooks: list[SpokenLine] = Field(min_length=3, max_length=3)
    body: list[Beat] = Field(min_length=2, max_length=11)

    def draft(self, style):
        return SpokenStory.model_validate(self.model_dump()).draft(style)

    def concepts(self, draft):
        """Preserve cue IDs through targeted edits. A stale cue is never silently rebound."""
        if len(self.body) + 1 != len(draft.segments):
            return {}
        result = {}
        for line, beat in zip(draft.segments[1:], self.body, strict=True):
            for suffix, term in (("a", beat.action), ("e", beat.setting)):
                term = " ".join(re.findall(r"[A-Za-z]+", term)[:6]).lower()
                if term and line.claim_ids and set(beat.claim_ids).intersection(line.claim_ids):
                    result[line.segment_id + suffix] = term
        return result


class Answer(Model):
    status: Literal["pass", "warning", "repair"]
    line: str
    note: str = Field(min_length=3)


class ListeningChecks(Model):
    subject: Answer
    progression: Answer
    accessible_terms: Answer
    context: Answer
    curiosity: Answer
    resolution: Answer
    connected_story: Answer
    simplicity: Answer


class ViewerReview(MeaningReview):
    clarity: ListeningChecks
    omit_visuals: list[str]


def clarity_defects(draft, review=None):
    """Only high confidence mechanical failures. A link need not repeat a noun."""
    defects = {}
    opening = draft.segments[0]
    if re.match(
        r"^(?:they|he|she|his|her|their|them|this|these|those|its|it (?!took|was (?:a|the) ))\b|"
        r"^(?:how|why|where|when|what) (?:can|do|did|would|could|are|were|was|is) (?:they|he|she|it|these|those)\b",
        opening.text.strip(),
        re.I,
    ):
        defects[opening.segment_id] = "Name the subject and action before using a pronoun."
    final = draft.segments[-1]
    if not final.claim_ids or final.text.endswith("?"):
        defects[final.segment_id] = "Resolve the opening with a supported outcome."
    seen = {s.segment_id for s in draft.segments}
    if review:
        for key, answer in review.clarity.model_dump().items():
            if answer["status"] == "repair":
                if answer["line"] not in seen:
                    raise PackageError("reader repair points to unknown line")
                defects[answer["line"]] = key + " " + answer["note"]
    return defects


def approved_direction(story, draft, review, style):
    proposed = story.concepts(draft)
    return dict(
        format=style,
        outline=story.outline.model_dump(),
        script_digest=digest(draft.model_dump()),
        concepts={k: v for k, v in proposed.items() if k not in review.omit_visuals},
    )


def check_direction(package, draft):
    from topics.visual_roles import validate_use

    plan = package["editorial_plan"]
    review = ViewerReview.model_validate(package["full_review"])
    Outline.model_validate(plan["outline"])
    if (
        plan["script_digest"] != digest(draft.model_dump())
        or plan["format"] != package["story_profile"]["format"]
        or clarity_defects(draft, review)
        or set(plan["concepts"]).intersection(review.omit_visuals)
    ):
        raise PackageError("unresolved or stale narrative review")
    for item in package["brief"]["media"].values():
        validate_use(item, package["brief"]["topic"], plan, draft.segments)
