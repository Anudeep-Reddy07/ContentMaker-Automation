"""Per-entry assessment recovery with short run-local IDs."""

from collections import Counter

from pydantic import ConfigDict, Field, ValidationError

from topics.llm import Deferred
from topics.models import Assessment, Model


class AssessmentBatch(Model):
    model_config = ConfigDict(extra="ignore")
    # Validate entries separately so one malformed score never discards its peers.
    items: list[dict] = Field(default_factory=list)


INSTRUCTION = """Act as an educational YouTube Shorts editor. Use the supplied short IDs exactly.
Choose a story that can sustain 50 seconds. Prefer a familiar, easily filmed subject with a puzzle, a series of specific actions or observations, a turn and a surprising outcome. For History choose an actual event, discovery or journey with a traceable sequence. Use the concrete subject's common search name, never add an unverified species or attribute. Include the missing step or consequence in research_query.
For a broad subject, propose a narrow angle grounded in the supplied background, not invented facts.
The primary_subject is the SHORT search name of the pictured entity, drawn directly from the source. For animals use the common name alone without behavior, props or habitat. For history name the actual ship, place, person or event. Put actions in research_query only. Do not invent a twist, species or incident absent from the input.
Reject routine appointments, fellowships, meetings, product/institutional announcements, generic overviews,
low-interest daily news, health advice, dangerous instructions and unverified sensational claims.
Reject narrow definitions, isolated facts and anecdotes that run out after one answer. short_form scores development, explanatory depth, a satisfying payoff and visual variety.
Scores are editorial judgments, not probabilities: .8+ curiosity requires an unusual, memorable payoff;
.5 is ordinary educational background; below .5 is routine news. Be selective.
Use exactly the top-level key "items" with an array of objects. Return items with topic_id, primary_subject, curiosity (0..1), novelty (0..1), short_form (0..1),
suitable (boolean), reason, narrative_angle (a specific question/premise, not a script),
research_query (subject plus the key mechanism, at most 10 words), visual_queries (two brief, distinct stock video searches for relevant actions and environments. Avoid names, people, other events, generic scenery and invented details).
Do not invent quotations, evidence or source URLs. Return one item per input ID."""


async def assess(llm, topics):
    mapping = {f"T{i + 1}": topic for i, topic in enumerate(topics)}
    pending, valid, errors = dict(mapping), {}, {}
    for _attempt in range(2):
        if not pending:
            break
        try:
            response = await llm.ask(
                INSTRUCTION,
                [
                    dict(
                        topic_id=key,
                        title=t.title,
                        description=t.description[:320],
                        category=t.category,
                    )
                    for key, t in pending.items()
                ],
                AssessmentBatch,
            )
        except Deferred as exc:
            for key in pending:
                errors[mapping[key].topic_id] = str(exc)
            break
        # Accept original IDs only as a backwards-compatible exact identity; never positional guessing.
        reverse = {t.topic_id: key for key, t in pending.items()}
        items = [item.model_dump() if isinstance(item, Model) else item for item in response.items]
        counts = Counter(reverse.get(item.get("topic_id"), item.get("topic_id")) for item in items)
        for item in items:
            key = reverse.get(item.get("topic_id"), item.get("topic_id"))
            if key not in pending or counts[key] != 1:
                continue
            try:
                value = Assessment.model_validate(dict(item, topic_id=mapping[key].topic_id))
            except ValidationError as exc:
                errors[mapping[key].topic_id] = "assessment schema: " + str(
                    exc.errors(include_input=False)[:2]
                )
                continue
            valid[value.topic_id] = value
            errors.pop(value.topic_id, None)
            pending.pop(key)
    for key in pending:
        errors.setdefault(
            mapping[key].topic_id,
            "assessment missing, duplicate or invalid ID after bounded recovery",
        )
    return valid, errors
