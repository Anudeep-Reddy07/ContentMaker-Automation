"""Extractive evidence IDs prevent quotation and URL transcription errors."""

import re
from typing import Literal

from pydantic import Field

from topics.links import article_body
from topics.llm import Deferred
from topics.models import Citation, ClaimDraft, Model, ResearchDraft


class ExtractedClaim(Model):
    text: str
    central: bool
    risk: Literal["ordinary", "quantitative", "recent", "extraordinary", "disputed", "high_risk"]
    supporting: list[str]
    contradictory: list[str] = Field(default_factory=list)


class EvidenceDraft(Model):
    narrative_angle: str
    final_title: str
    claims: list[ExtractedClaim] = Field(min_length=1, max_length=10)


def evidence_blocks(documents, *, paragraphs=False):
    blocks = {}
    for doc in documents:
        body = article_body(doc["text"])
        # Do not split names such as "U.S. Army" or strand a pronoun in a
        # separate quotation. Keep the actual passage, including punctuation.
        split = r"(?<!\b[A-Z]\.)(?<=[.!?])\s+|(?<=\])\s+(?=[A-Z])|\n+"
        pieces = []
        for match in re.finditer(r"[^\n]+", body):
            paragraph = match[0]
            if not paragraphs or len(paragraph) > 900:
                pieces.extend(re.split(split, paragraph))
                continue
            if re.search(
                r"(?i)\b(these|those|this challenge|they|them|despite|site)\b", paragraph[:70]
            ):
                start = body.rfind("\n", 0, max(0, match.start() - 1)) + 1
                if match.start() - start >= 30 and match.end() - start <= 700:
                    paragraph = body[start : match.end()]
            if re.search(r"[.!?]", paragraph):
                pieces.append(paragraph)
        for part in pieces:
            if 30 <= len(part) <= 1200:
                blocks[f"E{len(blocks) + 1}"] = Citation(url=doc["url"], excerpt=part)
    return blocks


def materialize(draft, blocks):
    claims = []
    for claim in draft.claims:
        if any(key not in blocks for key in claim.supporting + claim.contradictory):
            raise Deferred("unknown evidence ID")
        claims.append(
            ClaimDraft(
                **claim.model_dump(exclude={"supporting", "contradictory"}),
                supporting=[blocks[k] for k in claim.supporting],
                contradictory=[blocks[k] for k in claim.contradictory],
            )
        )
    return ResearchDraft(
        narrative_angle=draft.narrative_angle, final_title=draft.final_title, claims=claims
    )


class SupportedAngle(Model):
    title: str
    angle: str
    claim_ids: list[str] = Field(min_length=1, max_length=3)


def explicit_causal_support(claim):
    """A causal add-on requires an explicit causal explanation in its cited evidence.

    This is a conservative extra guard, not a replacement for entailment review.
    """
    pattern = r"\b(?:explain\w*|caus\w*|because|therefore|due to|enabl\w*|allow\w*)\b"
    if not re.search(pattern, claim.text, re.I):
        return True
    if any(re.search(pattern, citation.excerpt, re.I) for citation in claim.supporting):
        return True
    # Tentative help is evidence of possible enablement only, never proof of causation.
    return bool(
        re.search(r"\b(may|might|could) (enable|allow)\b", claim.text, re.I)
        and not re.search(r"\b(caus\w*|because|therefore|due to)\b", claim.text, re.I)
        and any(re.search(r"\b(may|might|could) help\b", c.excerpt, re.I) for c in claim.supporting)
    )


def missing_evidence(text):
    """A retrieval disclaimer cannot supply a story premise."""
    return bool(
        re.search(
            r"\b(?:no (?:direct |supporting )?(?:evidence|information|data|facts?) (?:is |was )?(?:provided|available|supplied|found)|(?:provided|supplied) (?:text|evidence|sources?) (?:does?|did) not|insufficient (?:evidence|information) to)\b",
            text,
            re.I,
        )
    )


def explicit_population(text, support):
    """Guard against attributing a general process to a newly named population."""
    match = re.match(
        r"(?:(?:some|many|most|all|these) )?([a-z]{2,}s)(?:['’]| (?:follow|engage|use|produce|show|exhibit|display|rely|perform|can|may|often|usually|typically|are|have)\b)",
        text.casefold(),
    )
    if not match:
        return True
    population = match[1]
    if population in {"this", "species", "others", "these", "those", "organisms"}:
        return True
    root = population[:-1]
    variants = {population, root}
    if population.endswith("ies"):
        variants.add(population[:-3] + "y")
    if population.endswith(("ses", "ches", "xes", "shes")):
        variants.add(population[:-2])
    return any(variants.intersection(re.findall("[a-z]+", c.excerpt.casefold())) for c in support)
