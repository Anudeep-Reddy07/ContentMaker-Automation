"""Metadata provenance verification for identity-sensitive historical subjects.

CLIP answers "does this look like the topic". It cannot answer "is this
illustration of *this* event or of a different one": two medieval crowd
engravings are visually indistinguishable, and a model that has never been
trained on a specific 16th-century woodcut has no way to tell them apart.

This module adds a second, independent check based only on the asset's own
records (title, description, tags, source page, filename, creator, date). It
classifies a candidate as:

``authentic``
    The record names the specific subject (a distinctive term from the subject /
    canonical name / aliases appears in the metadata).
``relevant_illustration``
    No exact naming, but the record places the asset in the subject's context
    (a distinctive contextual term plus a historical medium/era marker).
``generic_context``
    Only generic words ("manuscript", "engraving", "crowd", "historical") or no
    usable metadata at all. Visually plausible, not evidence of the subject.
``unrelated``
    The record names a confusable or explicitly excluded subject and never the
    target.

Nothing here is topic-specific: the vocabulary comes from the query plan, a
small generic stop-word/medium list, and the configured confusables. The gate
never *lowers* a visual gate; it can only reject or downgrade a candidate.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from core.config import ProvenanceSection
from core.schemas import MediaCandidate, ProvenanceInfo, ProvenanceStatus, QueryPlan

TOKEN_RE = re.compile(r"[a-z0-9]+")

#: Words that describe *how* an asset was made or catalogued. They are useful
#: context but are never evidence that it depicts the specific subject.
GENERIC_MEDIA_TERMS = {
    "archive",
    "archival",
    "art",
    "artwork",
    "black",
    "card",
    "century",
    "circa",
    "collection",
    "color",
    "colour",
    "commons",
    "copyright",
    "creative",
    "crowd",
    "depiction",
    "detail",
    "drawing",
    "engraving",
    "etching",
    "file",
    "free",
    "graphic",
    "historic",
    "historical",
    "history",
    "illustration",
    "image",
    "jpeg",
    "jpg",
    "lithograph",
    "manuscript",
    "medieval",
    "museum",
    "old",
    "painting",
    "photo",
    "photograph",
    "picture",
    "png",
    "portrait",
    "print",
    "public",
    "scan",
    "scene",
    "sketch",
    "stock",
    "thumb",
    "thumbnail",
    "vintage",
    "webp",
    "white",
    "woodcut",
    "wikipedia",
    "wiki",
}

#: Medium/era words that make an asset a *historical illustration* rather than a
#: photograph of the thing itself.
CONTEXT_TERMS = {
    "century",
    "chronicle",
    "depiction",
    "engraving",
    "etching",
    "illustration",
    "lithograph",
    "manuscript",
    "medieval",
    "painting",
    "period",
    "print",
    "woodcut",
}

#: Very common nouns from subject phrases ("gas crater", "iron tower"). A match
#: on one of these alone is not enough to call an asset authentic.
WEAK_SUBJECT_TERMS = {
    "building",
    "computer",
    "crater",
    "door",
    "engine",
    "eruption",
    "event",
    "flood",
    "gas",
    "incident",
    "island",
    "landing",
    "launch",
    "machine",
    "mission",
    "plague",
    "ship",
    "storm",
    "tower",
    "tree",
    "volcano",
    "wreck",
}

STOPWORDS = {
    "a",
    "an",
    "and",
    "as",
    "at",
    "by",
    "for",
    "from",
    "how",
    "in",
    "into",
    "is",
    "of",
    "on",
    "or",
    "the",
    "their",
    "to",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "why",
    "with",
}


@dataclass
class ProvenanceResult:
    info: ProvenanceInfo
    matched_fields: list[str] = field(default_factory=list)

    @property
    def status(self) -> ProvenanceStatus:
        return self.info.status


def _tokens(text: str | None) -> list[str]:
    if not text:
        return []
    return TOKEN_RE.findall(text.lower())


def _is_distinctive(token: str, min_length: int) -> bool:
    if token.isdigit():
        # A year is distinctive; a short numeric fragment is not.
        return len(token) >= 2
    return len(token) >= min_length and token not in GENERIC_MEDIA_TERMS


def _term_variants(term: str) -> set[str]:
    variants = {term}
    if len(term) > 4 and term.endswith("s"):
        variants.add(term[:-1])
    else:
        variants.add(term + "s")
    return variants


class ProvenanceVerifier:
    """Classify candidates by metadata corroboration of the specific subject."""

    def __init__(
        self,
        plan: QueryPlan,
        settings: ProvenanceSection,
        *,
        confusables: list[str] | None = None,
    ) -> None:
        self.plan = plan
        self.settings = settings
        self.min_length = max(3, settings.min_term_length)
        self.identity_terms = self._identity_terms(plan)
        self.weak_terms = {t for t in self.identity_terms if t in WEAK_SUBJECT_TERMS}
        self.strong_terms = sorted(set(self.identity_terms) - self.weak_terms)
        self.contextual_terms = self._contextual_terms(plan)
        self.conflict_terms = self._conflict_terms(plan, confusables or [])

    # -- vocabulary ------------------------------------------------------
    def _identity_terms(self, plan: QueryPlan) -> set[str]:
        terms: set[str] = set()
        for phrase in (plan.subject, plan.canonical_name, *plan.aliases):
            terms.update(
                t
                for t in _tokens(phrase)
                if t not in STOPWORDS and _is_distinctive(t, self.min_length)
            )
        # The topic contributes only proper nouns and years ("1518", "Boston");
        # ordinary verbs ("sinking") are not subject evidence.
        for raw in TOKEN_RE.findall(plan.topic):
            token = raw.lower()
            if token in STOPWORDS or token in GENERIC_MEDIA_TERMS:
                continue
            is_year = token.isdigit() and len(token) >= 3
            is_proper_noun = raw[:1].isupper()
            if (is_year or is_proper_noun) and token not in WEAK_SUBJECT_TERMS:
                terms.add(token)
        return terms

    def _contextual_terms(self, plan: QueryPlan) -> set[str]:
        """Non-identity terms that still place the asset in the right context.

        Only tokens present in the plan's topic/canonical/aliases that are not
        already identity terms (e.g. a city or era supplied in the topic).
        """
        identity = self._identity_terms(plan)
        extra: set[str] = set()
        for phrase in (plan.topic, plan.canonical_name, *plan.aliases):
            for token in _tokens(phrase):
                if token in STOPWORDS or token in identity or token in GENERIC_MEDIA_TERMS:
                    continue
                if token in WEAK_SUBJECT_TERMS or len(token) < self.min_length:
                    continue
                extra.add(token)
        return extra

    def _conflict_terms(self, plan: QueryPlan, confusables: list[str]) -> set[str]:
        terms: set[str] = set()
        for phrase in (*confusables, *plan.excluded_subjects):
            for token in _tokens(phrase):
                if token in STOPWORDS or token in GENERIC_MEDIA_TERMS:
                    continue
                # Type nouns ("ship", "tower") are shared with legitimate
                # subjects, so they are not conflict evidence on their own.
                if token in WEAK_SUBJECT_TERMS:
                    continue
                if len(token) >= self.min_length or token.isdigit():
                    terms.add(token)
        return terms

    # -- verification ----------------------------------------------------
    def verify(self, candidate: MediaCandidate) -> ProvenanceResult:
        fields = {
            "title": candidate.title,
            "description": candidate.description,
            "tags": " ".join(candidate.tags),
            "source_page_url": candidate.source_page_url,
            "media_url": candidate.media_url,
            "creator": candidate.creator,
            "date": candidate.date,
            "provider": candidate.provider,
        }
        primary_tokens: set[str] = set()
        secondary_tokens: set[str] = set()
        matched_fields: list[str] = []
        primary_fields = {"title", "description", "date", "creator"}
        for name, value in fields.items():
            field_tokens = set(_tokens(value))
            if not field_tokens:
                continue
            (primary_tokens if name in primary_fields else secondary_tokens).update(field_tokens)
            if self._hits(
                self.identity_terms | self.contextual_terms | self.conflict_terms, field_tokens
            ):
                matched_fields.append(name)

        # Media URLs carry a filename, which is often the only textual record a
        # Commons/NASA asset has. Filenames and tags corroborate; they cannot on
        # their own establish that an illustration depicts a specific event.
        filename = Path(candidate.media_url.split("?")[0]).name
        if filename:
            secondary_tokens.update(_tokens(filename))

        tokens = primary_tokens | secondary_tokens
        strong_primary = self._match(self.strong_terms, primary_tokens)
        strong_secondary = self._match(self.strong_terms, secondary_tokens)
        strong = sorted(set(strong_primary) | set(strong_secondary))
        weak = self._match(self.weak_terms, tokens)
        contextual = self._match(self.contextual_terms, tokens)
        medium = sorted(CONTEXT_TERMS & tokens)
        conflicts = self._match(self.conflict_terms, tokens)

        matched = sorted(set(strong) | set(weak))
        score = len(matched) / max(1, len(self.strong_terms) + len(self.weak_terms))
        # Two independent secondary fields (e.g. tags + filename) are accepted
        # as corroboration when the title/description is uninformative.
        corroborated = len(strong_primary) >= max(1, self.settings.authentic_min_terms) or len(
            strong_secondary
        ) >= max(2, self.settings.authentic_min_terms + 1)

        if corroborated:
            status = ProvenanceStatus.AUTHENTIC
            detail = (
                "asset record names the specific subject"
                if strong_primary
                else "subject named consistently across secondary metadata fields"
            )
        elif matched:
            # Only weak/type nouns matched (e.g. "tower" for the Eiffel Tower).
            # That is context, not identity.
            status = ProvenanceStatus.GENERIC_CONTEXT
            detail = (
                "metadata matches only generic subject-type words "
                f"({', '.join(matched)}); the specific subject is not named"
            )
        elif contextual and medium:
            status = ProvenanceStatus.RELEVANT_ILLUSTRATION
            detail = (
                "metadata places the asset in the subject's context "
                f"({', '.join(contextual)}) with a historical medium, but does not name it"
            )
        elif conflicts:
            status = ProvenanceStatus.UNRELATED
            detail = (
                "metadata names a confusable/unrelated subject "
                f"({', '.join(conflicts)}) and never the target"
            )
        else:
            status = ProvenanceStatus.GENERIC_CONTEXT
            detail = (
                "metadata contains no subject-specific evidence"
                if matched_fields or candidate.title
                else "no descriptive metadata was reported by the provider"
            )

        info = ProvenanceInfo(
            status=status,
            score=round(float(score), 4),
            matched_terms=matched,
            contextual_terms=sorted(set(contextual) | set(medium)),
            conflicting_terms=conflicts,
            considered_fields=sorted(set(matched_fields)),
            detail=detail,
        )
        return ProvenanceResult(info=info, matched_fields=matched_fields)

    @staticmethod
    def _match(terms: set[str], tokens: set[str]) -> list[str]:
        return sorted(term for term in terms if _term_variants(term) & tokens)

    @staticmethod
    def _hits(terms: set[str], tokens: set[str]) -> bool:
        return any(_term_variants(term) & tokens for term in terms)


def apply_provenance(
    verifier: ProvenanceVerifier | None, candidate: MediaCandidate
) -> ProvenanceInfo:
    """Attach provenance info to ``candidate`` (not applicable when disabled)."""
    if verifier is None:
        info = ProvenanceInfo(status=ProvenanceStatus.NOT_APPLICABLE)
    else:
        info = verifier.verify(candidate).info
    candidate.provenance = info
    return info
