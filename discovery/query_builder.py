"""Deterministic query generation (no LLM).

The generator produces *precise subject queries first*, then contextual queries,
and refuses to broaden until unrelated subjects would become acceptable. It also
emits the positive/negative prompt sets consumed by the CLIP scorer, and flags
ambiguity instead of silently guessing.
"""

from __future__ import annotations

import re

from core.config import SubjectVocabulary
from core.schemas import QueryPlan, SearchQuery

QUESTION_WORDS = {
    "how",
    "why",
    "what",
    "when",
    "where",
    "who",
    "whom",
    "which",
    "whose",
    "did",
    "does",
    "do",
    "is",
    "are",
    "was",
    "were",
    "can",
    "could",
    "should",
    "would",
    "will",
    "the",
    "a",
    "an",
    "of",
}

STOPWORDS = {
    "the",
    "a",
    "an",
    "of",
    "in",
    "on",
    "at",
    "to",
    "for",
    "with",
    "and",
    "or",
    "their",
    "its",
    "his",
    "her",
    "this",
    "that",
    "these",
    "those",
    "from",
    "into",
    "by",
    "as",
    "how",
    "why",
    "what",
    "when",
    "where",
    "who",
    "which",
    "did",
    "does",
    "do",
    "is",
    "are",
    "was",
    "were",
    "can",
    "could",
    "should",
    "would",
    "will",
}

# Small deterministic verb list used only to find the subject noun phrase.
VERB_HINTS = {
    "regenerate",
    "regenerates",
    "regenerating",
    "work",
    "works",
    "built",
    "build",
    "building",
    "sank",
    "sink",
    "sinking",
    "landed",
    "landing",
    "formed",
    "forming",
    "happened",
    "happens",
    "caused",
    "causes",
    "used",
    "uses",
    "made",
    "makes",
    "born",
    "died",
    "discovered",
    "invented",
    "explained",
    "glow",
    "glows",
    "glowing",
    "create",
    "creates",
    "creating",
}

SPLIT_PATTERN = re.compile(r"\s+(?:of|in|on|at|versus|vs\.?|for|with|inside|under|during)\s+", re.I)
TOKEN_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9'\-\.]*")

# Media-type hint words that should not become part of the subject phrase.
MEDIA_WORDS = {
    "photo",
    "photos",
    "video",
    "videos",
    "footage",
    "clip",
    "image",
    "images",
    "picture",
}


def normalize_topic(topic: str) -> str:
    cleaned = re.sub(r"\s+", " ", topic.strip())
    return cleaned.rstrip(" ?.!").strip()


def _content_tokens(text: str) -> list[str]:
    return [
        t
        for t in TOKEN_PATTERN.findall(text)
        if t.lower() not in STOPWORDS and t.lower() not in MEDIA_WORDS
    ]


def _singularize(word: str) -> str:
    lower = word.lower()
    if lower.endswith("ies") and len(lower) > 4:
        return word[:-3] + "y"
    if lower.endswith("ses") or lower.endswith("ss"):
        return word
    if lower.endswith("s") and len(lower) > 4 and not lower.endswith("ss"):
        return word[:-1]
    return word


def heuristic_subject(topic: str) -> str | None:
    """Extract a subject noun phrase without POS tagging.

    Strategy: drop leading question words, split on prepositions, prefer a chunk
    that starts with a non-verb content word, then take that word (plus a
    following capitalised word such as a proper name).
    """
    stripped = normalize_topic(topic)
    while True:
        match = TOKEN_PATTERN.match(stripped)
        if match and match.group(0).lower() in QUESTION_WORDS:
            stripped = stripped[match.end() :].lstrip()
            continue
        break
    if not stripped:
        return None

    chunks = [c for c in SPLIT_PATTERN.split(stripped) if c.strip()]
    if not chunks:
        return None

    def first_content(chunk: str) -> str | None:
        tokens = _content_tokens(chunk)
        return tokens[0] if tokens else None

    chosen: str | None = None
    for chunk in chunks:
        token = first_content(chunk)
        if token is None:
            continue
        if token.lower() in VERB_HINTS or token.lower().endswith("ing"):
            continue
        chosen = chunk
        break
    if chosen is None:
        chosen = max(chunks, key=lambda c: len(_content_tokens(c)), default="")
    if not chosen.strip():
        return None

    original_tokens = TOKEN_PATTERN.findall(chosen)
    tokens = _content_tokens(chosen)
    if not tokens:
        return None

    subject_tokens = [_singularize(tokens[0])]
    # Include a following capitalised token, e.g. "Eiffel Tower", "Apollo 11".
    idx = original_tokens.index(tokens[0])
    if idx + 1 < len(original_tokens):
        nxt = original_tokens[idx + 1]
        if nxt[:1].isupper() or nxt.isdigit():
            subject_tokens.append(nxt)
    subject = " ".join(subject_tokens).strip()
    if subject.lower() in STOPWORDS:
        return None
    return subject


def _dedupe_queries(queries: list[SearchQuery]) -> list[SearchQuery]:
    seen: set[str] = set()
    result: list[SearchQuery] = []
    for query in queries:
        text = re.sub(r"\s+", " ", query.text).strip()
        if not text:
            continue
        key = text.lower()
        if key in seen:
            continue
        seen.add(key)
        result.append(query.model_copy(update={"text": text}))
    return result


def build_query_plan(
    *,
    topic: str,
    vocabulary: SubjectVocabulary,
    category: str | None = None,
    subject: str | None = None,
    context: str | None = None,
    excluded: list[str] | None = None,
    scene: str | None = None,
    max_queries: int = 8,
) -> QueryPlan:
    raw_topic = normalize_topic(topic)
    if not raw_topic:
        raise ValueError("topic must not be empty")

    entry = vocabulary.lookup(raw_topic) if not subject else vocabulary.lookup(subject)
    if entry is None and subject:
        entry = vocabulary.lookup(subject)

    resolved_subject = subject.strip() if subject else (entry.subject if entry else None)
    ambiguity: str | None = None
    if not resolved_subject:
        resolved_subject = heuristic_subject(raw_topic)
        if not resolved_subject:
            ambiguity = (
                "Could not derive a subject phrase from the topic. Provide --subject or "
                "--category so media can be verified against a concrete subject."
            )

    if (
        subject is None
        and entry is None
        and category is None
        and len(_content_tokens(raw_topic)) <= 2
    ):
        ambiguity = (
            f"Topic {raw_topic!r} is a short, potentially ambiguous phrase and no category "
            "was supplied. Supply --category or --subject to disambiguate; candidates will "
            "otherwise be treated as identity-uncertain."
        )

    identity_sensitive = (
        entry.identity_sensitive
        if entry is not None
        else (category in vocabulary.identity_sensitive_categories if category else True)
    )

    canonical = entry.canonical if entry else None
    aliases = list(entry.aliases) if entry else []
    confusables = list(entry.confusables) if entry else []
    provenance_sensitive = bool(
        entry.provenance_sensitive
        if entry is not None and entry.provenance_sensitive is not None
        else (category in {"History", "Stories"})
    )
    excluded_list = [s.strip() for s in (excluded or []) if s and s.strip()]

    subject_text = resolved_subject or raw_topic

    # ---- positive prompts (concrete noun phrases, CLIP-friendly) ----
    positive: list[str] = [
        f"a photo of {with_article(subject_text)}",
        f"a documentary photograph of {subject_text}",
    ]
    if canonical and canonical.lower() != subject_text.lower():
        positive.append(f"a photo of {canonical}")
    for alias in aliases[:2]:
        positive.append(f"a photo of {with_article(alias)}")
    if scene:
        positive.append(scene)
    if context:
        positive.append(f"{subject_text}, {context}")

    # ---- negative prompts ----
    negative: list[str] = [f"a photo of a {c}" for c in confusables]
    negative.extend(vocabulary.generic_negatives)
    if category:
        negative.extend(vocabulary.category_negatives.get(category, []))
    negative.extend(excluded_list)
    negative = _dedupe_strings(negative)

    # ---- queries: precise first ----
    queries: list[SearchQuery] = [
        SearchQuery(text=subject_text, kind="subject", priority=0),
        SearchQuery(text=raw_topic, kind="subject", priority=10),
    ]
    if canonical:
        queries.append(SearchQuery(text=canonical, kind="canonical", priority=20))
    for alias in aliases[:2]:
        queries.append(SearchQuery(text=alias, kind="alias", priority=30))
    for extra in entry.queries if entry else []:
        queries.append(SearchQuery(text=extra, kind="contextual", priority=50))
    if scene:
        queries.append(SearchQuery(text=scene, kind="scene", priority=60))
    if context:
        queries.append(
            SearchQuery(text=f"{subject_text} {context}", kind="contextual", priority=70)
        )
    if category:
        queries.append(
            SearchQuery(text=f"{subject_text} {category.lower()}", kind="contextual", priority=80)
        )

    queries = sorted(_dedupe_queries(queries), key=lambda q: q.priority)[:max_queries]

    # ---- refinement rounds, only if the precise pass is insufficient ----
    refinements: list[list[SearchQuery]] = []
    round_one = [
        SearchQuery(text=f"{subject_text} photograph", kind="refinement", priority=0),
        SearchQuery(text=f"{subject_text} close up", kind="refinement", priority=10),
    ]
    if canonical:
        round_one.append(SearchQuery(text=f"{canonical} photo", kind="refinement", priority=20))
    if category and category.lower() in {"history", "stories"}:
        round_one.append(
            SearchQuery(
                text=f"{subject_text} historical photograph", kind="refinement", priority=30
            )
        )
    refinements.append(_dedupe_queries(round_one))
    round_two = [
        SearchQuery(text=f"{subject_text} detail", kind="refinement", priority=0),
        SearchQuery(text=f"{subject_text} landscape", kind="refinement", priority=10),
    ]
    refinements.append(_dedupe_queries(round_two))

    return QueryPlan(
        topic=raw_topic,
        category=category,
        subject=resolved_subject,
        canonical_name=canonical,
        aliases=aliases,
        excluded_subjects=excluded_list,
        confusables=confusables,
        identity_sensitive=identity_sensitive,
        provenance_sensitive=provenance_sensitive,
        ambiguity=ambiguity,
        positive_prompts=_dedupe_strings(positive),
        negative_prompts=negative,
        queries=queries,
        refinements=refinements,
    )


def with_article(term: str) -> str:
    """Prefix a noun phrase with the correct indefinite article (CLIP prompts)."""
    cleaned = term.strip()
    if not cleaned:
        return cleaned
    first = cleaned.split()[0].lower()
    if first.startswith(("a", "e", "i", "o", "u")):
        return f"an {cleaned}"
    return f"a {cleaned}"


def _dedupe_strings(values: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        key = value.strip().lower()
        if key and key not in seen:
            seen.add(key)
            out.append(value.strip())
    return out
