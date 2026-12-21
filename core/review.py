"""Review-draft preferences only. No setting grants publication rights."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ReviewPolicy:
    preferred_seconds: tuple[int, int] = (25, 45)
    preferred_assets: int = 3
    draft_assets: int = 2
    timestamp_overlap_ms: int = 20
    min_context_words: int = 6
    context_confidence: float = 0.85
    vocabulary_confidence: float = 0.5
    # Alternative spellings must both occur as alternatives in the approved sentence.
    spellings: tuple[tuple[str, str], ...] = (("pyrrophyta", "pyrrhophyta"),)
    preferred_facts: int = 3
    editorial_review: int = 80


POLICY = ReviewPolicy()
