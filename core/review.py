"""Review-draft preferences only. No setting grants publication rights."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ReviewPolicy:
    minimum_seconds: int = 40
    maximum_seconds: int = 60  # exclusive, including rounding to the next video frame
    preferred_seconds: tuple[int, int] = (45, 55)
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


def require_duration(seconds: float, *, fps: int = 30) -> None:
    """Apply the same production window to PCM, encoded frames and live dispatch."""
    import math

    if not (
        POLICY.minimum_seconds <= seconds < POLICY.maximum_seconds
        and math.ceil(seconds * fps - 1e-8) < POLICY.maximum_seconds * fps
    ):
        raise ValueError(
            f"production duration outside [40,60) after frame rounding: {seconds:.4f}s"
        )
