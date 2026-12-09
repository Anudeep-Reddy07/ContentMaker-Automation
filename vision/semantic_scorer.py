"""CLIP-based semantic and subject scoring.

Two distinct questions are measured:

* **semantic relevance** -- does the image relate to the topic at all?
* **subject accuracy** -- is it the *exact* subject (axolotl vs salamander,
  Saturn vs Jupiter, Titanic vs a cruise ship)?

CLIP cosine similarities are mapped onto a documented 0..1 scale with bounds
taken from calibration; they are never reported as probabilities.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from core.config import ScoringConfig
from core.schemas import QueryPlan, SubjectStatus
from discovery.query_builder import with_article
from vision.embeddings import EmbeddingEngine

#: Cosine margins smaller than this are treated as a tie (no evidence either way).
_TIE_MARGIN = 0.002


@dataclass
class PromptSet:
    topic: list[str]
    subject: list[str]
    negative: list[str]
    topic_emb: np.ndarray
    subject_emb: np.ndarray
    negative_emb: np.ndarray
    prompt_stats: dict[str, int] = field(default_factory=dict)

    @classmethod
    def build(cls, engine: EmbeddingEngine, plan: QueryPlan) -> PromptSet:
        topic = list(dict.fromkeys(plan.positive_prompts))
        subject_text = plan.subject or plan.topic
        subject = [
            f"a photo of {with_article(subject_text)}",
            f"a close-up photo of {with_article(subject_text)}",
        ]
        if plan.canonical_name:
            subject.append(f"a photo of {plan.canonical_name}")
        for alias in plan.aliases[:2]:
            subject.append(f"a photo of {with_article(alias)}")
        subject = list(dict.fromkeys(subject))
        negative = list(dict.fromkeys(plan.negative_prompts))

        topic_emb = engine.encode_texts(topic)
        subject_emb = engine.encode_texts(subject)
        negative_emb = engine.encode_texts(negative) if negative else np.zeros((0, 512), np.float32)
        return cls(
            topic=topic,
            subject=subject,
            negative=negative,
            topic_emb=topic_emb,
            subject_emb=subject_emb,
            negative_emb=negative_emb,
            prompt_stats={
                "topic_prompts": len(topic),
                "subject_prompts": len(subject),
                "negative_prompts": len(negative),
            },
        )

    def embed_all(self) -> np.ndarray:
        blocks = [self.topic_emb, self.subject_emb]
        if self.negative_emb.size:
            blocks.append(self.negative_emb)
        return np.vstack(blocks)


@dataclass
class VisualAssessment:
    semantic_score: float
    subject_score: float
    subject_status: SubjectStatus
    clip_topic_similarity: float
    clip_subject_similarity: float
    clip_negative_similarity: float | None
    subject_margin: float
    detail: str | None = None


class SemanticScorer:
    def __init__(self, scoring: ScoringConfig, prompts: PromptSet) -> None:
        self.scoring = scoring
        self.prompts = prompts
        self.bounds = scoring.normalization.clip_similarity
        self.margin_scale = max(1e-6, scoring.normalization.margin_scale)

    def scale(self, similarity: float) -> float:
        """Map a cosine similarity onto 0..1 using calibrated bounds."""
        span = max(1e-6, self.bounds.max - self.bounds.min)
        return float(np.clip((similarity - self.bounds.min) / span, 0.0, 1.0))

    def assess(
        self,
        embedding: np.ndarray,
        *,
        identity_sensitive: bool = True,
    ) -> VisualAssessment:
        vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
        norm = np.linalg.norm(vector)
        if norm == 0:
            raise ValueError("cannot assess a zero embedding")
        vector = vector / norm

        topic_sim = (
            float(np.max(self.prompts.topic_emb @ vector)) if self.prompts.topic_emb.size else 0.0
        )
        if self.prompts.subject_emb.size:
            subject_sim = float(np.max(self.prompts.subject_emb @ vector))
        else:
            subject_sim = topic_sim
        negative_sim: float | None = None
        if self.prompts.negative_emb.size:
            negative_sim = float(np.max(self.prompts.negative_emb @ vector))

        margin = subject_sim - negative_sim if negative_sim is not None else subject_sim

        semantic_score = self.scale(topic_sim)
        s_pos = self.scale(subject_sim)
        s_margin = float(np.clip(0.5 + margin / (2 * self.margin_scale), 0.0, 1.0))
        subject_score = 0.45 * s_pos + 0.55 * s_margin

        gates = self.scoring.gates
        required = gates.identity_sensitive_subject_min if identity_sensitive else gates.subject_min
        if negative_sim is not None and negative_sim > subject_sim + _TIE_MARGIN:
            status = SubjectStatus.MISMATCH
            detail = "a confusable subject matches more strongly than the target subject"
        elif margin < gates.subject_margin_min:
            status = SubjectStatus.MISMATCH
            detail = f"subject margin {margin:+.3f} below required {gates.subject_margin_min:+.3f}"
        elif subject_score < required:
            status = SubjectStatus.UNCERTAIN
            detail = (
                f"subject score {subject_score:.2f} below the "
                f"{'identity-sensitive ' if identity_sensitive else ''}gate {required:.2f}"
            )
        else:
            status = SubjectStatus.VERIFIED
            detail = None

        return VisualAssessment(
            semantic_score=round(semantic_score, 4),
            subject_score=round(float(subject_score), 4),
            subject_status=status,
            clip_topic_similarity=round(topic_sim, 4),
            clip_subject_similarity=round(subject_sim, 4),
            clip_negative_similarity=(round(negative_sim, 4) if negative_sim is not None else None),
            subject_margin=round(margin, 4),
            detail=detail,
        )
