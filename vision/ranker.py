"""Weighted ranking and mandatory acceptance gates.

Weighted scores only order candidates that already passed every gate. A
candidate can never compensate for wrong subject identity with sharpness or
attractive composition.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from core.config import ScoringConfig
from core.schemas import (
    Decision,
    FrameAnalysis,
    LicenseStatus,
    MediaCandidate,
    ProvenanceStatus,
    RejectionReason,
    SubjectStatus,
    ValidationStatus,
)


@dataclass
class GateOutcome:
    decision: Decision
    reasons: list[str] = field(default_factory=list)
    detail: str | None = None


@dataclass
class VideoAggregate:
    semantic_score: float
    subject_score: float
    quality_score: float
    composition_score: float
    frame_pass_ratio: float
    subject_consistency: float
    frames_used: int


class Ranker:
    def __init__(self, scoring: ScoringConfig) -> None:
        self.scoring = scoring
        self.weights = scoring.weights.as_dict()
        self.gates = scoring.gates

    # -- video aggregation ----------------------------------------------
    def aggregate_video(self, frames: list[FrameAnalysis]) -> VideoAggregate | None:
        if not frames:
            return None
        semantics = np.array([f.semantic_score for f in frames], dtype=np.float32)
        subjects = np.array([f.subject_score for f in frames], dtype=np.float32)
        qualities = np.array([f.quality_score for f in frames], dtype=np.float32)
        compositions = np.array([f.composition_score for f in frames], dtype=np.float32)

        config = self.scoring.aggregation
        weights = config.video_semantic
        percentile = self.gates.video.percentile
        p25 = float(np.percentile(semantics, percentile * 100))
        semantic = (
            weights.mean * float(semantics.mean())
            + weights.p25 * p25
            + weights.min * float(semantics.min())
        )

        spread = float(subjects.max() - subjects.min())
        consistency = float(np.clip(1.0 - spread / 0.30, 0.0, 1.0))
        weight = config.video_subject_consistency_weight
        subject = float(subjects.mean()) * (1 - weight) + consistency * weight

        pass_ratio = float((semantics >= self.gates.video.frame_semantic_min).mean())
        return VideoAggregate(
            semantic_score=round(float(np.clip(semantic, 0.0, 1.0)), 4),
            subject_score=round(float(np.clip(subject, 0.0, 1.0)), 4),
            quality_score=round(float(qualities.mean()), 4),
            composition_score=round(float(compositions.mean()), 4),
            frame_pass_ratio=round(pass_ratio, 4),
            subject_consistency=round(consistency, 4),
            frames_used=len(frames),
        )

    # -- scoring ---------------------------------------------------------
    def final_score(self, candidate: MediaCandidate) -> float:
        scores = candidate.scores
        components = {
            "semantic_relevance": scores.semantic_score or 0.0,
            "subject_accuracy": scores.subject_score or 0.0,
            "visual_quality": scores.quality_score or 0.0,
            "composition": scores.composition_score or 0.0,
            "uniqueness": (
                scores.uniqueness_score
                if scores.uniqueness_score is not None
                else self.scoring.uniqueness.best_representative
            ),
        }
        total = sum(self.weights[key] * value for key, value in components.items())
        scores.components = {k: round(v, 4) for k, v in components.items()}
        return round(float(total), 4)

    # -- gates -----------------------------------------------------------
    def evaluate(
        self,
        candidate: MediaCandidate,
        *,
        identity_sensitive: bool,
        video: VideoAggregate | None = None,
        provenance_sensitive: bool = False,
    ) -> GateOutcome:
        reasons: list[str] = []
        detail = None

        if (
            self.gates.require_license_verified
            and candidate.license_status != LicenseStatus.VERIFIED
        ):
            reasons.append(
                RejectionReason.LICENSE_INCOMPATIBLE.value
                if candidate.license_status == LicenseStatus.INCOMPATIBLE
                else RejectionReason.LICENSE_UNKNOWN.value
            )
            if candidate.license_info and candidate.license_info.reason:
                detail = candidate.license_info.reason

        if candidate.validation_status == ValidationStatus.INVALID:
            reasons.append(candidate.rejection_reason or RejectionReason.CORRUPTED_MEDIA.value)

        if candidate.download_status.value == "failed":
            reasons.append(RejectionReason.DOWNLOAD_FAILED.value)

        semantic = candidate.scores.semantic_score or 0.0
        if semantic < self.gates.semantic_relevance_min:
            reasons.append(RejectionReason.INSUFFICIENT_SEMANTIC_RELEVANCE.value)

        required_subject = (
            self.gates.identity_sensitive_subject_min
            if identity_sensitive
            else self.gates.subject_min
        )
        subject = candidate.scores.subject_score or 0.0
        if candidate.subject_status == SubjectStatus.MISMATCH or subject < self.gates.subject_min:
            reasons.append(RejectionReason.SUBJECT_MISMATCH.value)

        quality = candidate.scores.quality_score or 0.0
        if quality < self.gates.quality_min:
            reasons.append(RejectionReason.LOW_VISUAL_QUALITY.value)

        if video is not None:
            if video.frame_pass_ratio < self.gates.video.frame_pass_ratio_min:
                reasons.append(RejectionReason.VIDEO_FRAME_INCONSISTENT.value)
            elif video.subject_score < required_subject and identity_sensitive:
                reasons.append(RejectionReason.SUBJECT_UNCERTAIN.value)

        # Provenance is an independent gate: it can reject a visually plausible
        # illustration that the record attributes to a different subject.
        provenance = candidate.provenance
        if (
            provenance_sensitive
            and provenance is not None
            and provenance.status == ProvenanceStatus.UNRELATED
        ):
            reasons.append(RejectionReason.PROVENANCE_MISMATCH.value)
            detail = detail or provenance.detail

        if reasons:
            for reason in dict.fromkeys(reasons):
                candidate.add_rejection(reason, detail)
            return GateOutcome(Decision.REJECTED, list(dict.fromkeys(reasons)), detail)

        # There is nothing disqualifying, but identity may still be unproven on an
        # identity-sensitive topic. Such candidates are surfaced as uncertain and
        # are never presented as accepted.
        if identity_sensitive and candidate.subject_status != SubjectStatus.VERIFIED:
            candidate.add_rejection(RejectionReason.SUBJECT_UNCERTAIN, "identity not confirmed")
            return GateOutcome(
                Decision.UNCERTAIN,
                [RejectionReason.SUBJECT_UNCERTAIN.value],
                "identity could not be confirmed for an identity-sensitive topic",
            )

        # On historical/named topics a generic contextual illustration is not an
        # authentic depiction of the event. It is surfaced for review, never
        # accepted as the subject.
        if provenance_sensitive and (
            provenance is None or provenance.status == ProvenanceStatus.GENERIC_CONTEXT
        ):
            note = provenance.detail if provenance is not None else "no provenance check ran"
            candidate.add_rejection(
                RejectionReason.PROVENANCE_UNVERIFIED,
                f"subject not corroborated by metadata: {note}",
            )
            return GateOutcome(
                Decision.UNCERTAIN,
                [RejectionReason.PROVENANCE_UNVERIFIED.value],
                "metadata does not identify the specific historical subject",
            )

        return GateOutcome(Decision.ACCEPTED, [], None)

    # -- ordering --------------------------------------------------------
    def rank(self, candidates: list[MediaCandidate]) -> list[MediaCandidate]:
        ordered = sorted(
            candidates,
            key=lambda c: (
                -(c.final_score or 0.0),
                -(c.scores.semantic_score or 0.0),
                -(c.scores.quality_score or 0.0),
                c.provider,
            ),
        )
        for index, candidate in enumerate(ordered, start=1):
            candidate.rank = index
        return ordered
