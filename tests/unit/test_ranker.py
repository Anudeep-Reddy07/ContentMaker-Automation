"""Ranking weights and mandatory gate tests."""

from __future__ import annotations

import pytest

from core.config import load_config
from core.schemas import (
    Decision,
    FrameAnalysis,
    LicenseStatus,
    MediaCandidate,
    MediaType,
    ScoreBreakdown,
    SubjectStatus,
    ValidationStatus,
)
from vision.ranker import Ranker

CONFIG = load_config()


def make_candidate(**overrides) -> MediaCandidate:
    data = {
        "candidate_id": "c1",
        "provider": "wikimedia",
        "media_type": MediaType.IMAGE,
        "media_url": "https://example.org/a.jpg",
        "license_status": LicenseStatus.VERIFIED,
        "validation_status": ValidationStatus.VALID,
        "subject_status": SubjectStatus.VERIFIED,
        "scores": ScoreBreakdown(
            semantic_score=0.9,
            subject_score=0.9,
            quality_score=0.8,
            composition_score=0.8,
            clip_topic_similarity=0.3,
            clip_subject_similarity=0.3,
            clip_negative_similarity=0.2,
            subject_margin=0.1,
        ),
    }
    data.update(overrides)
    return MediaCandidate(**data)


@pytest.fixture
def ranker() -> Ranker:
    return Ranker(CONFIG.scoring)


def test_final_score_uses_configured_weights(ranker):
    candidate = make_candidate()
    score = ranker.final_score(candidate)
    expected = 0.40 * 0.9 + 0.30 * 0.9 + 0.15 * 0.8 + 0.10 * 0.8 + 0.05 * 1.0
    assert score == pytest.approx(round(expected, 4), abs=1e-4)


def test_accepted_when_all_gates_pass(ranker):
    outcome = ranker.evaluate(make_candidate(), identity_sensitive=True)
    assert outcome.decision == Decision.ACCEPTED
    assert outcome.reasons == []


def test_unknown_license_is_rejected(ranker):
    candidate = make_candidate(license_status=LicenseStatus.UNVERIFIED)
    outcome = ranker.evaluate(candidate, identity_sensitive=True)
    assert outcome.decision == Decision.REJECTED
    assert "license_unknown" in outcome.reasons


def test_incompatible_license_is_rejected(ranker):
    candidate = make_candidate(license_status=LicenseStatus.INCOMPATIBLE)
    outcome = ranker.evaluate(candidate, identity_sensitive=True)
    assert "license_incompatible" in outcome.reasons


def test_low_semantic_relevance_rejected(ranker):
    candidate = make_candidate(
        scores=ScoreBreakdown(
            semantic_score=0.2, subject_score=0.9, quality_score=0.9, composition_score=0.9
        )
    )
    outcome = ranker.evaluate(candidate, identity_sensitive=False)
    assert "insufficient_semantic_relevance" in outcome.reasons


def test_subject_mismatch_rejected_despite_high_quality(ranker):
    candidate = make_candidate(
        subject_status=SubjectStatus.MISMATCH,
        scores=ScoreBreakdown(
            semantic_score=0.95,
            subject_score=0.30,
            quality_score=1.0,
            composition_score=1.0,
        ),
    )
    outcome = ranker.evaluate(candidate, identity_sensitive=True)
    assert outcome.decision == Decision.REJECTED
    assert "subject_mismatch" in outcome.reasons


def test_identity_uncertainty_is_not_accepted(ranker):
    candidate = make_candidate(subject_status=SubjectStatus.UNCERTAIN)
    outcome = ranker.evaluate(candidate, identity_sensitive=True)
    assert outcome.decision == Decision.UNCERTAIN
    assert outcome.decision != Decision.ACCEPTED


def test_uncertainty_tolerated_for_non_identity_topics(ranker):
    candidate = make_candidate(subject_status=SubjectStatus.UNCERTAIN)
    outcome = ranker.evaluate(candidate, identity_sensitive=False)
    assert outcome.decision == Decision.ACCEPTED


def test_low_quality_rejected(ranker):
    candidate = make_candidate(
        scores=ScoreBreakdown(
            semantic_score=0.9, subject_score=0.9, quality_score=0.05, composition_score=0.9
        )
    )
    outcome = ranker.evaluate(candidate, identity_sensitive=True)
    assert "low_visual_quality" in outcome.reasons


def test_invalid_media_rejected(ranker):
    candidate = make_candidate(
        validation_status=ValidationStatus.INVALID, rejection_reason="corrupted_media"
    )
    outcome = ranker.evaluate(candidate, identity_sensitive=True)
    assert outcome.decision == Decision.REJECTED


def _frames(semantic_values, subject_values=None) -> list[FrameAnalysis]:
    subject_values = subject_values or semantic_values
    return [
        FrameAnalysis(
            timestamp_s=float(index),
            semantic_score=semantic,
            subject_score=subject,
            quality_score=0.8,
            composition_score=0.7,
            clip_similarity=0.3,
        )
        for index, (semantic, subject) in enumerate(
            zip(semantic_values, subject_values, strict=False)
        )
    ]


def test_video_aggregate_penalises_single_good_frame(ranker):
    frames = _frames([0.95, 0.1, 0.1, 0.1, 0.1])
    aggregate = ranker.aggregate_video(frames)
    assert aggregate is not None
    assert aggregate.semantic_score < 0.5
    assert aggregate.frame_pass_ratio == pytest.approx(0.2)


def test_video_with_consistent_frames_scores_well(ranker):
    frames = _frames([0.9, 0.92, 0.88, 0.91, 0.9])
    aggregate = ranker.aggregate_video(frames)
    assert aggregate is not None
    assert aggregate.semantic_score > 0.85
    assert aggregate.subject_consistency > 0.8


def test_video_gate_rejects_inconsistent_frames(ranker):
    aggregate = ranker.aggregate_video(_frames([0.95, 0.1, 0.1, 0.1, 0.1]))
    candidate = make_candidate(media_type=MediaType.VIDEO)
    outcome = ranker.evaluate(candidate, identity_sensitive=True, video=aggregate)
    assert outcome.decision == Decision.REJECTED
    assert "video_frame_inconsistent" in outcome.reasons


def test_rank_orders_by_final_score(ranker):
    high = make_candidate(candidate_id="high")
    low = make_candidate(
        candidate_id="low",
        scores=ScoreBreakdown(
            semantic_score=0.6, subject_score=0.6, quality_score=0.5, composition_score=0.5
        ),
    )
    for candidate in (high, low):
        candidate.final_score = ranker.final_score(candidate)
    ranked = ranker.rank([low, high])
    assert [c.candidate_id for c in ranked] == ["high", "low"]
    assert [c.rank for c in ranked] == [1, 2]
