"""Report generation tests, including HTML escaping of untrusted text."""

from __future__ import annotations

import json

from core.schemas import (
    Decision,
    LicenseStatus,
    MediaCandidate,
    MediaType,
    RunReport,
    ScoreBreakdown,
    SubjectStatus,
    ValidationStatus,
)
from reporting.reports import render_html, summary_markdown, write_reports


def build_report(tmp_path) -> RunReport:
    candidate = MediaCandidate(
        candidate_id="abc123",
        provider="wikimedia",
        media_type=MediaType.IMAGE,
        title='<script>alert("xss")</script> "Axolotl"',
        media_url="https://example.org/a.jpg?x=1&y=2",
        source_page_url="https://commons.wikimedia.org/wiki/File:a.jpg",
        license_name="CC BY 2.0",
        license_url="https://creativecommons.org/licenses/by/2.0/",
        license_status=LicenseStatus.VERIFIED,
        validation_status=ValidationStatus.VALID,
        subject_status=SubjectStatus.VERIFIED,
        width=1200,
        height=800,
        rank=1,
        final_score=0.9,
        semantic_score=0.9,
        subject_score=0.9,
        quality_score=0.8,
        composition_score=0.8,
        decision=Decision.ACCEPTED,
        scores=ScoreBreakdown(
            semantic_score=0.9,
            subject_score=0.9,
            quality_score=0.8,
            composition_score=0.8,
            clip_topic_similarity=0.31,
            clip_subject_similarity=0.32,
            clip_negative_similarity=0.28,
            subject_margin=0.04,
            components={"semantic_relevance": 0.9, "subject_accuracy": 0.9},
        ),
    )
    rejected = MediaCandidate(
        candidate_id="def456",
        provider="openverse",
        media_type=MediaType.IMAGE,
        title="Leopard photo",
        media_url="https://example.org/b.jpg",
        license_status=LicenseStatus.INCOMPATIBLE,
        decision=Decision.REJECTED,
        rejection_reason="subject_mismatch",
        rejection_reasons=["subject_mismatch"],
        decision_detail="a confusable subject matches more strongly",
    )
    return RunReport(
        run_id="test-run",
        topic="How axolotls regenerate their limbs",
        category="Animals",
        counts={"accepted": 1, "uncertain": 0, "rejected": 1, "candidates": 2},
        accepted=[candidate],
        rejected=[rejected],
        warnings=["a warning with <b>markup</b>"],
        thresholds={"semantic_relevance_min": 0.5},
    )


def test_html_escapes_untrusted_text(tmp_path):
    report = build_report(tmp_path)
    html = render_html(report)
    assert "<script>alert" not in html
    assert "&lt;script&gt;" in html
    assert "&lt;b&gt;markup&lt;/b&gt;" in html


def test_html_contains_required_sections(tmp_path):
    html = render_html(build_report(tmp_path))
    for section in (
        "Accepted media",
        "Uncertain media",
        "Rejected media",
        "Provider health",
        "Gates and thresholds",
    ):
        assert section in html
    assert "subject: verified" in html
    assert "subject_mismatch" in html
    assert "raw similarity, not a probability" in html


def test_no_secrets_in_reports(tmp_path, monkeypatch):
    monkeypatch.setenv("PEXELS_API_KEY", "super-secret-key-value")
    report = build_report(tmp_path)
    report.performance.model_id = "Xenova/clip-vit-base-patch32"
    paths = write_reports(tmp_path / "run", report)
    for path in paths.values():
        assert "super-secret-key-value" not in path.read_text(encoding="utf-8")


def test_write_reports_produces_all_artifacts(tmp_path):
    report = build_report(tmp_path)
    paths = write_reports(tmp_path / "run", report)
    expected = {
        "report_json",
        "report_html",
        "accepted",
        "rejected",
        "uncertain",
        "provider_stats",
        "performance",
    }
    assert set(paths) == expected
    for path in paths.values():
        assert path.exists()
    data = json.loads(paths["accepted"].read_text(encoding="utf-8"))
    assert data[0]["candidate_id"] == "abc123"
    summary = summary_markdown(report)
    assert "Phase 1 -" in summary
    assert "| provider | status | used | raw | time |" in summary
