"""Benchmark metric tests: labels drive precision/coverage, never invented."""

from __future__ import annotations

from core.schemas import (
    Decision,
    LicenseStatus,
    MediaCandidate,
    MediaType,
    RunReport,
)
from scripts.benchmark import aggregate, precision_metrics


def _candidate(url: str, title: str) -> MediaCandidate:
    return MediaCandidate(
        candidate_id=url[-8:],
        provider="wikimedia",
        media_type=MediaType.IMAGE,
        title=title,
        media_url=url,
        license_status=LicenseStatus.VERIFIED,
        decision=Decision.ACCEPTED,
        final_score=0.8,
    )


def _report(topic: str, candidates: list[MediaCandidate]) -> RunReport:
    return RunReport(
        run_id="r",
        topic=topic,
        accepted=candidates,
        counts={"accepted": len(candidates), "candidates": len(candidates)},
    )


def test_precision_and_subject_accuracy_from_labels():
    report = _report(
        "Titanic",
        [
            _candidate("https://x/a.jpg", "Titanic at Cobh"),
            _candidate("https://x/b.jpg", "Cruise ship"),
        ],
    )
    labels = {
        "Titanic": {
            "a.jpg": {"relevant": True, "correct_subject": True},
            "b.jpg": {"relevant": False, "correct_subject": False},
        }
    }
    metrics = precision_metrics(report, labels)
    assert metrics["precision_at_5"] == 0.5
    assert metrics["subject_accuracy_at_5"] == 0.5
    assert metrics["judged"] == 2
    assert metrics["precision_all"] == 0.5


def test_boolean_labels_count_for_both_metrics():
    report = _report("Titanic", [_candidate("https://x/a.jpg", "Titanic at Cobh")])
    metrics = precision_metrics(report, {"Titanic": {"a.jpg": True}})
    assert metrics["precision_at_5"] == 1.0
    assert metrics["subject_accuracy_at_5"] == 1.0


def test_unlabelled_candidates_stay_pending():
    report = _report("Titanic", [_candidate("https://x/a.jpg", "Titanic")])
    metrics = precision_metrics(report, {"Titanic": {"other.jpg": True}})
    assert metrics["precision_at_5"] is None
    assert "pending" in metrics["precision_status"]


def test_aggregate_sums_discovery_and_coverage():
    first = _report("A", [_candidate("https://x/a.jpg", "A")] * 3)
    first.discovery_summary = {"media_api": {"discovered": 10, "eligible": 6, "accepted": 3}}
    second = _report("B", [])
    second.discovery_summary = {"webpage_scrape": {"discovered": 4, "eligible": 2, "accepted": 0}}
    results = [
        {
            "topic": "A",
            "category": "Animals",
            "accepted": 3,
            "candidates_evaluated": 6,
            "runtime_s": 10.0,
            "peak_rss_mb": 500,
            "discovered": 10,
            "license_rejection_rate": 0.1,
            "discovery_summary": first.discovery_summary,
            "provenance_summary": {},
            "judged": 3,
            "_hits": 2,
            "_subject_hits": 3,
            "_top_hits": 2,
            "_top_judged": 3,
            "_top_subject_hits": 3,
        },
        {
            "topic": "B",
            "category": "History",
            "accepted": 0,
            "candidates_evaluated": 2,
            "runtime_s": 20.0,
            "peak_rss_mb": 600,
            "discovered": 4,
            "license_rejection_rate": 0.2,
            "discovery_summary": second.discovery_summary,
            "provenance_summary": {"generic_context": 2},
            "judged": 0,
            "hits": 0,
        },
    ]
    summary = aggregate(results)
    assert summary["coverage_ratio"] == 0.5
    assert summary["precision_at_5"] == 0.667
    assert summary["precision_all"] == 0.667
    assert summary["subject_accuracy"] == 1.0
    assert summary["discovery_summary"]["media_api"]["accepted"] == 3
    assert summary["discovery_summary"]["webpage_scrape"]["discovered"] == 4
    assert summary["provenance_summary"]["generic_context"] == 2
