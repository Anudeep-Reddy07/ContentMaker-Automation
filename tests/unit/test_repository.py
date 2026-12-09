"""SQLite persistence and cache-invalidation tests."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np

from core.schemas import (
    Decision,
    LicenseStatus,
    MediaCandidate,
    MediaType,
    ProviderStats,
    QueryPlan,
    SearchQuery,
)
from database.connection import Database
from database.repository import Repository, normalize_url_key


def make_candidate(candidate_id: str = "c1") -> MediaCandidate:
    return MediaCandidate(
        candidate_id=candidate_id,
        provider="wikimedia",
        media_type=MediaType.IMAGE,
        media_url=f"https://example.org/{candidate_id}.jpg",
        title="Example",
        license_status=LicenseStatus.VERIFIED,
        decision=Decision.ACCEPTED,
        semantic_score=0.8,
        final_score=0.7,
    )


def test_run_lifecycle_and_counts():
    db = Database(":memory:")
    repo = Repository(db)
    repo.create_run("run1", "topic", category="Animals", config_hash="abc")
    repo.save_candidate("run1", make_candidate("a"))
    rejected = make_candidate("b")
    rejected.decision = Decision.REJECTED
    rejected.rejection_reason = "duplicate"
    repo.save_candidate("run1", rejected)
    repo.finish_run("run1", status="completed", counts={"accepted": 1})
    counts = repo.run_counts("run1")
    assert counts == {"total": 2, "accepted": 1, "uncertain": 0, "rejected": 1}
    db.close()


def test_query_plan_persisted():
    db = Database(":memory:")
    repo = Repository(db)
    repo.create_run("run1", "topic")
    plan = QueryPlan(
        topic="topic",
        queries=[SearchQuery(text="a"), SearchQuery(text="b")],
        refinements=[[SearchQuery(text="c")]],
    )
    repo.save_query_plan("run1", plan)
    rows = db.query("SELECT text, round FROM queries ORDER BY id")
    assert [(r["text"], r["round"]) for r in rows] == [("a", 0), ("b", 0), ("c", 1)]
    db.close()


def test_provider_stats_persisted():
    db = Database(":memory:")
    repo = Repository(db)
    repo.create_run("run1", "topic")
    repo.save_provider_stats(
        "run1", [ProviderStats(provider="wikimedia", status="ok", raw_items=10, candidates_kept=4)]
    )
    rows = db.query("SELECT provider, kept FROM provider_stats")
    assert rows[0]["kept"] == 4
    db.close()


def test_embedding_cache_roundtrip():
    db = Database(":memory:")
    repo = Repository(db)
    vector = np.linspace(0.0, 1.0, 512, dtype=np.float32)
    repo.put_embedding("key", "image", vector, model_id="m", model_revision="r1")
    loaded = repo.get_embedding("key")
    assert loaded is not None
    assert np.allclose(loaded, vector)
    assert repo.get_embedding("missing") is None
    db.close()


def test_license_cache_respects_ttl():
    db = Database(":memory:")
    repo = Repository(db)
    repo.put_license_cache(
        "https://example.org/x.jpg",
        "wikimedia",
        {"license_name": "CC0", "status": "verified"},
    )
    assert repo.get_license_cache("https://example.org/x.jpg", ttl_days=7) is not None

    stale = (datetime.now(UTC) - timedelta(days=30)).isoformat()
    with db.cursor() as cur:
        cur.execute("UPDATE license_cache SET fetched_at = ?", (stale,))
    assert repo.get_license_cache("https://example.org/x.jpg", ttl_days=7) is None
    db.close()


def test_normalize_url_key_is_case_insensitive():
    assert normalize_url_key("HTTPS://Example.ORG/A.jpg/") == normalize_url_key(
        "https://example.org/A.jpg"
    )


def test_model_files_recorded():
    db = Database(":memory:")
    repo = Repository(db)
    repo.record_model_files("m", "rev", [("onnx/vision_model.onnx", "abc", 123)])
    rows = db.query("SELECT file, sha256 FROM model_versions")
    assert rows[0]["sha256"] == "abc"
    db.close()


def test_benchmark_result_saved():
    db = Database(":memory:")
    repo = Repository(db)
    repo.save_benchmark("run1", "topic", "Animals", {"accepted": 3})
    rows = db.query("SELECT metrics_json FROM benchmarks")
    assert "accepted" in rows[0]["metrics_json"]
    db.close()
