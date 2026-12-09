"""Persistence and cache access for the Phase 1 pipeline."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from core.schemas import MediaCandidate, ProviderStats, QueryPlan
from database.connection import Database


def _now() -> str:
    return datetime.now(UTC).isoformat()


def url_key(url: str) -> str:
    return hashlib.sha256(url.strip().lower().encode("utf-8")).hexdigest()[:32]


class Repository:
    def __init__(self, db: Database) -> None:
        self.db = db

    # -- runs ------------------------------------------------------------
    def create_run(
        self,
        run_id: str,
        topic: str,
        *,
        category: str | None = None,
        config_hash: str | None = None,
        scoring_hash: str | None = None,
        model_id: str | None = None,
        model_revision: str | None = None,
    ) -> None:
        with self.db.cursor() as cur:
            cur.execute(
                """
                INSERT OR REPLACE INTO runs
                    (run_id, topic, category, config_hash, scoring_hash, model_id,
                     model_revision, started_at, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'running')
                """,
                (
                    run_id,
                    topic,
                    category,
                    config_hash,
                    scoring_hash,
                    model_id,
                    model_revision,
                    _now(),
                ),
            )

    def finish_run(
        self,
        run_id: str,
        *,
        status: str,
        report_path: str | None = None,
        counts: dict[str, int] | None = None,
    ) -> None:
        with self.db.cursor() as cur:
            cur.execute(
                """
                UPDATE runs SET finished_at = ?, status = ?, report_path = ?, counts_json = ?
                WHERE run_id = ?
                """,
                (_now(), status, report_path, json.dumps(counts or {}), run_id),
            )

    # -- discovery -------------------------------------------------------
    def save_query_plan(self, run_id: str, plan: QueryPlan) -> None:
        rows = [(run_id, q.text, q.kind, q.priority, 0, None) for q in plan.queries]
        for index, batch in enumerate(plan.refinements, start=1):
            rows.extend((run_id, q.text, q.kind, q.priority, index, None) for q in batch)
        if not rows:
            return
        with self.db.cursor() as cur:
            cur.executemany(
                "INSERT INTO queries (run_id, text, kind, priority, round, provider) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                rows,
            )

    def save_provider_stats(self, run_id: str, stats: Iterable[ProviderStats]) -> None:
        rows = [
            (
                run_id,
                s.provider,
                s.status,
                s.budget,
                s.queries_sent,
                s.raw_items,
                s.normalized_items,
                s.candidates_kept,
                s.elapsed_s,
                json.dumps(s.errors),
            )
            for s in stats
        ]
        if not rows:
            return
        with self.db.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO provider_stats
                    (run_id, provider, status, budget, queries_sent, raw_items,
                     normalized, kept, elapsed_s, errors_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

    def save_candidate(self, run_id: str, candidate: MediaCandidate) -> None:
        payload = candidate.model_dump_json()
        with self.db.cursor() as cur:
            cur.execute(
                """
                INSERT OR REPLACE INTO candidates
                    (candidate_id, run_id, provider, media_type, title, media_url,
                     normalized_url, source_page_url, license_name, license_url,
                     license_status, width, height, duration, file_size, mime_type,
                     content_sha256, phash, semantic_score, subject_score,
                     quality_score, composition_score, final_score, subject_status,
                     decision, rejection_reason, search_query, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                        ?, ?, ?, ?, ?)
                """,
                (
                    candidate.candidate_id,
                    run_id,
                    candidate.provider,
                    candidate.media_type.value,
                    candidate.title,
                    candidate.media_url,
                    normalize_url_key(candidate.media_url),
                    candidate.source_page_url,
                    candidate.license_name,
                    candidate.license_url,
                    candidate.license_status.value,
                    candidate.width,
                    candidate.height,
                    candidate.duration,
                    candidate.file_size,
                    candidate.mime_type,
                    candidate.content_sha256,
                    candidate.phash,
                    candidate.semantic_score,
                    candidate.subject_score,
                    candidate.quality_score,
                    candidate.composition_score,
                    candidate.final_score,
                    candidate.subject_status.value,
                    candidate.decision.value if candidate.decision else None,
                    candidate.rejection_reason,
                    candidate.search_query,
                    payload,
                    _now(),
                ),
            )

    def save_scoring(
        self,
        run_id: str,
        candidate: MediaCandidate,
        *,
        model_id: str,
        model_revision: str,
        scoring_hash: str,
    ) -> None:
        with self.db.cursor() as cur:
            cur.execute(
                """
                INSERT OR REPLACE INTO scoring_results
                    (run_id, candidate_id, model_id, model_revision, scoring_hash,
                     scores_json, frames_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    candidate.candidate_id,
                    model_id,
                    model_revision,
                    scoring_hash,
                    candidate.scores.model_dump_json(),
                    json.dumps([f.model_dump(exclude={"thumbnail_b64"}) for f in candidate.frames]),
                    _now(),
                ),
            )

    # -- caches ----------------------------------------------------------
    def get_embedding(self, cache_key: str) -> np.ndarray | None:
        rows = self.db.query("SELECT dim, vector FROM embeddings WHERE cache_key = ?", (cache_key,))
        if not rows:
            return None
        row = rows[0]
        return np.frombuffer(row["vector"], dtype=np.float32).reshape(int(row["dim"]))

    def put_embedding(
        self,
        cache_key: str,
        kind: str,
        vector: np.ndarray,
        *,
        model_id: str,
        model_revision: str,
    ) -> None:
        flat = np.asarray(vector, dtype=np.float32).reshape(-1)
        with self.db.cursor() as cur:
            cur.execute(
                """
                INSERT OR REPLACE INTO embeddings
                    (cache_key, kind, model_id, model_revision, dim, vector, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (cache_key, kind, model_id, model_revision, flat.size, flat.tobytes(), _now()),
            )

    def get_license_cache(self, url: str, ttl_days: int) -> dict | None:
        rows = self.db.query("SELECT * FROM license_cache WHERE url_key = ?", (url_key(url),))
        if not rows:
            return None
        row = rows[0]
        fetched = datetime.fromisoformat(row["fetched_at"])
        if datetime.now(UTC) - fetched > timedelta(days=ttl_days):
            return None
        return dict(row)

    def put_license_cache(self, url: str, provider: str, payload: dict) -> None:
        with self.db.cursor() as cur:
            cur.execute(
                """
                INSERT OR REPLACE INTO license_cache
                    (url_key, provider, license_name, license_url, creator,
                     attribution_text, status, reason, raw_json, fetched_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    url_key(url),
                    provider,
                    payload.get("license_name"),
                    payload.get("license_url"),
                    payload.get("creator"),
                    payload.get("attribution_text"),
                    payload.get("status", "unverified"),
                    payload.get("reason"),
                    json.dumps(payload, default=str),
                    _now(),
                ),
            )

    def record_model_files(
        self, model_id: str, revision: str, files: Iterable[tuple[str, str | None, int]]
    ) -> None:
        now = _now()
        with self.db.cursor() as cur:
            for name, digest, size in files:
                cur.execute(
                    """
                    INSERT OR REPLACE INTO model_versions
                        (model_id, revision, file, sha256, size_bytes, verified_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (model_id, revision, name, digest, size, now),
                )

    def save_benchmark(self, run_id: str, topic: str, category: str | None, metrics: dict) -> None:
        with self.db.cursor() as cur:
            cur.execute(
                "INSERT INTO benchmarks (run_id, topic, category, metrics_json, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (run_id, topic, category, json.dumps(metrics), _now()),
            )

    # -- reporting -------------------------------------------------------
    def run_counts(self, run_id: str) -> dict[str, int]:
        row = self.db.query(
            """
            SELECT
              COUNT(*) AS total,
              SUM(decision = 'accepted') AS accepted,
              SUM(decision = 'uncertain') AS uncertain,
              SUM(decision = 'rejected') AS rejected
            FROM candidates WHERE run_id = ?
            """,
            (run_id,),
        )
        if not row:
            return {}
        r = row[0]
        return {
            "total": int(r["total"] or 0),
            "accepted": int(r["accepted"] or 0),
            "uncertain": int(r["uncertain"] or 0),
            "rejected": int(r["rejected"] or 0),
        }


def normalize_url_key(url: str) -> str:
    """Normalized URL used for duplicate detection (no scheme/host case noise)."""
    from urllib.parse import urlsplit, urlunsplit

    parts = urlsplit(url.strip())
    scheme = parts.scheme.lower()
    host = parts.netloc.lower()
    if host.endswith(":80") and scheme == "http":
        host = host[:-3]
    if host.endswith(":443") and scheme == "https":
        host = host[:-4]
    path = parts.path.rstrip("/") or "/"
    return urlunsplit((scheme, host, path, parts.query, ""))


def sqlite_path(path: Path | str) -> str:
    return ":memory:" if str(path) == ":memory:" else str(path)
