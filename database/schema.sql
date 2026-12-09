-- Phase 1 SQLite schema.
-- Stores discovery evidence, scoring results and caches. This is operational
-- data for a single repository; it is not a permanent archive.

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS runs (
    run_id           TEXT PRIMARY KEY,
    topic            TEXT NOT NULL,
    category         TEXT,
    config_hash      TEXT,
    scoring_hash     TEXT,
    model_id         TEXT,
    model_revision   TEXT,
    started_at       TEXT NOT NULL,
    finished_at      TEXT,
    status           TEXT NOT NULL DEFAULT 'running',
    report_path      TEXT,
    counts_json      TEXT
);

CREATE TABLE IF NOT EXISTS queries (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id      TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    text        TEXT NOT NULL,
    kind        TEXT NOT NULL,
    priority    INTEGER NOT NULL DEFAULT 50,
    round       INTEGER NOT NULL DEFAULT 0,
    provider    TEXT
);

CREATE TABLE IF NOT EXISTS provider_stats (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id         TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    provider       TEXT NOT NULL,
    status         TEXT NOT NULL,
    budget         INTEGER NOT NULL DEFAULT 0,
    queries_sent   INTEGER NOT NULL DEFAULT 0,
    raw_items      INTEGER NOT NULL DEFAULT 0,
    normalized     INTEGER NOT NULL DEFAULT 0,
    kept           INTEGER NOT NULL DEFAULT 0,
    elapsed_s      REAL NOT NULL DEFAULT 0,
    errors_json    TEXT
);

CREATE TABLE IF NOT EXISTS candidates (
    candidate_id     TEXT PRIMARY KEY,
    run_id           TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    provider         TEXT NOT NULL,
    media_type       TEXT NOT NULL,
    title            TEXT,
    media_url        TEXT NOT NULL,
    normalized_url   TEXT,
    source_page_url  TEXT,
    license_name     TEXT,
    license_url      TEXT,
    license_status   TEXT NOT NULL DEFAULT 'unverified',
    width            INTEGER,
    height           INTEGER,
    duration         REAL,
    file_size        INTEGER,
    mime_type        TEXT,
    content_sha256   TEXT,
    phash            TEXT,
    semantic_score   REAL,
    subject_score    REAL,
    quality_score    REAL,
    composition_score REAL,
    final_score      REAL,
    subject_status   TEXT,
    decision         TEXT,
    rejection_reason TEXT,
    search_query     TEXT,
    payload_json     TEXT NOT NULL,
    created_at       TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_candidates_run ON candidates(run_id);
CREATE INDEX IF NOT EXISTS idx_candidates_sha ON candidates(content_sha256);
CREATE INDEX IF NOT EXISTS idx_candidates_phash ON candidates(phash);

CREATE TABLE IF NOT EXISTS scoring_results (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id        TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    candidate_id  TEXT NOT NULL,
    model_id      TEXT NOT NULL,
    model_revision TEXT NOT NULL,
    scoring_hash  TEXT NOT NULL,
    scores_json   TEXT NOT NULL,
    frames_json   TEXT,
    created_at    TEXT NOT NULL,
    UNIQUE(candidate_id, scoring_hash)
);

-- Embedding cache. cache_key already includes model identity and preprocess
-- version, so a model change invalidates every dependent entry.
CREATE TABLE IF NOT EXISTS embeddings (
    cache_key      TEXT PRIMARY KEY,
    kind           TEXT NOT NULL,
    model_id       TEXT NOT NULL,
    model_revision TEXT NOT NULL,
    dim            INTEGER NOT NULL,
    vector         BLOB NOT NULL,
    created_at     TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS license_cache (
    url_key          TEXT PRIMARY KEY,
    provider         TEXT,
    license_name     TEXT,
    license_url      TEXT,
    creator          TEXT,
    attribution_text TEXT,
    status           TEXT NOT NULL,
    reason           TEXT,
    raw_json         TEXT,
    fetched_at       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS model_versions (
    model_id     TEXT NOT NULL,
    revision     TEXT NOT NULL,
    file         TEXT NOT NULL,
    sha256       TEXT,
    size_bytes   INTEGER,
    verified_at  TEXT NOT NULL,
    PRIMARY KEY (model_id, revision, file)
);

CREATE TABLE IF NOT EXISTS benchmarks (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id       TEXT NOT NULL,
    topic        TEXT NOT NULL,
    category     TEXT,
    metrics_json TEXT NOT NULL,
    created_at   TEXT NOT NULL
);
