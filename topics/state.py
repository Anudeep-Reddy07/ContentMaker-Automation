"""Compact allowlisted JSON snapshot; never persist Phase 1 media/model caches."""

import json
from pathlib import Path

TABLES = (
    "topics",
    "topic_discovery_history",
    "research_sources",
    "verified_claims",
    "topic_scores",
    "topic_media",
    "selection_history",
    "production_status",
    "llm_cache",
)
MAX_BYTES = 40_000_000


def export_state(db, path):
    tables = {table: [dict(row) for row in db.query(f"SELECT * FROM {table}")] for table in TABLES}
    # Full article bodies, replaceable LLM caches and provider raw blobs don't belong in Git.
    tables["llm_cache"] = []
    for row in tables["research_sources"]:
        data = json.loads(row["payload"])
        data.pop("text", None)
        data.pop("links", None)
        row["payload"] = json.dumps(data)
    for row in tables["topic_scores"]:
        data = json.loads(row["payload"])
        data.pop("preflight", None)
        row["payload"] = json.dumps(data)
    for row in tables["topic_media"]:
        data = json.loads(row["payload"])
        row["payload"] = json.dumps(
            {
                key: data[key]
                for key in (
                    "candidate_id",
                    "media_url",
                    "source_page_url",
                    "license_name",
                    "license_url",
                    "attribution",
                    "claim_mapping",
                    "content_sha256",
                )
                if key in data
            }
        )
    blob = json.dumps(dict(version=1, tables=tables), sort_keys=True, indent=2)
    if len(blob.encode()) > MAX_BYTES:
        raise ValueError("compact state exceeds 40MB; archive history before continuing")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(blob)
    temporary.replace(path)


def restore_state(db, path):
    path = Path(path)
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("oversized state")
    data = json.loads(path.read_text())
    if data.get("version") != 1 or set(data.get("tables", {})) != set(TABLES):
        raise ValueError("unsupported state schema")
    # One transaction: corrupt snapshots cannot leave partially restored history.
    with db.cursor() as cur:
        for table in reversed(TABLES):
            cur.execute(f"DELETE FROM {table}")
        for table in TABLES:
            columns = [row["name"] for row in db.query(f"PRAGMA table_info({table})")]
            for row in data["tables"][table]:
                if set(row) != set(columns):
                    raise ValueError("invalid state columns")
                cur.execute(
                    f"INSERT INTO {table} ({','.join(columns)}) VALUES ({','.join('?' for _ in columns)})",
                    tuple(row[c] for c in columns),
                )
