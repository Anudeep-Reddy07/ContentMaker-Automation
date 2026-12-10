"""Additive versioned migrations on the existing Phase 1 database."""

MIGRATIONS = {
    1: """
CREATE TABLE topics (topic_id TEXT PRIMARY KEY, normalized_title TEXT NOT NULL,
 normalized_subject TEXT NOT NULL, state TEXT NOT NULL, retry_at TEXT, payload TEXT NOT NULL);
CREATE INDEX topics_title ON topics(normalized_title);
CREATE INDEX topics_subject ON topics(normalized_subject);
CREATE TABLE topic_discovery_history (id INTEGER PRIMARY KEY, topic_id TEXT NOT NULL REFERENCES topics(topic_id), run_id TEXT NOT NULL, payload TEXT NOT NULL);
CREATE TABLE research_sources (topic_id TEXT NOT NULL REFERENCES topics(topic_id), url TEXT NOT NULL, payload TEXT NOT NULL, PRIMARY KEY(topic_id,url));
CREATE TABLE verified_claims (topic_id TEXT NOT NULL REFERENCES topics(topic_id), claim_id TEXT NOT NULL, payload TEXT NOT NULL, PRIMARY KEY(topic_id,claim_id));
CREATE TABLE topic_scores (topic_id TEXT PRIMARY KEY REFERENCES topics(topic_id), payload TEXT NOT NULL);
CREATE TABLE topic_media (topic_id TEXT NOT NULL REFERENCES topics(topic_id), candidate_id TEXT NOT NULL, payload TEXT NOT NULL, PRIMARY KEY(topic_id,candidate_id));
CREATE TABLE selection_history (id INTEGER PRIMARY KEY, topic_id TEXT NOT NULL REFERENCES topics(topic_id), run_id TEXT NOT NULL, payload TEXT NOT NULL);
CREATE TABLE production_status (topic_id TEXT PRIMARY KEY REFERENCES topics(topic_id), status TEXT NOT NULL DEFAULT 'pending', payload TEXT NOT NULL DEFAULT '{}');
CREATE TABLE llm_cache (cache_key TEXT PRIMARY KEY, payload TEXT NOT NULL);
"""
}


def migrate(connection):
    connection.execute("CREATE TABLE IF NOT EXISTS schema_migrations (version INTEGER PRIMARY KEY)")
    connection.commit()
    applied = {row[0] for row in connection.execute("SELECT version FROM schema_migrations")}
    for version, sql in MIGRATIONS.items():
        if version not in applied:
            try:
                connection.executescript(
                    f"BEGIN IMMEDIATE;\n{sql}\nINSERT INTO schema_migrations VALUES ({version});\nCOMMIT;"
                )
            except Exception:
                connection.rollback()
                raise
