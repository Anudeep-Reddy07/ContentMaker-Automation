"""Topic history, conservative duplicate detection and checkpointing."""

import json
from datetime import UTC, datetime, timedelta
from difflib import SequenceMatcher

from topics.models import Topic, normalize, now


class Store:
    def __init__(
        self, db, engine=None, semantic_threshold=0.96, retry_minutes=60, provider_minutes=15
    ):
        self.retry_minutes, self.provider_minutes = retry_minutes, provider_minutes
        self.db = db
        self.engine = engine
        self.semantic_threshold = semantic_threshold

    def recover_interrupted(self):
        for row in self.db.query(
            "SELECT payload FROM topics WHERE state IN ('discovered','shortlisted','researching','researched','media_checked')"
        ):
            topic = Topic.model_validate_json(row["payload"])
            topic.state = "deferred"
            topic.reason = "interrupted previous run"
            topic.retry_at = now()
            self.save(topic)

    def duplicate(self, topic):
        rows = []
        for row in self.db.query("SELECT * FROM topics"):
            if row["state"] in {"deferred", "failed"}:
                events = self.db.query(
                    "SELECT payload FROM selection_history WHERE topic_id=? ORDER BY id DESC LIMIT 1",
                    (row["topic_id"],),
                )
                if events:
                    event = json.loads(events[0]["payload"])
                    reason = (event.get("reason") or "").lower()
                    minutes = (
                        self.provider_minutes
                        if any(
                            w in reason
                            for w in ["http", "provider", "timeout", "budget", "credentials"]
                        )
                        else self.retry_minutes
                    )
                    if event.get("at") and datetime.fromisoformat(event["at"]) + timedelta(
                        minutes=minutes
                    ) <= datetime.now(UTC):
                        continue
            # Cooldown applies to the topic, not just its current spelling/ID.
            if (
                row["state"] in {"deferred", "failed"}
                and row["retry_at"]
                and row["retry_at"] <= now()
            ):
                continue
            if row["state"] == "discovered":
                discovered = Topic.model_validate_json(row["payload"]).discovered_at
                if datetime.now(UTC) - datetime.fromisoformat(discovered) >= timedelta(hours=24):
                    continue
            rows.append(row)
        for row in rows:
            title, subject = normalize(topic.title), normalize(topic.primary_subject)
            if (
                topic.topic_id == row["topic_id"]
                or title == row["normalized_title"]
                or subject == row["normalized_subject"]
                or SequenceMatcher(None, title, row["normalized_title"]).ratio() >= 0.9
            ):
                return row["topic_id"]
        if self.engine and rows:
            vectors = self.engine.encode_texts(
                [topic.title] + [json.loads(r["payload"])["title"] for r in rows]
            )
            similarities = vectors[1:] @ vectors[0]
            for row, similarity in zip(rows, similarities, strict=True):
                if float(similarity) >= self.semantic_threshold:
                    return row["topic_id"]
        return None

    def save(self, topic):
        with self.db.cursor() as cur:
            cur.execute(
                "INSERT INTO topics VALUES (?,?,?,?,?,?) ON CONFLICT(topic_id) DO UPDATE SET normalized_title=excluded.normalized_title, normalized_subject=excluded.normalized_subject, state=excluded.state, retry_at=excluded.retry_at, payload=excluded.payload",
                (
                    topic.topic_id,
                    normalize(topic.title),
                    normalize(topic.primary_subject),
                    topic.state,
                    topic.retry_at,
                    topic.model_dump_json(),
                ),
            )

    def discover(self, topic, run_id):
        duplicate = self.duplicate(topic)
        if duplicate:
            self.event("topic_discovery_history", duplicate, run_id, topic.model_dump(mode="json"))
            return False
        self.save(topic)
        self.event("topic_discovery_history", topic.topic_id, run_id, topic.model_dump(mode="json"))
        return True

    def event(self, table, topic_id, run_id, payload):
        if table not in {"topic_discovery_history", "selection_history"}:
            raise ValueError(table)
        with self.db.cursor() as cur:
            cur.execute(
                f"INSERT INTO {table}(topic_id,run_id,payload) VALUES (?,?,?)",
                (topic_id, run_id, json.dumps(payload)),
            )

    def transition(self, topic: Topic, state, run_id, reason=None):
        if topic.state in {"selected", "published"} and state != "published":
            raise ValueError("covered topics cannot be selected again")
        topic.state, topic.reason = state, reason
        topic.retry_at = (
            (
                datetime.now(UTC)
                + timedelta(
                    minutes=self.provider_minutes
                    if reason
                    and any(
                        w in reason.lower()
                        for w in ["http", "provider", "timeout", "budget", "credentials"]
                    )
                    else self.retry_minutes
                )
            ).isoformat()
            if state in {"deferred", "failed"}
            else None
        )
        self.save(topic)
        self.event(
            "selection_history", topic.topic_id, run_id, dict(state=state, reason=reason, at=now())
        )

    def research(self, research):
        with self.db.cursor() as cur:
            cur.execute("DELETE FROM research_sources WHERE topic_id=?", (research.topic_id,))
            cur.execute("DELETE FROM verified_claims WHERE topic_id=?", (research.topic_id,))
            for source in research.sources:
                cur.execute(
                    "INSERT INTO research_sources VALUES (?,?,?)",
                    (research.topic_id, source.url, source.model_dump_json()),
                )
            for claim in research.claims:
                cur.execute(
                    "INSERT INTO verified_claims VALUES (?,?,?)",
                    (research.topic_id, claim.claim_id, claim.model_dump_json()),
                )

    def scores(self, topic_id, scores):
        with self.db.cursor() as cur:
            cur.execute(
                "INSERT OR REPLACE INTO topic_scores VALUES (?,?)", (topic_id, json.dumps(scores))
            )

    def media(self, topic_id, assets):
        with self.db.cursor() as cur:
            for asset in assets:
                cur.execute(
                    "INSERT OR REPLACE INTO topic_media VALUES (?,?,?)",
                    (topic_id, asset["candidate_id"], json.dumps(asset)),
                )
            cur.execute("INSERT OR IGNORE INTO production_status(topic_id) VALUES (?)", (topic_id,))
