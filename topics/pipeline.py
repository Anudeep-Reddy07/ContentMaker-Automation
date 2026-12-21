"""Checkpointed discovery -> evidence -> actual media -> package orchestration."""

import html
import json
import os
import re
import resource
import sys
import time
import uuid
from pathlib import Path

from core.review import POLICY
from topics.assessment import assess
from topics.models import now


def media_signals(subject, assets):
    """Rank metadata leads only. CLIP and licensing remain mandatory downstream."""

    def words(text):
        return {w.removesuffix("s") for w in re.findall(r"[^\W_]+", text.casefold()) if len(w) > 2}

    terms = words(subject)
    counts = {}
    footage = 0.0
    for candidate in assets.get("candidates", []):
        label = candidate.get("title") or candidate.get("visual_hint") or ""
        hits = terms & words(label)
        strength = len(hits) / len(terms) if terms and label else 0.15
        provider = candidate["provider"]
        counts[provider] = min(3, counts.get(provider, 0) + strength)
        if candidate.get("media_type") == "video":
            footage = max(footage, strength)
    return min(sum(counts.values()) / 6, 1), footage


def score(assessment, media, reliability, weights):
    components = dict(
        curiosity=assessment.curiosity,
        novelty=assessment.novelty,
        short_form=assessment.short_form,
        media=media,
        reliability=reliability,
    )
    return dict(
        components=components,
        weights=weights,
        total=sum(components[k] * v for k, v in weights.items()),
        interpretation="Editorial assessments; not measured engagement probabilities",
    )


class Pipeline:
    def __init__(
        self,
        settings,
        store,
        discovery,
        llm,
        researcher,
        media,
        output=Path("outputs"),
        run_id=None,
    ):
        self.settings, self.store, self.discovery, self.llm, self.researcher, self.media = (
            settings,
            store,
            discovery,
            llm,
            researcher,
            media,
        )
        self.run_id = run_id or "phase2-" + now().replace(":", "-") + "-" + uuid.uuid4().hex[:6]
        self.path = output / self.run_id
        self.path.mkdir(parents=True, exist_ok=True)
        (self.path / "topic_packages").mkdir(exist_ok=True)
        self.discovered, self.shortlisted, self.researched, self.selected, self.rejected = (
            [],
            [],
            [],
            [],
            [],
        )
        self.errors = []
        self.assessments = {}
        self.media_results = {}
        self.research_attempts = 0
        self.started = time.perf_counter()
        self.full_runs = 0

    def log(self, message):
        with (self.path / "execution.log").open("a") as handle:
            handle.write(now() + " " + message + "\n")

    def transition(self, topic, state, reason=None):
        self.store.transition(topic, state, self.run_id, reason)
        self.log(f"{topic.topic_id}: {state}: {reason or ''}")

    def defer(self, topic, reason):
        self.transition(topic, "deferred", reason)
        self.rejected.append(topic.model_dump(mode="json"))

    def checkpoint(self):
        duplicates = sum(
            r.get("reason", "").startswith("duplicate") for r in self.rejected if r.get("reason")
        )
        supported = [
            c
            for r in self.researched
            for c in r["claims"]
            if c["verification_status"] == "Supported"
        ]
        metrics = dict(
            pipeline_status="SELECTED" if self.selected else "NO_SELECTION",
            discovered=len(self.discovered),
            eligible=max(0, len(self.discovered) - duplicates),
            duplicate_exclusions=duplicates,
            valid_assessments=len(self.assessments),
            relevant_sources_retrieved=sum(len(r["sources"]) for r in self.researched),
            claims_extracted=sum(len(r["claims"]) for r in self.researched),
            claims_verified=len(supported),
            single_source_topics=sum(
                r["accepted"]
                and any(
                    c["central"]
                    and c["verification_status"] == "Supported"
                    and c["independent_sources"] == 1
                    for c in r["claims"]
                )
                for r in self.researched
            ),
            multiple_source_topics=sum(
                r["accepted"]
                and all(c["independent_sources"] >= 2 for c in r["claims"] if c["central"])
                for r in self.researched
            ),
            accepted_media_assets=sum(
                r.get("accepted_assets", 0) for r in self.media_results.values()
            ),
            shortlisted=len(self.shortlisted),
            assessed=len(self.assessments),
            research_attempted=self.research_attempts,
            researched=len(self.researched),
            research_verified=sum(r["accepted"] for r in self.researched),
            media_preflight=sum("preflight" in r for r in self.media_results.values()),
            media_verified=sum(
                r.get("accepted_assets", 0) >= self.settings.min_assets
                for r in self.media_results.values()
            ),
            selected=len(self.selected),
            full_media_runs=self.full_runs,
            total_seconds=time.perf_counter() - self.started,
            peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            / (1024**2 if sys.platform == "darwin" else 1024),
            groq=self.llm.metrics(),
            errors=self.errors + self.discovery.errors,
        )
        for name, data in [
            ("discovered_topics", self.discovered),
            ("shortlisted_topics", self.shortlisted),
            ("research_results", self.researched),
            ("selected_topics", self.selected),
            ("rejected_topics", self.rejected),
            ("performance", metrics),
            ("assessments", self.assessments),
            ("media_results", self.media_results),
            (
                "http_diagnostics",
                getattr(getattr(self.discovery, "wikipedia", None), "events", [])
                if hasattr(self.discovery, "wikipedia")
                and isinstance(getattr(self.discovery.wikipedia, "events", None), list)
                else [],
            ),
        ]:
            self.write(self.path / (name + ".json"), data)
        (self.path / "report.html").write_text(
            '<!doctype html><meta charset="utf-8"><title>Phase 2 report</title><h1>Phase 2</h1><pre>'
            + html.escape(json.dumps(metrics, indent=2))
            + "</pre><h2>Selected topics</h2>"
            + "".join("<p>" + html.escape(p["topic"]["title"]) + "</p>" for p in self.selected)
            + "<h2>Deferred / rejected</h2><pre>"
            + html.escape(json.dumps(self.rejected, indent=2))
            + "</pre><h2>Research evidence and retrieval diagnostics</h2><pre>"
            + html.escape(json.dumps(self.researched, indent=2))
            + "</pre><h2>Provider and media outcomes</h2><pre>"
            + html.escape(json.dumps(self.media_results, indent=2))
            + "</pre>"
        )

    @staticmethod
    def write(path, value):
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
        temporary.replace(path)

    async def run(self, categories, manual=None):
        self.log("Starting Phase 2")
        try:
            self.store.recover_interrupted()
            topics = (
                [manual]
                if manual
                else await self.discovery.run(categories, self.settings.candidates)
            )
            minimum = (
                POLICY.draft_assets
                if os.getenv("CONTENTMAKER_REVIEW_DRAFT") == "1"
                else self.settings.min_assets
            )
            fresh = []
            for topic in topics:
                topic.original_discovery_subject = topic.original_discovery_subject or topic.title
                if self.store.discover(topic, self.run_id):
                    fresh.append(topic)
                else:
                    self.rejected.append(
                        dict(
                            **topic.model_dump(exclude={"reason", "state"}),
                            state="rejected",
                            reason="duplicate or previously covered",
                        )
                    )
            self.discovered = [t.model_dump(mode="json") for t in topics]
            self.checkpoint()
            assessed = []
            for start in range(0, len(fresh), 6):
                if (
                    os.getenv("CONTENTMAKER_REVIEW_DRAFT")
                    and len(assessed) >= self.settings.research_budget
                ):
                    break
                batch = fresh[start : start + 6]
                mapping, invalid = await assess(self.llm, batch)
                for topic in batch:
                    if topic.topic_id not in mapping:
                        self.defer(topic, invalid[topic.topic_id])
                        continue
                    a = mapping[topic.topic_id]
                    topic.primary_subject, topic.curiosity_score = a.primary_subject, a.curiosity
                    topic.narrative_angle, topic.research_query = (
                        a.narrative_angle,
                        a.research_query,
                    )
                    self.assessments[topic.topic_id] = a.model_dump()
                    if (
                        not a.suitable
                        or a.short_form < self.settings.min_short_form
                        or a.curiosity < self.settings.min_curiosity
                    ):
                        self.transition(topic, "rejected", a.reason)
                        self.rejected.append(topic.model_dump(mode="json"))
                    else:
                        assessed.append((topic, a))
                self.checkpoint()
            assessed.sort(
                key=lambda pair: score(pair[1], 0, 0, self.settings.weights)["total"], reverse=True
            )
            ready = []
            seen_subjects = set()
            for topic, assessment in assessed:
                from topics.models import normalize

                subject = normalize(topic.primary_subject)
                covered = self.store.db.query(
                    "SELECT topic_id FROM topics WHERE normalized_subject=? AND state IN ('selected','published')",
                    (subject,),
                )
                if subject in seen_subjects or covered:
                    self.defer(topic, "duplicate assessed subject")
                    continue
                seen_subjects.add(subject)
                if (
                    os.getenv("CONTENTMAKER_REVIEW_DRAFT")
                    and len(ready) >= self.settings.media_budget
                    and sum(
                        media_signals(t.primary_subject, s["preflight"])[0] >= 0.5
                        for t, _, _, s in ready
                    )
                    >= self.settings.selected
                ):
                    self.defer(topic, "sufficient preflight leads for full retrieval budget")
                    continue
                if self.research_attempts >= self.settings.research_budget:
                    self.defer(topic, "research budget exhausted")
                    continue
                self.transition(topic, "shortlisted")
                self.shortlisted.append(topic.model_dump(mode="json"))
                try:
                    self.transition(topic, "researching")
                    self.research_attempts += 1
                    research = await self.researcher.run(topic)
                    topic.research_status = (
                        "verified" if research.accepted else "insufficient_evidence"
                    )
                    self.researched.append(research.model_dump(mode="json"))
                    if not research.accepted:
                        # Missing/access-blocked evidence is retryable; disputes remain explicit.
                        self.defer(
                            topic,
                            research.failure_reason
                            or "central claims fail configured evidence acceptance policy",
                        )
                        continue
                    self.transition(topic, "researched")
                    preflight = await self.media.preflight(topic, research.claims)
                    self.media_results[topic.topic_id] = dict(preflight=preflight)
                    scores = score(
                        assessment,
                        min(1, preflight["eligible_estimate"] / 6),
                        1,
                        self.settings.weights,
                    )
                    scores["preflight"] = preflight
                    self.store.scores(topic.topic_id, scores)
                    if preflight["eligible_estimate"] < minimum:
                        topic.media_status = "insufficient_preflight"
                        self.defer(topic, "insufficient eligible media metadata; retry allowed")
                        continue
                    ready.append((topic, assessment, research, scores))
                except Exception as exc:
                    self.defer(topic, str(exc))
                finally:
                    self.checkpoint()

            def production_rank(item):
                candidate, assessment, evidence, scores = item
                depth = len(
                    {
                        c.text.casefold()
                        for c in evidence.claims
                        if c.verification_status == "Supported"
                    }
                )
                assets = scores["preflight"]
                availability, footage = media_signals(candidate.primary_subject, assets)
                values = (
                    min(depth / 4, 1),
                    availability,
                    assessment.short_form,
                    assessment.curiosity,
                    assessment.novelty,
                    footage,
                )
                return sum(
                    w * x for w, x in zip(self.settings.production_weights, values, strict=True)
                )

            ready.sort(key=production_rank, reverse=True)
            for topic, assessment, research, scores in ready:
                if (
                    self.full_runs >= self.settings.media_budget
                    or len(self.selected) >= self.settings.selected
                ):
                    self.defer(topic, "media or selection budget exhausted")
                    continue
                self.full_runs += 1
                try:
                    assets = await self.media.retrieve(topic, research.claims)
                    self.media_results.setdefault(topic.topic_id, {})["accepted_assets"] = len(
                        assets
                    )
                    detail = getattr(self.media, "last_report", None)
                    if isinstance(detail, dict):
                        self.media_results[topic.topic_id]["retrieval"] = detail
                    topic.media_status = (
                        "verified" if len(assets) >= minimum else "insufficient_verified_media"
                    )
                    self.transition(topic, "media_checked")
                    self.store.media(topic.topic_id, assets)
                    if len(assets) < minimum:
                        self.defer(topic, "insufficient distinct eligible relevant assets")
                        continue
                    scores = score(assessment, min(1, len(assets) / 6), 1, self.settings.weights)
                    self.store.scores(topic.topic_id, scores)
                    self.transition(topic, "selected")
                    package = dict(
                        schema_version=2,
                        review_draft=len(assets) < self.settings.min_assets,
                        editorial_assessment=assessment.model_dump(),
                        visual_subject=topic.primary_subject,
                        duration_target_seconds=60,
                        research_performance={
                            "sources": len(research.sources),
                            "claims": len(research.claims),
                        },
                        media_performance=self.media_results.get(topic.topic_id, {}),
                        topic=topic.model_dump(mode="json"),
                        verified_claims=[
                            c.model_dump()
                            for c in research.claims
                            if c.verification_status == "Supported"
                        ],
                        excluded_claims=[
                            c.model_dump()
                            for c in research.claims
                            if c.verification_status != "Supported"
                        ],
                        sources=[s.model_dump(exclude={"text", "links"}) for s in research.sources],
                        narrative_angle=topic.narrative_angle,
                        accepted_media=assets,
                        scoring=scores,
                        production_status="pending",
                    )
                    self.write(self.path / "topic_packages" / (topic.topic_id + ".json"), package)
                    with self.store.db.cursor() as cur:
                        cur.execute(
                            """UPDATE production_status SET payload=json_set(payload,'$.inventory',json(?))
                            WHERE topic_id=? AND status='pending'""",
                            (json.dumps(dict(verified_at=now(), package=package)), topic.topic_id),
                        )
                    self.selected.append(package)
                except Exception as exc:
                    self.defer(topic, str(exc))
                finally:
                    self.checkpoint()
            return self.path
        finally:
            self.checkpoint()
            self.log("Groq usage: " + json.dumps(self.llm.metrics()))
