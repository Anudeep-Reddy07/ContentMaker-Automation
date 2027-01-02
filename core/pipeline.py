"""Phase 1 pipeline orchestration.

Flow: deterministic queries -> concurrent provider search (budgeted) ->
license/eligibility gating -> bounded download and technical validation ->
duplicate detection -> local CLIP scoring -> mandatory gates and weighted
ranking -> JSON/HTML reports.

Design guarantees:

* one failing provider never fails the run
* visual inference failure is fatal (no metadata-only fallback)
* gates are never relaxed to hit a requested result count
"""

from __future__ import annotations

import asyncio
import re
import shutil
import sys
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import httpx

from core.config import Config
from core.exceptions import (
    DownloadError,
    MediaValidationError,
    ModelError,
    PipelineError,
    ProviderAuthError,
    ProviderError,
    ProviderRateLimited,
    UnsafeURLError,
)
from core.logging import configure_logging, get_logger
from core.schemas import (
    Decision,
    DownloadStatus,
    FrameAnalysis,
    LicenseStatus,
    MediaCandidate,
    MediaType,
    PerformanceMetrics,
    ProviderResult,
    ProviderStats,
    QueryPlan,
    RejectionReason,
    RunReport,
    SearchQuery,
    SubjectStatus,
    ValidationStatus,
)
from database.connection import Database
from database.repository import Repository
from discovery.query_builder import build_query_plan
from media.deduplicator import Deduplicator, normalize_url, phash_image
from media.downloader import SafeDownloader
from media.frame_extractor import extract_frames, sample_timestamps
from media.provenance import ProvenanceVerifier, apply_provenance
from media.segment_extractor import extract_http_segment
from media.validator import LongVideoError, validate_image, validate_video
from reporting.reports import candidate_thumbnail_b64, write_reports
from scrapers import build_providers
from vision.embeddings import EmbeddingEngine
from vision.model_manager import ClipModelManager
from vision.quality_scorer import assess_image
from vision.ranker import Ranker, VideoAggregate
from vision.semantic_scorer import PromptSet, SemanticScorer

logger = get_logger(__name__)


@dataclass
class PipelineOptions:
    topic: str
    category: str | None = None
    subject: str | None = None
    context: str | None = None
    excluded: list[str] = field(default_factory=list)
    max_results: int | None = None
    media_type: str = "both"
    scene: str | None = None
    run_id: str | None = None
    offline: bool = False
    #: Compare against API-only retrieval by skipping approved-site discovery.
    disable_web_discovery: bool = False


def _slug(text: str, limit: int = 40) -> str:
    cleaned = "".join(ch if ch.isalnum() else "-" for ch in text.lower())
    while "--" in cleaned:
        cleaned = cleaned.replace("--", "-")
    return cleaned.strip("-")[:limit] or "topic"


def _now() -> datetime:
    return datetime.now(UTC)


def localized_motion(previous, current):
    """Localized pixel changes missed by a global hash on a stationary background."""
    import cv2
    import numpy as np

    def gray(path):
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        return (
            None if image is None else cv2.resize(image, (320, 180), interpolation=cv2.INTER_AREA)
        )

    a, b = gray(previous), gray(current)
    if a is None or b is None:
        return False
    median, p90, p99 = np.percentile(cv2.absdiff(a, b), [50, 90, 99])
    return median < 5 and p99 > max(24, 3 * p90)


def score_setting(engine, scoring, term, frames, embeddings):
    plan = QueryPlan(
        topic=term,
        subject=term,
        positive_prompts=[f"a photo of a {term} landscape", f"a video of {term} scenery"],
        negative_prompts=["a person indoors", "a product advertisement", "a text screen"],
    )
    scorer = SemanticScorer(scoring, PromptSet.build(engine, plan))
    rows = []
    for frame, embedding in zip(frames, embeddings, strict=True):
        score = scorer.assess(embedding, identity_sensitive=True)
        rows.append(
            frame.model_copy(
                update=dict(
                    semantic_score=score.semantic_score,
                    subject_score=score.subject_score,
                    clip_similarity=score.clip_topic_similarity,
                    subject_similarity=score.clip_subject_similarity,
                    negative_similarity=score.clip_negative_similarity,
                )
            )
        )
    return rows


def setting_for(context, candidate):
    """A shared environment is eligible for its own visual test, never for subject identity."""
    label = " ".join(
        [candidate.title or "", (candidate.source_page_url or "").split("?")[0].replace("-", " ")]
    )
    for term in (
        "coastal",
        "wetland",
        "farmland",
        "forest",
        "glacier",
        "desert",
        "ocean",
        "reef",
        "river",
        "mountain",
        "grassland",
        "arctic",
        "rainforest",
        "volcano",
        "underwater",
    ):
        if all(re.search(rf"\b{term}s?\b", text, re.I) for text in (context or "", label)):
            return term
    return None


def continuous_window(samples, ranker, identity_sensitive):
    """Only rescue contiguous interior intervals meeting the original visual gates."""
    gates = ranker.gates
    required = gates.identity_sensitive_subject_min if identity_sensitive else gates.subject_min
    options = []
    for i in range(len(samples) - 2):
        for end in range(i + 3, len(samples) + 1):
            group = samples[i:end]
            if any(
                f.semantic_score < gates.video.frame_semantic_min
                or f.subject_score < required
                or f.quality_score < gates.quality_min
                or (
                    f.negative_similarity is not None
                    and f.subject_similarity is not None
                    and f.subject_similarity - f.negative_similarity < gates.subject_margin_min
                )
                for f in group
            ):
                continue
            unique = [f for f in group if f.is_duplicate_of is None]
            if len(unique) < 3:
                continue
            a = ranker.aggregate_video(unique)
            if a.semantic_score >= gates.semantic_relevance_min and a.subject_score >= required:
                options.append(group)
    return max(options, key=lambda g: g[-1].timestamp_s - g[0].timestamp_s, default=[])


def reserve_footage(ranked, limit):
    """Only reorder already approved, distinct assets. Retain a strong still."""
    if limit < 2:
        return ranked
    clips = [
        a
        for a in ranked
        if a.media_type == MediaType.VIDEO and sum(f.is_duplicate_of is None for f in a.frames) >= 3
    ][: min(limit - 1, (2 * limit) // 3)]
    ids = {a.candidate_id for a in clips}
    return (
        sorted(
            [*clips, *[a for a in ranked if a.candidate_id not in ids][: limit - len(clips)]],
            key=lambda a: ranked.index(a),
        )
        + [a for a in ranked if a.candidate_id not in ids][limit - len(clips) :]
    )


def visual_queries(subject: str, context: str) -> list[str]:
    """Short search terms only. A keyword match is never evidence of an action."""
    excluded = set(subject.casefold().split()) | set(
        [
            "their",
            "these",
            "those",
            "there",
            "being",
            "found",
            "about",
            "often",
            "usually",
            "sometimes",
            "other",
            "some",
            "which",
            "while",
            "where",
            "because",
            "using",
            "under",
            "through",
            "during",
            "produce",
        ]
    )
    terms = list(
        dict.fromkeys(
            w for w in re.findall(r"[^\W\d_]{5,}", context.casefold()) if w not in excluded
        )
    )
    terms.sort(key=lambda word: not word.endswith(("ing", "tion", "flight", "ment")))
    return [subject, *(f"{subject} {word}" for word in terms[:2])]


class Phase1Pipeline:
    def __init__(
        self,
        config: Config,
        options: PipelineOptions,
        *,
        repository: Repository | None = None,
        http_client: httpx.AsyncClient | None = None,
        engine: EmbeddingEngine | None = None,
        providers: dict | None = None,
    ) -> None:
        self.config = config
        self.options = options
        self.settings = config.settings
        self.limits = config.settings.limits
        self.run_id = options.run_id or (
            f"{_now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:4]}-{_slug(options.topic)}"
        )
        self.run_dir = config.output_dir / self.run_id
        self.accepted_dir = self.run_dir / "accepted"
        self.temp_dir = self.run_dir / "_tmp"

        self.repository = repository
        self._owns_db = repository is None
        self._client = http_client
        self._owns_client = http_client is None
        self._engine = engine
        self._injected_providers = providers
        self._manager = ClipModelManager(self.settings, model_dir=config.model_dir)
        self._ranker = Ranker(config.scoring)
        self._downloader: SafeDownloader | None = None
        self._providers: dict = {}
        self._plan: QueryPlan | None = None
        self._scorer: SemanticScorer | None = None
        self._prompt_set: PromptSet | None = None

        self._accepted: list[MediaCandidate] = []
        self._uncertain: list[MediaCandidate] = []
        self._rejected: list[MediaCandidate] = []
        self._analyzed: list[MediaCandidate] = []
        self._used_preview: set[str] = set()
        self._provider_stats: list[ProviderStats] = []
        self._warnings: list[str] = []
        self._seen_urls: set[str] = set()
        self._empty_searches: set[tuple] = set()
        self._timed_out: set[str] = set()
        self._seen_ids: set[str] = set()
        self._max_results = options.max_results or self.limits.max_final_results
        self._stages: dict[str, float] = {}
        self._performance = PerformanceMetrics(cpu_count=_cpu_count())
        self._download_bytes = 0
        self._peak_disk_mb = 0.0
        self._model_init_seconds: float | None = None
        self._report: RunReport | None = None
        self._download_count = 0
        self._discovery_totals: dict[str, Counter] = {}
        self._provenance_verifier: ProvenanceVerifier | None = None

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------
    async def run(self) -> tuple[RunReport, Path]:
        started = time.perf_counter()
        self._performance.started_at = _now()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.accepted_dir.mkdir(parents=True, exist_ok=True)
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        configure_logging(
            self.settings.app.log_level,
            self.run_dir / "execution.log",
            secrets=_provider_secrets(self.config),
            force=True,
        )
        logger.info("starting Phase 1 run %s for topic %r", self.run_id, self.options.topic)

        if self._owns_client:
            self._client = httpx.AsyncClient(
                follow_redirects=True,
                headers={"User-Agent": self.settings.app.user_agent},
                limits=httpx.Limits(max_connections=self.limits.max_concurrent_requests * 2),
            )
        self._downloader = SafeDownloader(
            self.settings, client=self._client, temp_dir=self.temp_dir
        )

        timeout_s = self.limits.pipeline_timeout_minutes * 60
        try:
            async with asyncio.timeout(timeout_s):
                await self._run_pipeline(started)
                if self._report is None:
                    raise PipelineError("pipeline finished without producing a report")
                return self._report, self.run_dir
        except TimeoutError as exc:
            self._warnings.append(
                f"pipeline exceeded the configured timeout of {self.limits.pipeline_timeout_minutes} min"
            )
            if self.repository is not None:
                self.repository.finish_run(self.run_id, status="timeout")
            raise PipelineError(
                f"pipeline exceeded {self.limits.pipeline_timeout_minutes} minutes"
            ) from exc
        except ModelError as exc:
            logger.error("model unavailable: %s (%s)", exc.message, exc.detail or "")
            if self.repository is not None:
                self.repository.finish_run(self.run_id, status="model_error")
            raise
        except Exception as exc:
            logger.exception("pipeline failed: %s", exc)
            if self.repository is not None:
                self.repository.finish_run(self.run_id, status="failed")
            raise
        finally:
            await self._cleanup()

    async def _run_pipeline(self, started: float) -> None:
        """Body of the run, executed under an overall timeout."""
        if self._owns_db:
            db = Database(self.config.database_path)
            self.repository = Repository(db)

        self._plan = build_query_plan(
            topic=self.options.topic,
            vocabulary=self.config.vocabulary,
            category=self.options.category,
            subject=self.options.subject,
            context=self.options.context,
            excluded=self.options.excluded,
            scene=self.options.scene,
            max_queries=self.settings.discovery.max_queries,
        )
        if self._plan.ambiguity:
            self._warnings.append(self._plan.ambiguity)
            logger.warning("topic ambiguity: %s", self._plan.ambiguity)
        logger.info(
            "query plan: subject=%r queries=%s",
            self._plan.subject,
            self._plan.query_texts,
        )

        if self.settings.provenance.enabled and self._plan.provenance_sensitive:
            self._provenance_verifier = ProvenanceVerifier(
                self._plan,
                self.settings.provenance,
                confusables=self._plan.confusables,
            )
            logger.info(
                "provenance gate active: identity=%s contextual=%s conflicts=%s",
                self._provenance_verifier.strong_terms,
                sorted(self._provenance_verifier.contextual_terms),
                sorted(self._provenance_verifier.conflict_terms),
            )

        self._init_repository()

        await self._setup_vision()

        stage = time.perf_counter()
        providers = (
            self._injected_providers
            if self._injected_providers is not None
            else build_providers(self.settings, self._client, self.config)
        )
        if self.options.disable_web_discovery:
            skipped_web = sorted(name for name in providers if name.startswith("web:"))
            providers = {
                name: provider
                for name, provider in providers.items()
                if not name.startswith("web:")
            }
            if skipped_web:
                self._warnings.append(
                    "web discovery disabled for this run (API-only comparison): "
                    + ", ".join(skipped_web)
                )
        if not providers:
            self._warnings.append(
                "No media providers were available (all disabled or missing credentials)."
            )
        self._providers = providers
        self._record_skipped_providers()
        self._stages["provider_init"] = round(time.perf_counter() - stage, 3)

        await self._discover_and_analyze(self._plan.queries, round_index=0)

        refinement_round = 0
        while (
            len(self._accepted)
            < min(self.settings.discovery.min_relevant_results, self._max_results)
            and refinement_round < self.settings.discovery.max_refinement_rounds
        ):
            extra_queries = self._plan.next_refinement(refinement_round)
            refinement_round += 1
            if not extra_queries:
                break
            logger.info(
                "only %d accepted; refining search (round %d): %s",
                len(self._accepted),
                refinement_round,
                [q.text for q in extra_queries],
            )
            await self._discover_and_analyze(extra_queries, round_index=refinement_round)

        await self._finalize_accepted()

        report = self._build_report()
        report.performance.total_seconds = round(time.perf_counter() - started, 2)
        report.performance.finished_at = _now()
        report.performance.peak_rss_mb = _peak_rss_mb()
        report.performance.peak_disk_mb = round(max(self._peak_disk_mb, _disk_mb(self.run_dir)), 1)
        report.performance.stages = dict(self._stages)
        report.performance.model_id = self.settings.vision.model_id
        report.performance.model_revision = self.settings.vision.revision
        report.performance.model_init_seconds = self._model_init_seconds
        report.performance.download_bytes = self._download_bytes
        report.performance.cpu_count = _cpu_count()
        report.performance.scoring_config_hash = self.config.scoring_hash()

        paths = write_reports(self.run_dir, report)
        self._finish_repository(report, paths["report_json"])
        self._report = report
        logger.info(
            "run complete: accepted=%d uncertain=%d rejected=%d in %.1fs",
            len(report.accepted),
            len(report.uncertain),
            len(report.rejected),
            report.performance.total_seconds,
        )

    async def _cleanup(self) -> None:
        if self.settings.app.cleanup_temp:
            shutil.rmtree(self.temp_dir, ignore_errors=True)
        if self._downloader is not None:
            await self._downloader.aclose()
        if self._owns_client and self._client is not None:
            await self._client.aclose()
        if self._owns_db and self.repository is not None:
            self.repository.db.close()

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------
    def _init_repository(self) -> None:
        if self.repository is None:
            return
        self.repository.create_run(
            self.run_id,
            self.options.topic,
            category=self.options.category,
            config_hash=self.config.config_hash(),
            scoring_hash=self.config.scoring_hash(),
            model_id=self.settings.vision.model_id,
            model_revision=self.settings.vision.revision,
        )
        self.repository.save_query_plan(self.run_id, self._plan)  # type: ignore[arg-type]

    async def _setup_vision(self) -> None:
        if not self.settings.vision.enabled:
            raise ModelError("vision.enabled is false; Phase 1 requires local CLIP scoring")
        started = time.perf_counter()
        if self._engine is None:
            try:
                await asyncio.to_thread(
                    self._manager.ensure_files, download=not self.options.offline
                )
            except ModelError as exc:
                logger.error("model setup failed: %s (%s)", exc.message, exc.detail or "")
                raise
            self._engine = EmbeddingEngine(self.settings, self._manager, repository=self.repository)
        self._model_init_seconds = round(time.perf_counter() - started, 3)
        self._stages["model_setup"] = self._model_init_seconds

        prompts_started = time.perf_counter()
        self._prompt_set = PromptSet.build(self._engine, self._plan)  # type: ignore[arg-type]
        self._scorer = SemanticScorer(self.config.scoring, self._prompt_set)
        self._stages["prompt_embedding"] = round(time.perf_counter() - prompts_started, 3)
        logger.info(
            "prompt set: %s (text embeddings computed once per run)",
            self._prompt_set.prompt_stats,
        )

    def _media_filter(self) -> MediaType | None:
        value = (self.options.media_type or "both").lower()
        if value == "image":
            return MediaType.IMAGE
        if value == "video":
            return MediaType.VIDEO
        return None

    # ------------------------------------------------------------------
    # Discovery
    # ------------------------------------------------------------------
    def _allocate_budgets(self, providers: dict) -> dict[str, int]:
        total = self.limits.max_search_candidates
        weights = {name: max(0.05, self.config.provider_weight(name)) for name in providers}
        weight_sum = sum(weights.values()) or 1.0
        budgets = {
            name: max(3, round(total * weight / weight_sum)) for name, weight in weights.items()
        }
        # Trim or grow to match the total budget exactly (grow highest weights first).
        order = sorted(budgets, key=lambda n: weights[n], reverse=True)
        difference = total - sum(budgets.values())
        index = 0
        while difference != 0 and order:
            name = order[index % len(order)]
            if difference > 0:
                budgets[name] += 1
                difference -= 1
            elif budgets[name] > 3:
                budgets[name] -= 1
                difference += 1
            index += 1
            if index > total * 4:
                break
        return budgets

    async def _search_provider(
        self,
        name: str,
        provider,
        queries: list[SearchQuery],
        budget: int,
    ) -> ProviderResult:
        stats = ProviderStats(provider=name, budget=budget)
        started = time.perf_counter()
        collected: list[MediaCandidate] = []
        seen: set[str] = set()
        errors: list[str] = []
        empty_streak = 0
        page_size = max(1, min(self.settings.discovery.page_size, budget))
        query_limit = getattr(provider, "max_queries", None) or len(queries)

        # Refinement and fallback share a topic's discovery window. A stalled
        # catalogue must not consume a full network timeout on every synonym.
        production = "/media/" in (self.options.run_id or "")
        timeout = self.settings.discovery.provider_timeout_s
        if production:
            timeout = min(timeout, 12)
        if name in self._timed_out:
            stats.status = "skipped"
            stats.note = "earlier search timed out for this topic"
            return ProviderResult(provider=name, candidates=[], stats=stats)

        texts = [q.text for q in queries]
        if (
            name in {"pexels", "unsplash", "pixabay"}
            and self.options.context
            and self.options.subject
        ):
            texts = list(
                dict.fromkeys(visual_queries(self.options.subject, self.options.context) + texts)
            )
            if len(texts) > 1 and query_limit > 1 and budget >= 4:
                page_size = min(page_size, (budget + 1) // 2)
        for text in texts[:query_limit]:
            cache_key = (name, text.casefold(), self._media_filter())
            if cache_key in self._empty_searches:
                continue
            if len(collected) >= budget:
                break
            remaining = budget - len(collected)
            stats.queries_sent += 1
            try:
                found = await asyncio.wait_for(
                    provider.search(
                        text,
                        limit=max(1, min(page_size, remaining)),
                        media_type=self._media_filter(),
                    ),
                    timeout=timeout,
                )
            except TimeoutError:
                stats.timeouts += 1
                errors.append(f"timeout for query {text!r}")
                if production:
                    self._timed_out.add(name)
                    break
                continue
            except ProviderRateLimited as exc:
                stats.rate_limited_hits += 1
                errors.append(f"rate limited on query {text!r}")
                logger.warning("%s: rate limited (%s)", name, exc.message)
                break
            except ProviderAuthError as exc:
                errors.append(f"auth/access error: {exc.message}")
                logger.warning("%s: %s", name, exc.message)
                break
            except ProviderError as exc:
                errors.append(f"{exc.message} for query {text!r}")
                logger.warning("%s: %s", name, exc.message)
                continue
            except Exception as exc:
                errors.append(f"{type(exc).__name__}: {exc}")
                logger.warning("%s: unexpected error for query %r: %s", name, text, exc)
                continue

            if not found:
                self._empty_searches.add(cache_key)
            stats.raw_items += len(found)
            empty_streak = 0 if found else empty_streak + 1
            for candidate in found:
                if candidate.candidate_id in seen:
                    continue
                seen.add(candidate.candidate_id)
                collected.append(candidate)
            # Three empty queries in a row with nothing collected means the
            # provider has no material for this topic; trying every remaining
            # query only burns the run's time budget.
            if empty_streak >= 3 and not collected:
                break

        elapsed = time.perf_counter() - started
        stats.normalized_items = len(collected)
        stats.elapsed_s = round(elapsed, 3)
        stats.errors = errors[:8]
        if not collected and errors:
            stats.status = "failed"
        elif errors:
            stats.status = "degraded"
        else:
            stats.status = "ok"
        return ProviderResult(provider=name, candidates=collected, stats=stats)

    def _record_skipped_providers(self) -> None:
        for name, cfg in self.config.providers.providers.items():
            if name in self._providers:
                continue
            if not cfg.enabled:
                self._provider_stats.append(
                    ProviderStats(provider=name, enabled=False, status="skipped", note="disabled")
                )
            elif cfg.requires_key and not cfg.api_key:
                self._provider_stats.append(
                    ProviderStats(
                        provider=name,
                        enabled=False,
                        status="skipped",
                        note=f"missing {cfg.key_env or 'API key'}",
                    )
                )

    async def _discover(self, queries: list[SearchQuery]) -> list[MediaCandidate]:
        started = time.perf_counter()
        budgets = self._allocate_budgets(self._providers)
        results = await asyncio.gather(
            *(
                self._search_provider(name, provider, queries, budgets[name])
                for name, provider in self._providers.items()
            )
        )
        self._stages[f"search_{len(self._stages)}"] = round(time.perf_counter() - started, 3)

        # Round-robin so no provider dominates the pool purely by volume.
        queues = {result.provider: list(result.candidates) for result in results}
        if self.options.run_id and "/media/" in self.options.run_id:
            # Preserve each provider's relevance order outside a small neighbourhood.
            # A 1920px-tall portrait keeps much more detail than a 720px-tall landscape.
            for name, queue in queues.items():

                def crop_cost(item):
                    index, asset = item
                    detail = min(1, (asset.width or 0) / 1080, (asset.height or 0) / 1920)
                    return index - 3 * detail

                queues[name] = [a for _, a in sorted(enumerate(queue), key=crop_cost)]
        order = [result.provider for result in results]
        interleaved: list[MediaCandidate] = []
        while any(queues.values()):
            for name in order:
                if queues[name]:
                    interleaved.append(queues[name].pop(0))

        for result in results:
            self._merge_provider_stats(result.stats)
        return interleaved

    def _merge_provider_stats(self, stats: ProviderStats) -> None:
        for existing in self._provider_stats:
            if existing.provider == stats.provider:
                existing.queries_sent += stats.queries_sent
                existing.raw_items += stats.raw_items
                existing.normalized_items += stats.normalized_items
                existing.budget = max(existing.budget, stats.budget)
                existing.elapsed_s = round(existing.elapsed_s + stats.elapsed_s, 3)
                existing.rate_limited_hits += stats.rate_limited_hits
                existing.timeouts += stats.timeouts
                existing.errors = list(dict.fromkeys(existing.errors + stats.errors))[:8]
                if (existing.status == "failed" and stats.status == "ok") or (
                    existing.status in ("ok", "degraded") and stats.status == "failed"
                ):
                    existing.status = "degraded"
                return
        self._provider_stats.append(stats)

    # ------------------------------------------------------------------
    # Eligibility filtering
    # ------------------------------------------------------------------
    def _prepare_candidates(
        self, candidates: list[MediaCandidate]
    ) -> tuple[list[MediaCandidate], Counter]:
        counters: Counter = Counter()
        eligible: list[MediaCandidate] = []
        type_caps = {
            MediaType.IMAGE: self.limits.max_image_candidates,
            MediaType.VIDEO: self.limits.max_video_candidates,
        }
        counts: Counter = Counter()

        for candidate in candidates:
            counters["discovered"] += 1
            self._discovery_totals.setdefault(candidate.discovery_method.value, Counter())[
                "discovered"
            ] += 1
            if candidate.candidate_id in self._seen_ids:
                counters["duplicate_candidate_id"] += 1
                continue
            self._seen_ids.add(candidate.candidate_id)

            url_key = normalize_url(candidate.media_url)
            if url_key in self._seen_urls:
                counters["duplicate_url"] += 1
                continue
            self._seen_urls.add(url_key)

            if self._is_excluded(candidate):
                candidate.add_rejection(
                    RejectionReason.EXCLUDED_SUBJECT, "matches an excluded subject"
                )
                candidate.decision = Decision.REJECTED
                self._rejected.append(candidate)
                counters["excluded"] += 1
                continue

            if candidate.license_status != LicenseStatus.VERIFIED:
                candidate.decision = Decision.REJECTED
                if not candidate.rejection_reasons:
                    candidate.add_rejection(
                        RejectionReason.LICENSE_UNKNOWN, "license could not be verified"
                    )
                self._rejected.append(candidate)
                counters["license_rejected"] += 1
                continue

            too_small = (
                candidate.media_type == MediaType.IMAGE
                and candidate.width is not None
                and candidate.height is not None
                and (
                    candidate.width < self.settings.download.min_image_width
                    or candidate.height < self.settings.download.min_image_height
                )
            )
            if too_small:
                candidate.add_rejection(
                    RejectionReason.RESOLUTION_TOO_LOW,
                    f"provider metadata reports {candidate.width}x{candidate.height}",
                )
                candidate.decision = Decision.REJECTED
                self._rejected.append(candidate)
                counters["resolution_rejected"] += 1
                continue

            if counts[candidate.media_type] >= type_caps[candidate.media_type]:
                counters["budget_excluded"] += 1
                continue
            if len(eligible) >= self.limits.max_preview_downloads - self._download_count:
                counters["preview_budget_excluded"] += 1
                continue
            counts[candidate.media_type] += 1
            self._discovery_totals.setdefault(candidate.discovery_method.value, Counter())[
                "eligible"
            ] += 1
            eligible.append(candidate)

        counters["eligible"] = len(eligible)
        if counters["budget_excluded"]:
            self._warnings.append(
                f"{counters['budget_excluded']} candidates were dropped by the candidate budget "
                "(raise limits.max_image_candidates / max_video_candidates to evaluate more)."
            )
        if counters["preview_budget_excluded"]:
            self._warnings.append(
                f"{counters['preview_budget_excluded']} candidates were dropped by "
                "limits.max_preview_downloads."
            )
        return eligible, counters

    def _is_excluded(self, candidate: MediaCandidate) -> bool:
        if not self._plan or not self._plan.excluded_subjects:
            return False
        haystack = " ".join(
            filter(
                None,
                [
                    candidate.title,
                    candidate.description,
                    " ".join(candidate.tags),
                    candidate.search_query,
                ],
            )
        ).lower()
        return any(term.lower() in haystack for term in self._plan.excluded_subjects)

    # ------------------------------------------------------------------
    # Download + validation + scoring
    # ------------------------------------------------------------------
    async def _discover_and_analyze(self, queries: list[SearchQuery], *, round_index: int) -> None:
        candidates = await self._discover(queries)
        eligible, counters = self._prepare_candidates(candidates)
        for provider_name, count in Counter(c.provider for c in eligible).items():
            for stats in self._provider_stats:
                if stats.provider == provider_name:
                    stats.candidates_kept += count
        logger.info(
            "round %d: %d discovered, %d eligible after license/budget gates %s",
            round_index + 1,
            counters["discovered"],
            len(eligible),
            {k: v for k, v in counters.items() if k != "discovered"},
        )
        if not eligible:
            return
        await self._download_and_validate(eligible)
        await self._score(eligible)
        self._resolve_duplicates_after_scoring(eligible)
        self._apply_gates(eligible)

    async def _download_and_validate(self, candidates: list[MediaCandidate]) -> None:
        started = time.perf_counter()
        semaphore = asyncio.Semaphore(self.limits.max_concurrent_requests)

        async def worker(candidate: MediaCandidate) -> None:
            async with semaphore:
                try:
                    await self._download_one(candidate)
                except Exception as exc:
                    logger.debug("download worker error for %s: %s", candidate.candidate_id, exc)

        await asyncio.gather(*(worker(candidate) for candidate in candidates))
        self._download_count += len(candidates)
        self._stages[f"download_{len(self._stages)}"] = round(time.perf_counter() - started, 3)
        self._peak_disk_mb = max(self._peak_disk_mb, _disk_mb(self.temp_dir))

    def _segment_allowed(self, duration: float | None) -> bool:
        download = self.settings.download
        return bool(
            duration
            and download.video_segment_seconds > 0
            and duration > download.max_video_duration_s
            and duration <= download.max_video_source_duration_s
        )

    async def _download_segment(
        self, candidate: MediaCandidate, source_duration: float | None
    ) -> bool:
        """Replace a full download with a bounded segment; return success."""
        assert self._downloader is not None
        download = self.settings.download
        duration = source_duration or candidate.duration or 0.0
        if not self._segment_allowed(duration):
            return False
        start = max(0.0, duration * download.video_segment_start_ratio)
        max_bytes = self.limits.max_video_size_mb * 1024 * 1024
        try:
            segment = await extract_http_segment(
                self._downloader,
                candidate.media_url,
                out_dir=self.temp_dir,
                start_s=start,
                duration_s=download.video_segment_seconds,
                max_bytes=max_bytes,
            )
        except UnsafeURLError as exc:
            candidate.download_status = DownloadStatus.FAILED
            candidate.validation_status = ValidationStatus.INVALID
            candidate.add_rejection(RejectionReason.UNSAFE_URL, exc.message)
            return True
        except (DownloadError, MediaValidationError) as exc:
            candidate.download_status = DownloadStatus.FAILED
            candidate.validation_status = ValidationStatus.INVALID
            candidate.add_rejection(
                RejectionReason.DURATION_OUT_OF_RANGE,
                f"bounded segment extraction failed: {exc}",
            )
            return True

        candidate.download_status = DownloadStatus.DOWNLOADED
        candidate.local_path = str(segment.path)
        candidate.content_sha256 = segment.sha256
        candidate.file_size = segment.size_bytes
        candidate.mime_type = segment.mime_type
        candidate.original_duration = round(duration, 3)
        candidate.analysis_window_start_s = segment.start_s
        self._download_bytes += segment.size_bytes
        self._used_preview.add(candidate.candidate_id)
        try:
            info = validate_video(segment.path, self.settings)
        except MediaValidationError as exc:
            candidate.validation_status = ValidationStatus.INVALID
            candidate.add_rejection(_validation_reason(exc), str(exc)[:200])
            Path(segment.path).unlink(missing_ok=True)
            candidate.local_path = None
            return True
        candidate.width = info.width
        candidate.height = info.height
        candidate.duration = info.duration
        candidate.analysis_window_seconds = round(info.duration, 3)
        candidate.validation_status = ValidationStatus.VALID
        return True

    async def _download_one(self, candidate: MediaCandidate) -> None:
        assert self._downloader is not None
        is_video = candidate.media_type == MediaType.VIDEO
        if (
            is_video
            and self._segment_allowed(candidate.duration)
            and await self._download_segment(candidate, candidate.duration)
        ):
            return
        prefer = (
            self.settings.download.prefer_preview
            and not is_video
            and candidate.preview_url
            and candidate.preview_url != candidate.media_url
        )
        url = candidate.preview_url if prefer else candidate.media_url
        max_bytes = (
            (self.limits.max_video_size_mb if is_video else self.limits.max_image_size_mb)
            * 1024
            * 1024
        )
        try:
            if candidate.provider == "unsplash":
                from scrapers.unsplash import register_download

                await register_download(
                    self._client, candidate, self.config.providers.providers["unsplash"].api_key
                )
            try:
                result = await self._downloader.download(
                    url or candidate.media_url,
                    media_type=candidate.media_type,
                    max_bytes=max_bytes,
                )
            except DownloadError as exc:
                # Only a Content-Length rejection happens before a body is
                # downloaded. Never repeat a partial or failed transfer here.
                if not (
                    is_video
                    and candidate.provider == "pexels"
                    and candidate.smaller_mp4
                    and exc.message.startswith("declared size ")
                ):
                    raise
                result = await self._downloader.download(
                    candidate.smaller_mp4, media_type=candidate.media_type, max_bytes=max_bytes
                )
                candidate.media_url = candidate.smaller_mp4
                candidate.smaller_mp4 = None
        except UnsafeURLError as exc:
            candidate.download_status = DownloadStatus.FAILED
            candidate.validation_status = ValidationStatus.INVALID
            candidate.add_rejection(RejectionReason.UNSAFE_URL, exc.message)
            return
        except DownloadError as exc:
            candidate.download_status = DownloadStatus.FAILED
            candidate.validation_status = ValidationStatus.INVALID
            candidate.add_rejection(_download_reason(exc), exc.message)
            return
        except Exception as exc:
            candidate.download_status = DownloadStatus.FAILED
            candidate.validation_status = ValidationStatus.INVALID
            candidate.add_rejection(RejectionReason.DOWNLOAD_FAILED, str(exc)[:200])
            return

        candidate.download_status = DownloadStatus.DOWNLOADED
        candidate.local_path = str(result.path)
        candidate.content_sha256 = result.sha256
        candidate.file_size = result.size_bytes
        candidate.mime_type = result.mime_type
        self._download_bytes += result.size_bytes
        if prefer:
            self._used_preview.add(candidate.candidate_id)

        try:
            if is_video:
                try:
                    info = validate_video(result.path, self.settings)
                except LongVideoError as exc:
                    Path(result.path).unlink(missing_ok=True)
                    candidate.local_path = None
                    candidate.download_status = DownloadStatus.PENDING
                    if await self._download_segment(candidate, exc.duration):
                        return
                    raise
                candidate.width = info.width
                candidate.height = info.height
                candidate.duration = info.duration
            else:
                info = validate_image(result.path, self.settings)
                candidate.width = info.width
                candidate.height = info.height
            candidate.validation_status = ValidationStatus.VALID
        except MediaValidationError as exc:
            candidate.validation_status = ValidationStatus.INVALID
            candidate.add_rejection(_validation_reason(exc), str(exc)[:200])
            Path(result.path).unlink(missing_ok=True)
            candidate.local_path = None

    async def _score(self, candidates: list[MediaCandidate]) -> None:
        valid = [c for c in candidates if c.validation_status == ValidationStatus.VALID]
        if not valid:
            return
        started = time.perf_counter()
        images = [c for c in valid if c.media_type == MediaType.IMAGE]
        videos = [c for c in valid if c.media_type == MediaType.VIDEO]

        if images:
            await self._score_images(images)
        if videos:
            await asyncio.to_thread(self._score_videos, videos)

        self._stages[f"inference_{len(self._stages)}"] = round(time.perf_counter() - started, 3)
        self._performance.inference_seconds = round(
            (self._performance.inference_seconds or 0.0) + (time.perf_counter() - started), 3
        )
        for candidate in valid:
            if candidate.thumbnail_b64 is None and candidate.local_path:
                candidate.thumbnail_b64 = candidate_thumbnail_b64(candidate.local_path)
        self._analyzed.extend(valid)

    async def _score_images(self, candidates: list[MediaCandidate]) -> None:
        assert self._engine is not None and self._scorer is not None
        items = [(Path(c.local_path), c.content_sha256 or c.candidate_id) for c in candidates]  # type: ignore[arg-type]
        try:
            embeddings = await asyncio.to_thread(self._engine.encode_images, items)
        except ModelError:
            raise
        except Exception as exc:
            raise ModelError(f"image scoring failed: {exc}") from exc

        for candidate, embedding in zip(candidates, embeddings, strict=False):
            try:
                assessment = self._scorer.assess(
                    embedding, identity_sensitive=bool(self._plan and self._plan.identity_sensitive)
                )
                quality = assess_image(Path(candidate.local_path))  # type: ignore[arg-type]
            except (MediaValidationError, ValueError) as exc:
                candidate.validation_status = ValidationStatus.INVALID
                candidate.add_rejection(RejectionReason.CORRUPTED_MEDIA, str(exc)[:200])
                continue
            self._apply_assessment(
                candidate, assessment, quality.quality_score, quality.composition_score
            )
            candidate.scores.components.update(quality.components)
            candidate.phash = phash_image(Path(candidate.local_path))  # type: ignore[arg-type]
            self._performance.images_analyzed += 1

    def _score_videos(self, candidates: list[MediaCandidate]) -> None:
        assert self._engine is not None and self._scorer is not None
        frames_per_video = self.limits.max_frames_per_video
        for candidate in candidates:
            path = Path(candidate.local_path)  # type: ignore[arg-type]
            duration = candidate.duration or 0.0
            timestamps = sample_timestamps(duration, frames_per_video)
            windows = []
            if (
                duration >= 30
                and frames_per_video >= 4
                and self.options.run_id
                and "/media/" in self.options.run_id
            ):
                windows = [duration * 0.1, duration * 0.55]
                timestamps = [
                    round(start + t, 3)
                    for start in windows
                    for t in sample_timestamps(12, frames_per_video)
                ]
            frame_dir = self.temp_dir / f"frames-{candidate.candidate_id}"
            extracted = extract_frames(
                path,
                timestamps,
                frame_dir,
                threads=max(1, min(2, (self._performance.cpu_count or 2))),
            )
            if not extracted:
                candidate.validation_status = ValidationStatus.INVALID
                candidate.add_rejection(
                    RejectionReason.CORRUPTED_MEDIA, "no frames could be extracted"
                )
                continue

            items = [
                (frame.path, f"{candidate.content_sha256}-{frame.timestamp_s}")
                for frame in extracted
            ]
            try:
                embeddings = self._engine.encode_images(items)
            except ModelError:
                raise

            identity_sensitive = bool(self._plan and self._plan.identity_sensitive)
            seen_hashes: list[tuple[str, float]] = []
            frame_analyses: list[FrameAnalysis] = []
            previous_path = None
            for frame, embedding in zip(extracted, embeddings, strict=False):
                try:
                    assessment = self._scorer.assess(
                        embedding, identity_sensitive=identity_sensitive
                    )
                    quality = assess_image(frame.path)
                except (MediaValidationError, ValueError) as exc:
                    logger.debug("frame scoring failed for %s: %s", candidate.candidate_id, exc)
                    continue
                if (
                    windows
                    and frame.timestamp_s >= windows[1]
                    and seen_hashes
                    and seen_hashes[-1][1] < windows[1]
                ):
                    seen_hashes.clear()
                frame_hash = phash_image(frame.path)
                duplicate_of = None
                if frame_hash:
                    for existing_hash, existing_ts in seen_hashes:
                        from media.deduplicator import phash_distance

                        try:
                            if (
                                phash_distance(frame_hash, existing_hash)
                                <= self.settings.validation.video_frame_phash_distance
                            ):
                                duplicate_of = existing_ts
                                break
                        except ValueError:
                            continue
                    seen_hashes.append((frame_hash, frame.timestamp_s))
                if (
                    duplicate_of is not None
                    and previous_path
                    and localized_motion(previous_path, frame.path)
                ):
                    duplicate_of = None
                previous_path = frame.path
                frame_analyses.append(
                    FrameAnalysis(
                        timestamp_s=frame.timestamp_s,
                        semantic_score=assessment.semantic_score,
                        subject_score=assessment.subject_score,
                        quality_score=quality.quality_score,
                        composition_score=quality.composition_score,
                        clip_similarity=assessment.clip_topic_similarity,
                        subject_similarity=assessment.clip_subject_similarity,
                        negative_similarity=assessment.clip_negative_similarity,
                        phash=frame_hash,
                        is_duplicate_of=duplicate_of,
                        thumbnail_b64=candidate_thumbnail_b64(frame.path, max_edge=240),
                    )
                )

            if not frame_analyses:
                candidate.validation_status = ValidationStatus.INVALID
                candidate.add_rejection(
                    RejectionReason.CORRUPTED_MEDIA, "no frames could be scored"
                )
                continue

            if (
                self.options.run_id
                and "/media/" in self.options.run_id
                and self._plan
                and not self._plan.provenance_sensitive
                and len(frame_analyses) == len(embeddings) == frames_per_video
                and not continuous_window(frame_analyses, self._ranker, identity_sensitive)
            ):
                setting = setting_for(self.options.context, candidate)
                if setting:
                    context_frames = score_setting(
                        self._engine, self.config.scoring, setting, frame_analyses, embeddings
                    )
                    match = continuous_window(context_frames, self._ranker, True)
                    if match:
                        candidate.context_only = setting
                        candidate.clip_window = (
                            match[0].timestamp_s,
                            match[-1].timestamp_s - match[0].timestamp_s,
                        )
                        frame_analyses = match

            if windows:
                eligible = []
                for start in windows:
                    group = [f for f in frame_analyses if start <= f.timestamp_s <= start + 12]
                    unique = [f for f in group if f.is_duplicate_of is None]
                    if len(group) != frames_per_video or len(unique) < 3:
                        continue
                    weakest = min(
                        f.subject_score + f.semantic_score + f.quality_score for f in group
                    )
                    eligible.append((weakest, start, group))
                if not eligible:
                    candidate.validation_status = ValidationStatus.INVALID
                    candidate.add_rejection(
                        RejectionReason.CORRUPTED_MEDIA, "insufficient distinct samples within clip"
                    )
                    continue
                _, start, frame_analyses = max(eligible, key=lambda row: row[0])
                candidate.clip_window = (start, 12.0)
            if (
                self.options.run_id
                and "/media/" in self.options.run_id
                and len(frame_analyses) == frames_per_video
            ):
                group = continuous_window(frame_analyses, self._ranker, identity_sensitive)
                if group and len(group) < frames_per_video:
                    frame_analyses = group
                    candidate.clip_window = (
                        group[0].timestamp_s,
                        group[-1].timestamp_s - group[0].timestamp_s,
                    )
            distinct = [f for f in frame_analyses if f.is_duplicate_of is None] or frame_analyses
            aggregate: VideoAggregate | None = self._ranker.aggregate_video(distinct)
            if aggregate is None:
                candidate.validation_status = ValidationStatus.INVALID
                continue

            candidate.frames = frame_analyses
            candidate.semantic_score = aggregate.semantic_score
            candidate.subject_score = aggregate.subject_score
            candidate.quality_score = aggregate.quality_score
            candidate.composition_score = aggregate.composition_score
            candidate.scores.semantic_score = aggregate.semantic_score
            candidate.scores.subject_score = aggregate.subject_score
            candidate.scores.quality_score = aggregate.quality_score
            candidate.scores.composition_score = aggregate.composition_score
            candidate.scores.clip_topic_similarity = round(
                float(sum(f.clip_similarity for f in distinct) / len(distinct)), 4
            )
            candidate.scores.subject_margin = round(
                float(
                    sum(f.subject_score for f in distinct) / len(distinct)
                    - (self.config.scoring.gates.subject_min)
                ),
                4,
            )
            semantic_ok = (
                aggregate.semantic_score >= self.config.scoring.gates.semantic_relevance_min
            )
            subject_threshold = (
                self.config.scoring.gates.identity_sensitive_subject_min
                if identity_sensitive
                else self.config.scoring.gates.subject_min
            )
            if not semantic_ok:
                candidate.subject_status = SubjectStatus.UNCERTAIN
            elif aggregate.subject_score >= subject_threshold:
                candidate.subject_status = SubjectStatus.VERIFIED
            elif aggregate.frame_pass_ratio >= self.config.scoring.gates.video.frame_pass_ratio_min:
                candidate.subject_status = SubjectStatus.UNCERTAIN
            else:
                candidate.subject_status = SubjectStatus.MISMATCH
            candidate.scores.components.update(
                {
                    "frame_pass_ratio": aggregate.frame_pass_ratio,
                    "subject_consistency": aggregate.subject_consistency,
                    "distinct_frames": float(len(distinct)),
                    "frames_analyzed": float(len(frame_analyses)),
                }
            )
            if distinct and distinct[0].thumbnail_b64:
                candidate.thumbnail_b64 = distinct[0].thumbnail_b64
            candidate.phash = distinct[0].phash
            self._performance.videos_analyzed += 1
            self._performance.frames_analyzed += len(frame_analyses)

    def _apply_assessment(
        self, candidate: MediaCandidate, assessment, quality: float, composition: float
    ) -> None:
        candidate.semantic_score = assessment.semantic_score
        candidate.subject_score = assessment.subject_score
        candidate.quality_score = quality
        candidate.composition_score = composition
        candidate.subject_status = assessment.subject_status
        candidate.scores.semantic_score = assessment.semantic_score
        candidate.scores.subject_score = assessment.subject_score
        candidate.scores.quality_score = quality
        candidate.scores.composition_score = composition
        candidate.scores.clip_topic_similarity = assessment.clip_topic_similarity
        candidate.scores.clip_subject_similarity = assessment.clip_subject_similarity
        candidate.scores.clip_negative_similarity = assessment.clip_negative_similarity
        candidate.scores.subject_margin = assessment.subject_margin
        if assessment.detail:
            candidate.decision_detail = assessment.detail

    # ------------------------------------------------------------------
    # Duplicates and gates
    # ------------------------------------------------------------------
    def _resolve_duplicates_after_scoring(self, candidates: list[MediaCandidate]) -> None:
        scored = [
            c
            for c in candidates
            if c.scores.semantic_score is not None and c.scores.final_score is None
        ]
        for candidate in scored:
            candidate.scores.final_score = self._ranker.final_score(candidate)
            candidate.final_score = candidate.scores.final_score

        dedup = Deduplicator(
            url_distance=self.settings.validation.image_phash_distance,
            frame_distance=self.settings.validation.video_frame_phash_distance,
        )
        ordered = sorted(
            scored,
            key=lambda c: (
                -(c.final_score or 0.0),
                -(c.scores.quality_score or 0.0),
            ),
        )
        for candidate in ordered:
            verdict = dedup.check(
                url=candidate.media_url,
                content_sha256=candidate.content_sha256,
                phash=candidate.phash,
                distance=(
                    self.settings.validation.video_frame_phash_distance
                    if candidate.media_type == MediaType.VIDEO
                    else self.settings.validation.image_phash_distance
                ),
            )
            if verdict.is_duplicate:
                candidate.duplicate_of = verdict.existing_id
                candidate.add_rejection(
                    RejectionReason.DUPLICATE,
                    f"duplicate of {verdict.existing_id} ({verdict.kind}"
                    + (f", hamming {verdict.distance}" if verdict.distance is not None else "")
                    + ")",
                )
                candidate.decision = Decision.REJECTED
                candidate.scores.uniqueness_score = 0.0
                self._rejected.append(candidate)
                continue
            candidate.scores.uniqueness_score = self.config.scoring.uniqueness.best_representative
            dedup.register(
                candidate_id=candidate.candidate_id,
                url=candidate.media_url,
                content_sha256=candidate.content_sha256,
                phash=candidate.phash,
            )

    def _apply_gates(self, candidates: list[MediaCandidate]) -> None:
        identity_sensitive = bool(self._plan and self._plan.identity_sensitive)
        for candidate in candidates:
            if candidate.decision is not None:  # already rejected as duplicate
                self._persist(candidate)
                continue
            if candidate.validation_status != ValidationStatus.VALID:
                candidate.decision = Decision.REJECTED
                if not candidate.rejection_reasons:
                    candidate.add_rejection(
                        RejectionReason.CORRUPTED_MEDIA, "media failed technical validation"
                    )
                self._rejected.append(candidate)
                self._persist(candidate)
                continue

            candidate.scores.final_score = self._ranker.final_score(candidate)
            candidate.final_score = candidate.scores.final_score
            apply_provenance(self._provenance_verifier, candidate)
            video_aggregate = (
                self._ranker.aggregate_video(candidate.frames) if candidate.frames else None
            )
            outcome = self._ranker.evaluate(
                candidate,
                identity_sensitive=identity_sensitive,
                video=video_aggregate,
                provenance_sensitive=bool(self._plan and self._plan.provenance_sensitive),
            )
            candidate.decision = outcome.decision
            if outcome.decision == Decision.ACCEPTED:
                self._accepted.append(candidate)
            elif outcome.decision == Decision.UNCERTAIN:
                self._uncertain.append(candidate)
            else:
                self._rejected.append(candidate)
            self._persist(candidate)

    def _persist(self, candidate: MediaCandidate) -> None:
        if self.repository is None:
            return
        try:
            self.repository.save_candidate(self.run_id, candidate)
            if candidate.scores.semantic_score is not None:
                self.repository.save_scoring(
                    self.run_id,
                    candidate,
                    model_id=self.settings.vision.model_id,
                    model_revision=self.settings.vision.revision,
                    scoring_hash=self.config.scoring_hash(),
                )
        except Exception as exc:
            logger.warning("failed to persist candidate %s: %s", candidate.candidate_id, exc)

    # ------------------------------------------------------------------
    # Finalisation
    # ------------------------------------------------------------------
    async def _finalize_accepted(self) -> None:
        accepted = self._ranker.rank(self._accepted)
        if self.options.run_id and "/media/" in self.options.run_id:
            accepted = reserve_footage(accepted, self._max_results)
        selected = accepted[: self._max_results]
        for candidate in accepted[self._max_results :]:
            candidate.decision = Decision.REJECTED
            candidate.add_rejection(
                RejectionReason.BUDGET_EXCEEDED, "passed gates but outside max_final_results"
            )
            self._rejected.append(candidate)
        self._uncertain = self._ranker.rank(self._uncertain)

        for candidate in selected:
            await self._copy_final_asset(candidate)
        self._accepted = selected

    async def _copy_final_asset(self, candidate: MediaCandidate) -> None:
        """Copy the shortlisted asset into outputs/<run>/accepted/.

        When analysis used a lightweight preview, try to fetch the full-resolution
        original now; if that fails, keep the preview and record a warning.
        """
        assert self._downloader is not None
        source = Path(candidate.local_path) if candidate.local_path else None
        if source is None:
            return
        if (
            candidate.media_type == MediaType.IMAGE
            and candidate.candidate_id in self._used_preview
            and candidate.media_url
        ):
            try:
                full = await self._downloader.download(
                    candidate.media_url,
                    media_type=MediaType.IMAGE,
                    max_bytes=self.limits.max_image_size_mb * 1024 * 1024,
                )
                info = validate_image(full.path, self.settings)
                candidate.width, candidate.height = info.width, info.height
                candidate.file_size = full.size_bytes
                candidate.content_sha256 = full.sha256
                candidate.thumbnail_b64 = candidate_thumbnail_b64(full.path)
                source = full.path
                self._download_bytes += full.size_bytes
            except (DownloadError, UnsafeURLError, MediaValidationError) as exc:
                self._warnings.append(
                    f"full-resolution download failed for {candidate.candidate_id}; "
                    f"kept preview ({exc})"
                )
        target = (
            self.accepted_dir / f"{candidate.rank or 0:02d}-{candidate.candidate_id}{source.suffix}"
        )
        try:
            shutil.copy2(source, target)
            candidate.local_path = str(target)
        except OSError as exc:  # pragma: no cover - disk issue
            self._warnings.append(f"could not copy asset for {candidate.candidate_id}: {exc}")

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------
    def _build_report(self) -> RunReport:
        insufficient = len(self._accepted) < min(
            self.settings.discovery.min_relevant_results, self._max_results
        )
        if insufficient:
            self._warnings.append(
                f"Only {len(self._accepted)} candidate(s) passed all gates; the requested "
                f"minimum is {self.settings.discovery.min_relevant_results}. Gates were not lowered."
            )
        counts = {
            "accepted": len(self._accepted),
            "uncertain": len(self._uncertain),
            "rejected": len(self._rejected),
            "candidates": len(self._analyzed),
        }
        gate_summary: Counter = Counter()
        for candidate in self._rejected:
            for reason in candidate.rejection_reasons or ["unknown"]:
                gate_summary[reason] += 1
        for candidate in self._uncertain:
            for reason in candidate.rejection_reasons or ["unknown"]:
                gate_summary[reason] += 1

        thresholds = {
            "weights": self.config.scoring.weights.as_dict(),
            "semantic_relevance_min": self.config.scoring.gates.semantic_relevance_min,
            "subject_min": self.config.scoring.gates.subject_min,
            "identity_sensitive_subject_min": self.config.scoring.gates.identity_sensitive_subject_min,
            "subject_margin_min": self.config.scoring.gates.subject_margin_min,
            "quality_min": self.config.scoring.gates.quality_min,
            "clip_normalization": [
                self.config.scoring.normalization.clip_similarity.min,
                self.config.scoring.normalization.clip_similarity.max,
            ],
            "clip_normalization_source": self.config.scoring.normalization.clip_similarity.source,
            "calibration_status": self.config.scoring.calibration.status,
            "video_frame_pass_ratio_min": self.config.scoring.gates.video.frame_pass_ratio_min,
            "identity_sensitive_topic": bool(self._plan and self._plan.identity_sensitive),
        }
        if (self._performance.cpu_count or 0) > 0 and self._performance.total_seconds is None:
            self._performance.total_seconds = round(sum(self._stages.values()), 2)

        discovery_summary = {
            method: dict(counter) for method, counter in sorted(self._discovery_totals.items())
        }
        for candidate in (*self._accepted, *self._uncertain, *self._rejected):
            method = candidate.discovery_method.value
            bucket = discovery_summary.setdefault(
                method, {"discovered": 0, "eligible": 0, "accepted": 0}
            )
            bucket.setdefault("discovered", 0)
            bucket.setdefault("eligible", 0)
            bucket["accepted"] = bucket.get("accepted", 0) + (
                1 if candidate.decision == Decision.ACCEPTED else 0
            )
        provenance_summary: Counter = Counter()
        for candidate in self._analyzed:
            if candidate.provenance is not None:
                provenance_summary[candidate.provenance.status.value] += 1
        thresholds["provenance_sensitive"] = bool(self._plan and self._plan.provenance_sensitive)

        return RunReport(
            run_id=self.run_id,
            topic=self.options.topic,
            category=self.options.category,
            query_plan=self._plan,
            media_types=[m.value for m in self._analyzed_types()],
            counts=counts,
            provider_stats=self._provider_stats,
            performance=self._performance,
            accepted=self._accepted,
            uncertain=self._uncertain,
            rejected=self._rejected,
            insufficient_media=insufficient,
            gate_summary=dict(gate_summary),
            discovery_summary=discovery_summary,
            provenance_summary=dict(provenance_summary),
            thresholds=thresholds,
            warnings=list(dict.fromkeys(self._warnings)),
            config_hash=self.config.config_hash(),
        )

    def _analyzed_types(self) -> list[MediaType]:
        present = {c.media_type for c in self._analyzed}
        return sorted(present, key=lambda m: m.value)

    def _finish_repository(self, report: RunReport, report_path: Path) -> None:
        if self.repository is None:
            return
        try:
            self.repository.save_provider_stats(self.run_id, report.provider_stats)
            self.repository.finish_run(
                self.run_id,
                status="completed" if report.accepted else "insufficient_media",
                report_path=str(report_path),
                counts=report.counts,
            )
        except Exception as exc:
            logger.warning("failed to finalise run row: %s", exc)


def _download_reason(exc: DownloadError) -> RejectionReason:
    message = (exc.message or "").lower()
    if "mb limit" in message or "exceeds limit" in message:
        return RejectionReason.FILE_TOO_LARGE
    if "mime" in message or "content is" in message:
        return RejectionReason.UNSUPPORTED_MIME_TYPE
    return RejectionReason.DOWNLOAD_FAILED


def _validation_reason(exc: MediaValidationError) -> RejectionReason:
    message = str(exc).lower()
    if "resolution" in message or "pixels" in message or "aspect" in message:
        return RejectionReason.RESOLUTION_TOO_LOW
    if "duration" in message or "too short" in message or "too long" in message:
        return RejectionReason.DURATION_OUT_OF_RANGE
    if "codec" in message:
        return RejectionReason.CORRUPTED_MEDIA
    return RejectionReason.CORRUPTED_MEDIA


def _provider_secrets(config: Config) -> list[str]:
    secrets: list[str] = []
    for provider in config.providers.providers.values():
        if provider.api_key:
            secrets.append(provider.api_key)
    return secrets


def _cpu_count() -> int:
    try:
        import os

        return os.cpu_count() or 1
    except Exception:  # pragma: no cover
        return 1


def _peak_rss_mb() -> float:
    usage = 0
    try:
        usage = int(resource_usage())
    except Exception:  # pragma: no cover
        return 0.0
    divisor = 1024 * 1024 if sys.platform == "darwin" else 1024
    return round(usage / divisor, 1)


def resource_usage() -> float:
    import resource

    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def _disk_mb(path: Path) -> float:
    total = 0
    if not path.exists():
        return 0.0
    for item in path.rglob("*"):
        try:
            if item.is_file():
                total += item.stat().st_size
        except OSError:
            continue
    return round(total / (1024 * 1024), 2)
