"""Pydantic schemas shared by every pipeline stage.

Design rules encoded here:

* Unknown metadata stays ``None``. Nothing is inferred or invented.
* Scores are documented on a 0..1 scale; a CLIP cosine similarity is never
  presented as a probability or percentage.
* Acceptance decisions are separate from scores (see :class:`Decision`).
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


def utcnow() -> datetime:
    return datetime.now(UTC)


class MediaType(StrEnum):
    IMAGE = "image"
    VIDEO = "video"


class LicenseStatus(StrEnum):
    """Outcome of license verification for reuse as a scoring gate."""

    VERIFIED = "verified"
    UNVERIFIED = "unverified"
    INCOMPATIBLE = "incompatible"


class DownloadStatus(StrEnum):
    PENDING = "pending"
    DOWNLOADED = "downloaded"
    FAILED = "failed"
    SKIPPED = "skipped"


class ValidationStatus(StrEnum):
    PENDING = "pending"
    VALID = "valid"
    INVALID = "invalid"


class SubjectStatus(StrEnum):
    """How confident we are that the media shows the *exact* subject."""

    VERIFIED = "verified"
    UNCERTAIN = "uncertain"
    MISMATCH = "mismatch"
    NOT_EVALUATED = "not_evaluated"


class Decision(StrEnum):
    ACCEPTED = "accepted"
    UNCERTAIN = "uncertain"
    REJECTED = "rejected"


class DiscoveryMethod(StrEnum):
    """How an asset was discovered (reported separately in benchmarks)."""

    MEDIA_API = "media_api"
    SITE_API = "site_api"
    WEBPAGE_SCRAPE = "webpage_scrape"
    PLAYWRIGHT = "playwright"


class ProvenanceStatus(StrEnum):
    """Metadata corroboration of the specific subject.

    Only ``AUTHENTIC`` and ``RELEVANT_ILLUSTRATION`` are accepted on
    provenance-sensitive topics. ``GENERIC_CONTEXT`` is never presented as an
    authentic depiction of the event.
    """

    AUTHENTIC = "authentic"
    RELEVANT_ILLUSTRATION = "relevant_illustration"
    GENERIC_CONTEXT = "generic_context"
    UNRELATED = "unrelated"
    NOT_APPLICABLE = "not_applicable"


class RejectionReason(StrEnum):
    LICENSE_UNKNOWN = "license_unknown"
    LICENSE_INCOMPATIBLE = "license_incompatible"
    MISSING_LICENSE_METADATA = "missing_license_metadata"
    UNSAFE_URL = "unsafe_url"
    DOWNLOAD_FAILED = "download_failed"
    FILE_TOO_LARGE = "file_too_large"
    UNSUPPORTED_MIME_TYPE = "unsupported_mime_type"
    CORRUPTED_MEDIA = "corrupted_media"
    RESOLUTION_TOO_LOW = "resolution_too_low"
    DURATION_OUT_OF_RANGE = "duration_out_of_range"
    DUPLICATE = "duplicate"
    DUPLICATE_NORMALIZED_URL = "duplicate_normalized_url"
    INSUFFICIENT_SEMANTIC_RELEVANCE = "insufficient_semantic_relevance"
    SUBJECT_MISMATCH = "subject_mismatch"
    SUBJECT_UNCERTAIN = "subject_uncertain"
    LOW_VISUAL_QUALITY = "low_visual_quality"
    VIDEO_FRAME_INCONSISTENT = "video_frame_inconsistent"
    EXCLUDED_SUBJECT = "excluded_subject"
    PROVENANCE_UNVERIFIED = "provenance_unverified"
    PROVENANCE_MISMATCH = "provenance_mismatch"
    BUDGET_EXCEEDED = "budget_exceeded"
    MODEL_UNAVAILABLE = "model_unavailable"
    INTERNAL_ERROR = "internal_error"


class LicenseInfo(BaseModel):
    """License metadata exactly as reported by the provider (verbatim)."""

    model_config = ConfigDict(extra="forbid")

    license_name: str | None = None
    license_url: str | None = None
    attribution_text: str | None = None
    creator: str | None = None
    status: LicenseStatus = LicenseStatus.UNVERIFIED
    requires_attribution: bool = False
    #: Human-readable explanation of the verification decision.
    reason: str | None = None
    #: Where the license claim came from (provider field, page metadata, ...).
    evidence: str | None = None


class ScoreBreakdown(BaseModel):
    """Component scores. All values are 0..1 except the CLIP cosine values."""

    model_config = ConfigDict(extra="forbid")

    semantic_score: float | None = None
    subject_score: float | None = None
    quality_score: float | None = None
    composition_score: float | None = None
    uniqueness_score: float | None = None
    final_score: float | None = None

    # Raw, uncalibrated diagnostic values (NOT probabilities).
    clip_topic_similarity: float | None = None
    clip_subject_similarity: float | None = None
    clip_negative_similarity: float | None = None
    subject_margin: float | None = None

    components: dict[str, float] = Field(default_factory=dict)


class FrameAnalysis(BaseModel):
    """Per-frame visual analysis of a video candidate."""

    model_config = ConfigDict(extra="forbid")

    timestamp_s: float
    semantic_score: float
    subject_score: float
    quality_score: float
    composition_score: float = 0.0
    clip_similarity: float = 0.0
    subject_similarity: float | None = None
    negative_similarity: float | None = None
    phash: str | None = None
    is_duplicate_of: float | None = None
    thumbnail_b64: str | None = None


class ProvenanceInfo(BaseModel):
    """Result of the metadata/provenance verification gate."""

    model_config = ConfigDict(extra="forbid")

    status: ProvenanceStatus = ProvenanceStatus.NOT_APPLICABLE
    score: float | None = None
    matched_terms: list[str] = Field(default_factory=list)
    contextual_terms: list[str] = Field(default_factory=list)
    conflicting_terms: list[str] = Field(default_factory=list)
    considered_fields: list[str] = Field(default_factory=list)
    detail: str | None = None


class MediaCandidate(BaseModel):
    """Provider-agnostic normalized media candidate."""

    model_config = ConfigDict(extra="forbid")

    candidate_id: str
    provider: str
    media_type: MediaType
    discovery_method: DiscoveryMethod = DiscoveryMethod.MEDIA_API
    title: str | None = None
    description: str | None = None
    #: Source-record date/era exactly as reported (never inferred).
    date: str | None = None
    tags: list[str] = Field(default_factory=list)
    download_location: str | None = None
    # Ephemeral, same-record rendition. Only the validated source URL
    # belongs in exported manifests and published provenance.
    smaller_mp4: str | None = Field(default=None, exclude=True)
    media_url: str
    preview_url: str | None = None
    source_page_url: str | None = None
    creator: str | None = None
    license_name: str | None = None
    license_url: str | None = None
    attribution_text: str | None = None
    license_status: LicenseStatus = LicenseStatus.UNVERIFIED
    width: int | None = None
    height: int | None = None
    duration: float | None = None
    file_size: int | None = None
    mime_type: str | None = None
    search_query: str | None = None
    download_status: DownloadStatus = DownloadStatus.PENDING
    validation_status: ValidationStatus = ValidationStatus.PENDING
    semantic_score: float | None = None
    subject_score: float | None = None
    quality_score: float | None = None
    composition_score: float | None = None
    final_score: float | None = None
    rejection_reason: str | None = None

    # --- Phase 1 runtime bookkeeping (not part of the public contract) ---
    license_info: LicenseInfo | None = None
    scores: ScoreBreakdown = Field(default_factory=ScoreBreakdown)
    subject_status: SubjectStatus = SubjectStatus.NOT_EVALUATED
    decision: Decision | None = None
    rejection_reasons: list[str] = Field(default_factory=list)
    decision_detail: str | None = None
    rank: int | None = None
    local_path: str | None = None
    thumbnail_b64: str | None = None
    content_sha256: str | None = None
    phash: str | None = None
    frames: list[FrameAnalysis] = Field(default_factory=list)
    duplicate_of: str | None = None
    provider_rank: int | None = None
    provenance: ProvenanceInfo | None = None
    #: Full source duration when only a bounded segment was analysed.
    original_duration: float | None = None
    analysis_window_start_s: float | None = None
    context_only: str | None = None
    clip_window: tuple[float, float] | None = None
    analysis_window_seconds: float | None = None

    @field_validator("media_url", "preview_url", "source_page_url")
    @classmethod
    def _plain_http_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        # Protocol-relative URLs are common in scraped markup.
        if value.startswith("//"):
            value = "https:" + value
        if not value.startswith(("http://", "https://")):
            raise ValueError(f"unsupported URL scheme: {value[:40]}")
        return value

    def add_rejection(self, reason: RejectionReason | str, detail: str | None = None) -> None:
        code = reason.value if isinstance(reason, RejectionReason) else reason
        if code not in self.rejection_reasons:
            self.rejection_reasons.append(code)
        if self.rejection_reason is None:
            self.rejection_reason = code
        if detail:
            self.decision_detail = (
                detail if self.decision_detail is None else (f"{self.decision_detail}; {detail}")
            )

    @property
    def attribution(self) -> str:
        """Best-effort attribution string preserved for later publishing."""
        parts = [p for p in (self.creator, self.license_name) if p]
        return " / ".join(parts)


class SearchQuery(BaseModel):
    """A single deterministic search query, ordered by specificity."""

    model_config = ConfigDict(extra="forbid")

    text: str
    kind: str = "contextual"  # subject | canonical | contextual | scene | refinement
    priority: int = 50


class QueryPlan(BaseModel):
    """Output of the deterministic query generator."""

    model_config = ConfigDict(extra="forbid")

    topic: str
    category: str | None = None
    subject: str | None = None
    canonical_name: str | None = None
    aliases: list[str] = Field(default_factory=list)
    excluded_subjects: list[str] = Field(default_factory=list)
    confusables: list[str] = Field(default_factory=list)
    identity_sensitive: bool = True
    #: Historical/landmark topics need metadata corroboration, not just CLIP.
    provenance_sensitive: bool = False
    ambiguity: str | None = None
    positive_prompts: list[str] = Field(default_factory=list)
    negative_prompts: list[str] = Field(default_factory=list)
    queries: list[SearchQuery] = Field(default_factory=list)
    refinements: list[list[SearchQuery]] = Field(default_factory=list)

    @property
    def query_texts(self) -> list[str]:
        return [q.text for q in self.queries]

    def next_refinement(self, round_index: int) -> list[SearchQuery]:
        if 0 <= round_index < len(self.refinements):
            return self.refinements[round_index]
        return []


class ProviderStats(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: str
    enabled: bool = True
    status: str = "ok"  # ok | degraded | skipped | failed
    queries_sent: int = 0
    raw_items: int = 0
    normalized_items: int = 0
    candidates_kept: int = 0
    budget: int = 0
    errors: list[str] = Field(default_factory=list)
    rate_limited_hits: int = 0
    timeouts: int = 0
    elapsed_s: float = 0.0
    note: str | None = None


class PerformanceMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    started_at: datetime = Field(default_factory=utcnow)
    finished_at: datetime | None = None
    total_seconds: float | None = None
    model_init_seconds: float | None = None
    inference_seconds: float | None = None
    download_seconds: float | None = None
    search_seconds: float | None = None
    download_bytes: int = 0
    images_analyzed: int = 0
    videos_analyzed: int = 0
    frames_analyzed: int = 0
    peak_rss_mb: float | None = None
    peak_disk_mb: float | None = None
    cpu_count: int | None = None
    model_id: str | None = None
    model_revision: str | None = None
    scoring_config_hash: str | None = None
    stages: dict[str, float] = Field(default_factory=dict)


class ProviderResult(BaseModel):
    """Raw provider output plus diagnostics, before orchestration."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    provider: str
    candidates: list[MediaCandidate] = Field(default_factory=list)
    stats: ProviderStats
    error: str | None = None


def stable_id(*parts: str) -> str:
    """Deterministic short id from arbitrary string parts."""
    digest = hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()
    return digest[:16]


class RunReport(BaseModel):
    """Top-level machine-readable run artifact."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    topic: str
    category: str | None = None
    query_plan: QueryPlan | None = None
    created_at: datetime = Field(default_factory=utcnow)
    media_types: list[str] = Field(default_factory=list)
    counts: dict[str, int] = Field(default_factory=dict)
    provider_stats: list[ProviderStats] = Field(default_factory=list)
    performance: PerformanceMetrics = Field(default_factory=PerformanceMetrics)
    accepted: list[MediaCandidate] = Field(default_factory=list)
    uncertain: list[MediaCandidate] = Field(default_factory=list)
    rejected: list[MediaCandidate] = Field(default_factory=list)
    insufficient_media: bool = False
    gate_summary: dict[str, int] = Field(default_factory=dict)
    #: discovered / eligible / accepted counts keyed by DiscoveryMethod.
    discovery_summary: dict[str, dict[str, int]] = Field(default_factory=dict)
    provenance_summary: dict[str, int] = Field(default_factory=dict)
    thresholds: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    config_hash: str | None = None
