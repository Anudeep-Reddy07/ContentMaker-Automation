"""Typed configuration loading and validation.

All YAML is validated with Pydantic so that a bad configuration fails fast at
start-up instead of mid-pipeline. API keys are never stored in config files:
provider credentials are read from the environment at call time.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from core.exceptions import ConfigError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AppSection(_Base):
    name: str = "content-automation"
    user_agent: str = "ContentAutomationPhase1/0.1 (media research)"
    contact_email_env: str = "CONTACT_EMAIL"
    output_dir: str = "outputs"
    data_dir: str = "data"
    models_dir: str = "models"
    cleanup_temp: bool = True
    log_level: str = "INFO"

    @property
    def contact_email(self) -> str | None:
        value = os.environ.get(self.contact_email_env, "").strip()
        return value or None


class Limits(_Base):
    max_search_candidates: int = Field(default=120, gt=0)
    max_image_candidates: int = Field(default=60, gt=0)
    max_video_candidates: int = Field(default=12, gt=0)
    max_frames_per_video: int = Field(default=5, gt=0, le=20)
    max_concurrent_requests: int = Field(default=6, gt=0, le=32)
    max_image_size_mb: int = Field(default=15, gt=0)
    max_video_size_mb: int = Field(default=50, gt=0)
    max_final_results: int = Field(default=10, gt=0)
    pipeline_timeout_minutes: int = Field(default=20, gt=0)
    max_preview_downloads: int = Field(default=80, gt=0)


class HttpSection(_Base):
    connect_timeout_s: float = 10.0
    read_timeout_s: float = 30.0
    total_timeout_s: float = 120.0
    max_redirects: int = 5
    retries: int = 2
    backoff_base_s: float = 1.5
    max_retry_after_s: float = 20.0


class DiscoverySection(_Base):
    page_size: int = 20
    max_pages_per_query: int = 2
    max_queries: int = 8
    provider_timeout_s: float = 40.0
    provider_budget_weights: dict[str, float] = Field(default_factory=dict)
    min_relevant_results: int = 3
    max_refinement_rounds: int = 1


class DownloadSection(_Base):
    prefer_preview: bool = True
    allowed_schemes: list[str] = Field(default_factory=lambda: ["http", "https"])
    allowed_mime_types: dict[str, list[str]] = Field(default_factory=dict)
    sniff_content: bool = True
    min_image_width: int = 400
    min_image_height: int = 300
    min_video_width: int = 480
    min_video_height: int = 270
    min_video_duration_s: float = 2.0
    #: Videos longer than this are analysed through a bounded segment instead of
    #: being rejected outright; the visual gates are unchanged.
    max_video_duration_s: float = 180.0
    max_video_source_duration_s: float = 7200.0
    video_segment_seconds: float = 120.0
    video_segment_start_ratio: float = 0.1
    allow_private_networks: bool = False
    min_interval_s: float = 0.25

    @field_validator("allowed_schemes")
    @classmethod
    def _safe_schemes(cls, value: list[str]) -> list[str]:
        forbidden = {s.lower() for s in value} - {"http", "https"}
        if forbidden:
            raise ValueError(f"only http/https downloads are allowed, got {sorted(forbidden)}")
        return [s.lower() for s in value]


class ValidationSection(_Base):
    max_aspect_ratio: float = 4.0
    min_aspect_ratio: float = 0.25
    max_pixels: int = 80_000_000
    image_phash_distance: int = 6
    video_frame_phash_distance: int = 8


class ProvenanceSection(_Base):
    """Metadata corroboration gate for historical/named subjects."""

    enabled: bool = True
    #: Categories whose topics are historical events/incidents/landmarks by default.
    categories: list[str] = Field(default_factory=lambda: ["History", "Stories"])
    #: Minimum share of distinctive subject terms required for "authentic".
    authentic_min_terms: int = 1
    #: Length threshold below which a topic token is treated as non-distinctive.
    min_term_length: int = 4


class VisionSection(_Base):
    enabled: bool = True
    model_id: str = "Xenova/clip-vit-base-patch32"
    revision: str = ""
    model_name: str = "CLIP ViT-B/32"
    model_license: str = "MIT"
    model_dir: str = "models/clip-vit-base-patch32"
    hf_base_url: str = "https://huggingface.co"
    files: dict[str, str | None] = Field(default_factory=dict)
    image_size: int = 224
    image_mean: list[float] = Field(default_factory=lambda: [0.48145466, 0.4578275, 0.40821073])
    image_std: list[float] = Field(default_factory=lambda: [0.26862954, 0.26130258, 0.27577711])
    intra_op_threads: int = 2
    inter_op_threads: int = 1
    image_batch_size: int = 8
    execution_provider: str = "CPUExecutionProvider"
    max_embedding_cache_entries: int = 20000

    @field_validator("image_mean", "image_std")
    @classmethod
    def _three_channels(cls, value: list[float]) -> list[float]:
        if len(value) != 3:
            raise ValueError("expected 3 channel values")
        return value


class DatabaseSection(_Base):
    path: str = "data/phase1.sqlite3"
    license_cache_ttl_days: int = 7


class Settings(_Base):
    app: AppSection = Field(default_factory=AppSection)
    limits: Limits = Field(default_factory=Limits)
    http: HttpSection = Field(default_factory=HttpSection)
    discovery: DiscoverySection = Field(default_factory=DiscoverySection)
    download: DownloadSection = Field(default_factory=DownloadSection)
    validation: ValidationSection = Field(default_factory=ValidationSection)
    provenance: ProvenanceSection = Field(default_factory=ProvenanceSection)
    vision: VisionSection = Field(default_factory=VisionSection)
    database: DatabaseSection = Field(default_factory=DatabaseSection)


class ProviderConfig(_Base):
    enabled: bool = True
    requires_key: bool = False
    key_env: str | None = None
    base_url: str = ""
    page_size: int = 20
    max_pages: int = 2
    #: Optional cap on how many query variants this provider is asked.
    max_queries: int | None = None
    min_interval_s: float = 0.5
    accepted_license_families: list[str] | None = None
    accepted_licenses: list[str] | None = None
    #: NASA-style providers: "unverified" (conservative) or "public_domain".
    video_license_policy: str = "unverified"

    @property
    def api_key(self) -> str | None:
        if not self.key_env:
            return None
        return os.environ.get(self.key_env, "").strip() or None

    @property
    def usable(self) -> bool:
        """Enabled *and* (no key required OR key present)."""
        return self.enabled and (not self.requires_key or self.api_key is not None)


class SiteConfig(_Base):
    name: str
    enabled: bool = True
    adapter: str = "html_search_page"
    search_base: str | None = None
    search_url_template: str | None = None
    license_rule: str = "page_metadata"
    #: Optional site-declared license, only used with ``license_rule: site_policy``.
    license_name: str | None = None
    license_url: str | None = None
    allowed_media_types: list[str] = Field(default_factory=lambda: ["image"])
    allowed_domains: list[str] = Field(default_factory=list)
    max_results_per_query: int = 5
    max_queries: int | None = None
    render_js: bool = False

    @field_validator("allowed_media_types")
    @classmethod
    def _known_media_types(cls, value: list[str]) -> list[str]:
        unknown = set(value) - {"image", "video"}
        if unknown:
            raise ValueError(f"unknown media types: {sorted(unknown)}")
        return value


class WebRegistry(_Base):
    enabled: bool = True
    respect_robots_txt: bool = True
    max_pages_per_site: int = 1
    request_delay_s: float = 1.0
    allow_js_rendering: bool = False
    sites: list[SiteConfig] = Field(default_factory=list)


class ProvidersConfig(_Base):
    providers: dict[str, ProviderConfig] = Field(default_factory=dict)
    web_registry: WebRegistry = Field(default_factory=WebRegistry)


class Weights(_Base):
    semantic_relevance: float = 0.40
    subject_accuracy: float = 0.30
    visual_quality: float = 0.15
    composition: float = 0.10
    uniqueness: float = 0.05

    @model_validator(mode="after")
    def _sums_to_one(self) -> Weights:
        total = (
            self.semantic_relevance
            + self.subject_accuracy
            + self.visual_quality
            + self.composition
            + self.uniqueness
        )
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"scoring weights must sum to 1.0, got {total:.6f}")
        for name in (
            "semantic_relevance",
            "subject_accuracy",
            "visual_quality",
            "composition",
            "uniqueness",
        ):
            if getattr(self, name) < 0:
                raise ValueError(f"weight {name} must be >= 0")
        return self

    def as_dict(self) -> dict[str, float]:
        return {
            "semantic_relevance": self.semantic_relevance,
            "subject_accuracy": self.subject_accuracy,
            "visual_quality": self.visual_quality,
            "composition": self.composition,
            "uniqueness": self.uniqueness,
        }


class VideoGates(_Base):
    frame_pass_ratio_min: float = 0.4
    frame_semantic_min: float = 0.45
    percentile: float = 0.25


class Gates(_Base):
    require_license_verified: bool = True
    semantic_relevance_min: float = 0.50
    subject_min: float = 0.55
    subject_margin_min: float = 0.0
    quality_min: float = 0.20
    identity_sensitive_subject_min: float = 0.62
    video: VideoGates = Field(default_factory=VideoGates)


class ClipNormalization(_Base):
    min: float = 0.16
    max: float = 0.34
    source: str = "prior"

    @model_validator(mode="after")
    def _ordered(self) -> ClipNormalization:
        if self.max <= self.min:
            raise ValueError("clip_similarity.max must be greater than min")
        return self


class Normalization(_Base):
    clip_similarity: ClipNormalization = Field(default_factory=ClipNormalization)
    margin_scale: float = 0.04


class VideoAggregation(_Base):
    mean: float = 0.5
    p25: float = 0.3
    min: float = 0.2

    @model_validator(mode="after")
    def _sums_to_one(self) -> VideoAggregation:
        total = self.mean + self.p25 + self.min
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"video aggregation weights must sum to 1.0, got {total}")
        return self


class Aggregation(_Base):
    video_semantic: VideoAggregation = Field(default_factory=VideoAggregation)
    video_subject_consistency_weight: float = 0.25


class Uniqueness(_Base):
    best_representative: float = 1.0
    near_duplicate_penalty: float = 0.5


class CalibrationInfo(_Base):
    status: str = "pending"
    derived_at: str | None = None
    samples: int = 0
    method: str | None = None
    notes: str | None = None

    @field_validator("derived_at", mode="before")
    @classmethod
    def _iso_date(cls, value: object) -> str | None:
        # YAML parses an unquoted ISO date into datetime.date.
        if value is None:
            return None
        return value.isoformat() if hasattr(value, "isoformat") else str(value)


class ScoringConfig(_Base):
    version: int = 1
    weights: Weights = Field(default_factory=Weights)
    gates: Gates = Field(default_factory=Gates)
    normalization: Normalization = Field(default_factory=Normalization)
    aggregation: Aggregation = Field(default_factory=Aggregation)
    uniqueness: Uniqueness = Field(default_factory=Uniqueness)
    calibration: CalibrationInfo = Field(default_factory=CalibrationInfo)


class SubjectEntry(_Base):
    keywords: list[str]
    subject: str
    canonical: str | None = None
    aliases: list[str] = Field(default_factory=list)
    confusables: list[str] = Field(default_factory=list)
    queries: list[str] = Field(default_factory=list)
    identity_sensitive: bool = True
    #: True for historical events, landmarks and named incidents whose media are
    #: often *illustrations of* the subject rather than the subject itself.
    provenance_sensitive: bool | None = None


class SubjectVocabulary(_Base):
    subjects: list[SubjectEntry] = Field(default_factory=list)
    identity_sensitive_categories: list[str] = Field(default_factory=list)
    generic_negatives: list[str] = Field(default_factory=list)
    category_negatives: dict[str, list[str]] = Field(default_factory=dict)

    def lookup(self, topic: str) -> SubjectEntry | None:
        """Longest-keyword match wins, so 'apollo 11' beats 'moon'."""
        lowered = topic.lower()
        best: tuple[int, SubjectEntry] | None = None
        for entry in self.subjects:
            for keyword in entry.keywords:
                if keyword in lowered and (best is None or len(keyword) > best[0]):
                    best = (len(keyword), entry)
        return best[1] if best else None


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ConfigError(f"configuration file not found: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:  # pragma: no cover - defensive
        raise ConfigError(f"invalid YAML in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"configuration file {path} must contain a mapping")
    return data


class Config:
    """Fully validated pipeline configuration."""

    def __init__(
        self,
        *,
        settings: Settings,
        providers: ProvidersConfig,
        scoring: ScoringConfig,
        vocabulary: SubjectVocabulary,
        root: Path,
    ) -> None:
        self.settings = settings
        self.providers = providers
        self.scoring = scoring
        self.vocabulary = vocabulary
        self.root = root

    # -- paths -----------------------------------------------------------
    def resolve(self, relative: str | Path) -> Path:
        path = Path(relative)
        return path if path.is_absolute() else (self.root / path)

    @property
    def output_dir(self) -> Path:
        return self.resolve(self.settings.app.output_dir)

    @property
    def data_dir(self) -> Path:
        return self.resolve(self.settings.app.data_dir)

    @property
    def model_dir(self) -> Path:
        return self.resolve(self.settings.vision.model_dir)

    @property
    def database_path(self) -> Path:
        return self.resolve(self.settings.database.path)

    # -- provider helpers ------------------------------------------------
    def enabled_providers(self) -> list[str]:
        return [name for name, cfg in self.providers.providers.items() if cfg.enabled]

    def usable_providers(self) -> list[str]:
        return [name for name, cfg in self.providers.providers.items() if cfg.usable]

    def provider(self, name: str) -> ProviderConfig:
        try:
            return self.providers.providers[name]
        except KeyError as exc:
            raise ConfigError(f"unknown provider: {name}") from exc

    def provider_weight(self, name: str) -> float:
        return float(self.settings.discovery.provider_budget_weights.get(name, 1.0))

    def active_sites(self) -> list[SiteConfig]:
        if not self.providers.web_registry.enabled:
            return []
        return [site for site in self.providers.web_registry.sites if site.enabled]

    # -- hashing ---------------------------------------------------------
    def config_hash(self) -> str:
        """Stable hash of everything that can change scoring/cache semantics."""
        payload = {
            "settings": self.settings.model_dump(mode="json"),
            "providers": self.providers.model_dump(mode="json"),
            "scoring": self.scoring.model_dump(mode="json"),
        }
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]

    def scoring_hash(self) -> str:
        """Hash of scoring parameters only (used for score cache invalidation)."""
        blob = json.dumps(self.scoring.model_dump(mode="json"), sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def load_config(root: Path | None = None, config_dir: Path | None = None) -> Config:
    """Load and validate every configuration file."""
    root = Path(root) if root else PROJECT_ROOT
    cfg_dir = Path(config_dir) if config_dir else (root / "config")

    settings_raw = _read_yaml(cfg_dir / "settings.yaml")
    providers_raw = _read_yaml(cfg_dir / "providers.yaml")
    scoring_raw = _read_yaml(cfg_dir / "scoring.yaml")
    vocabulary_raw = _read_yaml(cfg_dir / "subjects.yaml")

    try:
        settings = Settings.model_validate(settings_raw)
        providers = ProvidersConfig.model_validate(providers_raw)
        scoring = ScoringConfig.model_validate(scoring_raw)
        vocabulary = SubjectVocabulary.model_validate(vocabulary_raw)
    except Exception as exc:  # pydantic.ValidationError and friends
        raise ConfigError(f"configuration validation failed: {exc}") from exc

    if not providers.providers:
        raise ConfigError("providers.yaml must define at least one provider")

    for site in providers.web_registry.sites:
        if site.enabled and not (site.search_base or site.search_url_template):
            raise ConfigError(f"web registry site {site.name!r} has no search endpoint")
        if site.license_rule == "site_policy" and not (site.license_name or site.license_url):
            raise ConfigError(
                f"web registry site {site.name!r} uses license_rule=site_policy "
                "but declares no license_name/license_url"
            )

    return Config(
        settings=settings,
        providers=providers,
        scoring=scoring,
        vocabulary=vocabulary,
        root=root,
    )
