"""Phase 2 contracts. Scores are editorial assessments, never probabilities."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


def now() -> str:
    return datetime.now(UTC).isoformat()


def normalize(value: str) -> str:
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", value).casefold()))


def identity(title: str) -> str:
    return hashlib.sha256(normalize(title).encode()).hexdigest()[:24]


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


State = Literal[
    "discovered",
    "shortlisted",
    "researching",
    "researched",
    "media_checked",
    "selected",
    "deferred",
    "rejected",
    "failed",
    "published",
]


class Topic(Model):
    topic_id: str
    title: str = Field(min_length=3, max_length=300)
    category: str
    original_discovery_subject: str = ""
    description: str = ""
    primary_subject: str = Field(min_length=2)
    discovery_source: str
    source_url: str
    discovered_at: str = Field(default_factory=now)
    classification: Literal["trending", "evergreen"] = "evergreen"
    curiosity_score: float | None = None
    research_status: str = "pending"
    media_status: str = "pending"
    state: State = "discovered"
    reason: str | None = None
    retry_at: str | None = None
    popularity: int = 0
    narrative_angle: str = ""
    research_query: str = ""


class Assessment(Model):
    visual_queries: list[str] = Field(default_factory=list)
    topic_id: str
    primary_subject: str = Field(min_length=2, max_length=150)
    curiosity: float = Field(ge=0, le=1)
    novelty: float = Field(ge=0, le=1)
    short_form: float = Field(ge=0, le=1)
    suitable: bool
    reason: str
    narrative_angle: str
    research_query: str = ""


class Assessments(Model):
    items: list[Assessment]


class Source(Model):
    url: str
    title: str
    text: str
    publisher: str
    credible: bool
    publication_date: str | None = None
    retrieved_at: str = Field(default_factory=now)
    canonical_url: str
    links: list[str] = Field(default_factory=list)
    author: str | None = None
    relevance: float = 0
    reliability_tier: int = Field(default=3, ge=1, le=4)
    reliability_warnings: list[str] = Field(default_factory=list)
    primary_document: bool = False
    source_kind: str = "article"
    origin_id: str | None = None
    references: list[str] = Field(default_factory=list)


class Citation(Model):
    url: str
    excerpt: str = Field(min_length=30, max_length=1200)


class ClaimDraft(Model):
    text: str = Field(min_length=10, max_length=600)
    central: bool
    risk: Literal[
        "ordinary", "quantitative", "recent", "extraordinary", "disputed", "high_risk"
    ] = "ordinary"
    supporting: list[Citation]
    contradictory: list[Citation] = Field(default_factory=list)


class ResearchDraft(Model):
    narrative_angle: str = ""
    final_title: str = ""
    claims: list[ClaimDraft] = Field(min_length=1, max_length=10)


class Claim(ClaimDraft):
    claim_id: str
    verification_status: Literal["Supported", "Partially supported", "Disputed", "Unverified"]
    confidence: Literal["high", "medium", "low"]
    publication_dates: dict[str, str | None]
    policy_explanation: str = ""
    source_tiers: dict[str, int] = Field(default_factory=dict)
    independent_sources: int


class EvidenceReview(Model):
    supported_pairs: list[str]
    contradicted_pairs: list[str]


class Research(Model):
    topic_id: str
    sources: list[Source]
    claims: list[Claim]
    accepted: bool
    errors: list[str] = Field(default_factory=list)
    retrieval_log: list[dict] = Field(default_factory=list)
    failure_reason: str | None = None
