"""Configuration for discovery, budgets, credibility and selection."""

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import Field, model_validator

from topics.models import Model


class Category(Model):
    wikipedia: list[str]
    evergreen: list[str] = Field(default_factory=list)
    feeds: list[str] = Field(default_factory=list)
    searches: list[str] = Field(default_factory=list)


class Settings(Model):
    story_mode: bool = False
    categories: dict[str, Category]
    publishers: dict[str, str]
    acceptance_policy: Literal["adaptive", "strict"] = "adaptive"
    source_tiers: dict[str, int] = Field(
        default_factory=lambda: {
            "wikipedia.org": 2,
            "britannica.com": 2,
            "nasa.gov": 1,
            "esa.int": 1,
            "si.edu": 1,
            "nhm.ac.uk": 1,
            "mit.edu": 1,
            "usgs.gov": 1,
        }
    )
    model: str = "openai/gpt-oss-20b"
    candidates: int = Field(default=24, ge=1, le=100)
    selected: int = Field(default=3, ge=1, le=10)
    research_budget: int = Field(default=8, ge=0, le=30)
    media_budget: int = Field(default=4, ge=0, le=10)
    request_budget: int = Field(default=30, ge=0, le=100)
    token_budget: int = Field(default=100000, ge=0)
    completion_tokens: int = Field(default=3000, ge=500, le=8000)
    source_limit: int = Field(default=6, ge=2, le=12)
    min_assets: int = Field(default=3, ge=3)
    min_curiosity: float = Field(default=0.65, ge=0, le=1)
    index_requests: int = Field(default=2, ge=0, le=4)
    retry_cooldown_minutes: int = Field(default=60, ge=1)
    provider_cooldown_minutes: int = Field(default=15, ge=1)
    provider_request_budget: int = Field(default=80, ge=1)
    robots_cache_seconds: int = Field(default=3600, ge=1)
    research_timeout_s: int = Field(default=240, ge=30, le=600)
    min_short_form: float = Field(default=0.6, ge=0, le=1)
    semantic_duplicate_threshold: float = Field(default=0.96, ge=0, le=1)
    production_weights: tuple[float, float, float, float, float, float] = (
        0.25,
        0.25,
        0.2,
        0.15,
        0.05,
        0.1,
    )
    weights: dict[str, float] = Field(
        default_factory=lambda: dict(
            curiosity=0.3, media=0.3, reliability=0.2, short_form=0.15, novelty=0.05
        )
    )

    @model_validator(mode="after")
    def valid_weights(self):
        if (
            set(self.weights) != {"curiosity", "media", "reliability", "short_form", "novelty"}
            or any(x < 0 for x in self.weights.values())
            or abs(sum(self.weights.values()) - 1) > 1e-6
        ):
            raise ValueError("five nonnegative weights must sum to one")
        return self


def load(path: Path = Path("config/topics.yaml")) -> Settings:
    data = yaml.safe_load(path.read_text())
    if os.getenv("GROQ_MODEL"):
        data["model"] = os.environ["GROQ_MODEL"]
    return Settings.model_validate(data)
