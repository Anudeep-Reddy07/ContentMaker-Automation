"""Compact generation contracts; downstream timing and references are validated separately."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Model(BaseModel):
    model_config = ConfigDict(extra="ignore")


class Settings(Model):
    story_timing: bool = False
    # Legacy handoffs recompute the original grouping when this flag is absent.
    balance_captions: bool = False
    max_seconds: float = Field(default=55, gt=5, le=60)
    words_per_minute: int = Field(default=155, ge=145, le=170)
    safety_seconds: float = Field(default=2, ge=1, le=5)
    revisions: int = Field(default=2, ge=0, le=2)
    enrichment: bool = True
    min_quality: float = Field(default=0.6, ge=0, le=1)
    request_budget: int = Field(default=12, ge=1, le=30)
    token_budget: int = Field(default=25000, ge=1000, le=50000)
    safe_top: float = Field(default=0.10, ge=0, le=0.3)
    safe_bottom: float = Field(default=0.22, ge=0, le=0.4)
    safe_sides: float = Field(default=0.08, ge=0, le=0.2)
    allow_cta: bool = False
    editorial_weights: dict[str, float] = Field(default_factory=lambda: dict(WEIGHTS))

    @model_validator(mode="after")
    def weights_valid(self):
        if (
            set(self.editorial_weights) != set(WEIGHTS)
            or any(v < 0 for v in self.editorial_weights.values())
            or abs(sum(self.editorial_weights.values()) - 1) > 1e-6
        ):
            raise ValueError("editorial weights must be nonnegative and sum to one")
        return self


class Hook(Model):
    hook_id: str
    text: str = Field(min_length=3, max_length=180)
    claim_ids: list[str] = Field(min_length=1)
    style: Literal["statement", "question", "mystery", "comparison", "setup"]


class Segment(Model):
    segment_id: str
    text: str = Field(min_length=1, max_length=500)
    claim_ids: list[str]
    factual: bool


class PhraseRepair(Model):
    segment_id: str
    text: str = Field(min_length=1, max_length=300)


class PhraseRepairs(Model):
    # A corrected source proposition may also affect several linked lines.
    # The caller enforces exact requested IDs including the C and S entries.
    repairs: list[PhraseRepair] = Field(min_length=1, max_length=24)


class Draft(Model):
    title: str = Field(min_length=3, max_length=150)
    angle: str = Field(min_length=5, max_length=250)
    structure: Literal["explanation", "story", "mystery", "counterintuitive", "compact"]
    hooks: list[Hook] = Field(min_length=3, max_length=5)
    selected_hook_id: str
    segments: list[Segment] = Field(min_length=2, max_length=12)
    voice: Literal["curious", "energetic", "mysterious", "calm", "restrained"]
    pronunciation_hints: dict[str, str] = Field(default_factory=dict)


class Visual(Model):
    segment_id: str
    media_id: str
    purpose: str = Field(max_length=200)
    framing: Literal[
        "contain", "fit_background", "subject_crop", "split_screen", "vertical", "cover"
    ]
    motion: Literal["none", "push_in", "pull_out", "pan_horizontal", "pan_vertical"]
    transition: Literal["cut", "crossfade"]
    emphasis_words: list[str] = Field(default_factory=list, max_length=4)


class VisualPlan(Model):
    scenes: list[Visual] = Field(min_length=2, max_length=12)


class Decision(Model):
    assertion_id: str
    supported: bool
    reason: str = Field(min_length=3, max_length=300)


class Review(Model):
    decisions: list[Decision]
    scores: dict[str, float]
    issues: list[str] = Field(default_factory=list)


WEIGHTS = dict(
    hook=0.2,
    continuity=0.2,
    retention=0.15,
    naturalness=0.15,
    visual=0.15,
    payoff=0.1,
    originality=0.05,
)


class Motion(Model):
    preset: Literal["none", "push_in", "pull_out", "pan_horizontal", "pan_vertical"]
    max_scale: float = Field(ge=1, le=1.22)
    pan_fraction: float = Field(ge=0, le=0.18)
    scope: str


class Transition(Model):
    preset: Literal["cut", "crossfade"]
    duration: float = Field(ge=0, le=0.3)
    overlap_inside_scene: Literal[True]


class Scene(Model):
    scene_id: str
    order: int = Field(ge=1)
    start: float = Field(ge=0, le=60)
    end: float = Field(gt=0, le=60)
    duration: float = Field(gt=0, le=60)
    segment_ids: list[str] = Field(min_length=1)
    narration: str
    claim_ids: list[str]
    media_id: str
    media_type: Literal["image", "video"]
    purpose: str
    depiction: Literal["contextual"]
    framing: Literal["contain", "fit_background", "cover"]
    motion: Motion
    transition: Transition
    attribution: str = Field(min_length=1)


class SubtitleGroup(Model):
    group_id: str
    segment_id: str
    start_token: int = Field(ge=0)
    end_token: int = Field(gt=0)
    tokens: list[str] = Field(min_length=1, max_length=8)
    text: str
    emphasis_indices: list[int]
    animation: Literal["pop_in", "active_word"]
    scale: float = Field(ge=1, le=1.1)
    timing: Literal["pending_audio_alignment"]


class ProductionPackage(Model):
    schema_version: Literal[1]
    validation_status: Literal["ready"]
    topic_id: str = Field(min_length=1)
    input_package: dict
    brief: dict
    script: Draft
    visual_plan: VisualPlan
    settings: Settings
    narration: str = Field(min_length=1)
    estimated_seconds: float = Field(gt=0, le=60)
    scenes: list[Scene] = Field(min_length=2)
    subtitles: list[SubtitleGroup] = Field(min_length=1)
    audio: dict
    quality: dict
    review: Review
    full_review: Review
    output_format: dict
