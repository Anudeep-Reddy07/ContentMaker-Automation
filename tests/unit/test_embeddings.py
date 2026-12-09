"""Embedding normalization, batching and cache-key tests."""

from __future__ import annotations

import numpy as np
import pytest

from core.config import load_config
from core.schemas import QueryPlan, SearchQuery
from database.connection import Database
from database.repository import Repository
from vision.embeddings import EmbeddingEngine, cosine_similarity, l2_normalize
from vision.semantic_scorer import PromptSet, SemanticScorer


class FakeTokenizer:
    """The real CLIP tokenizer only turns text into ids, which the fake ignores."""

    def encode(self, text: str) -> list[int]:
        return [49406, 1, 2, 3, 49407]


class FakeSession:
    def __init__(self, dim: int = 512) -> None:
        self.dim = dim
        self.calls = 0

    def run(self, output_names, feeds):  # type: ignore[no-untyped-def]
        self.calls += 1
        batch = next(iter(feeds.values()))
        rows = batch.shape[0]
        # Deterministic, distinct vectors per call.
        return [np.full((rows, self.dim), 0.25, dtype=np.float32)]


class FakeManager:
    def __init__(self, dim: int = 512) -> None:
        self.text = FakeSession(dim)
        self.vision = FakeSession(dim)
        self.init_seconds = 0.0

    @property
    def text_session(self):
        return self.text

    @property
    def vision_session(self):
        return self.vision

    def ensure_files(self, *, download: bool = True):
        return None


def _engine(settings, manager, repository=None) -> EmbeddingEngine:
    engine = EmbeddingEngine(settings, manager, repository=repository)  # type: ignore[arg-type]
    engine._tokenizer = FakeTokenizer()  # type: ignore[assignment]
    return engine


def test_l2_normalize_rows():
    matrix = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)
    normalized = l2_normalize(matrix)
    assert pytest.approx(np.linalg.norm(normalized[0]), abs=1e-6) == 1.0
    assert np.all(normalized[1] == 0.0)  # zero rows stay zero, never NaN


def test_cosine_similarity_of_identical_vectors():
    vector = np.array([[1.0, 0.0]], dtype=np.float32)
    assert pytest.approx(float(cosine_similarity(vector, vector)[0, 0])) == 1.0


def test_cosine_similarity_of_orthogonal_vectors():
    left = np.array([[1.0, 0.0]], dtype=np.float32)
    right = np.array([[0.0, 1.0]], dtype=np.float32)
    assert pytest.approx(float(cosine_similarity(left, right)[0, 0]), abs=1e-6) == 0.0


def test_text_embeddings_are_cached_per_run(config):
    engine = _engine(config.settings, FakeManager())
    engine.encode_texts(["a photo of an axolotl"])
    engine.encode_texts(["a photo of an axolotl"])
    assert engine.text_calls == 1
    assert engine.cache_hits >= 1


def test_cache_key_depends_on_model_revision(config):
    engine_a = EmbeddingEngine(config.settings, FakeManager())  # type: ignore[arg-type]
    config_b = load_config()
    config_b.settings.vision.revision = "different-revision"
    engine_b = EmbeddingEngine(config_b.settings, FakeManager())  # type: ignore[arg-type]
    assert engine_a._text_key("hello") != engine_b._text_key("hello")
    assert engine_a._image_key("sha") != engine_b._image_key("sha")


def test_embeddings_persist_in_sqlite(config):
    db = Database(":memory:")
    repo = Repository(db)
    engine = _engine(config.settings, FakeManager(), repo)
    engine.encode_texts(["prompt one"])

    fresh = _engine(config.settings, FakeManager(), repo)
    fresh.encode_texts(["prompt one"])
    assert fresh.text_calls == 0
    assert fresh.cache_hits == 1
    db.close()


def test_image_embeddings_batch(config, sharp_image):
    manager = FakeManager()
    engine = EmbeddingEngine(config.settings, manager)  # type: ignore[arg-type]
    engine._tokenizer = None
    vectors = engine.encode_images([(sharp_image, "hash-a"), (sharp_image, "hash-b")])
    assert vectors.shape == (2, 512)
    assert pytest.approx(float(np.linalg.norm(vectors[0])), abs=1e-5) == 1.0
    assert manager.vision.calls == 1  # single batched call


def test_semantic_scorer_scales_and_subject_margin(config):
    plan = QueryPlan(
        topic="axolotl",
        subject="axolotl",
        positive_prompts=["a photo of an axolotl"],
        negative_prompts=["a photo of a tiger salamander"],
        queries=[SearchQuery(text="axolotl")],
        identity_sensitive=True,
    )
    prompts = PromptSet(
        topic=plan.positive_prompts,
        subject=["a photo of an axolotl"],
        negative=plan.negative_prompts,
        topic_emb=np.array([[1.0, 0.0]], dtype=np.float32),
        subject_emb=np.array([[1.0, 0.0]], dtype=np.float32),
        negative_emb=np.array([[0.0, 1.0]], dtype=np.float32),
    )
    scorer = SemanticScorer(config.scoring, prompts)
    positive = scorer.assess(np.array([1.0, 0.0], dtype=np.float32), identity_sensitive=True)
    assert positive.subject_status.value == "verified"
    assert positive.semantic_score == 1.0

    negative = scorer.assess(np.array([0.0, 1.0], dtype=np.float32), identity_sensitive=True)
    assert negative.subject_status.value == "mismatch"
    assert negative.clip_negative_similarity == 1.0


def test_scale_is_clamped_to_unit_interval(config):
    prompts = PromptSet(
        topic=["x"],
        subject=["x"],
        negative=[],
        topic_emb=np.array([[1.0, 0.0]], dtype=np.float32),
        subject_emb=np.array([[1.0, 0.0]], dtype=np.float32),
        negative_emb=np.zeros((0, 2), dtype=np.float32),
    )
    scorer = SemanticScorer(config.scoring, prompts)
    assert scorer.scale(0.99) == 1.0
    assert scorer.scale(-5.0) == 0.0
