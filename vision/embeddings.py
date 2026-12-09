"""Embedding generation with batching, normalization and caching.

* Text embeddings for identical prompts are computed once per run and cached in
  SQLite keyed by model identity + prompt text.
* Image embeddings are cached by content SHA-256 + model identity, so a model
  change invalidates every entry.
* All embeddings are L2-normalized before any cosine similarity is taken.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from core.config import Settings
from core.exceptions import ModelError
from core.logging import get_logger
from vision.model_manager import ClipModelManager
from vision.preprocessing import ClipTokenizer, PreprocessConfig, preprocess_batch

if TYPE_CHECKING:  # pragma: no cover
    from database.repository import Repository

logger = get_logger(__name__)


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalization; zero rows stay zero instead of producing NaN."""
    array = np.asarray(matrix, dtype=np.float32)
    if array.size == 0:
        return array
    norms = np.linalg.norm(array, axis=-1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return array / norms


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    a = l2_normalize(left)
    b = l2_normalize(right)
    return a @ b.T


class EmbeddingEngine:
    def __init__(
        self,
        settings: Settings,
        manager: ClipModelManager,
        *,
        repository: Repository | None = None,
    ) -> None:
        self.settings = settings
        self.manager = manager
        self.repository = repository
        self.preprocess = PreprocessConfig(
            size=settings.vision.image_size,
            mean=tuple(settings.vision.image_mean),  # type: ignore[arg-type]
            std=tuple(settings.vision.image_std),  # type: ignore[arg-type]
        )
        self._tokenizer: ClipTokenizer | None = None
        self._text_cache: dict[str, np.ndarray] = {}
        self._image_cache: dict[str, np.ndarray] = {}
        self.text_calls = 0
        self.image_batches = 0
        self.cache_hits = 0

    # -- identity --------------------------------------------------------
    @property
    def model_key(self) -> str:
        return f"{self.settings.vision.model_id}@{self.settings.vision.revision}"

    @property
    def tokenizer(self) -> ClipTokenizer:
        if self._tokenizer is None:
            self.manager.ensure_files()
            self._tokenizer = ClipTokenizer(self.manager.paths.tokenizer)
        return self._tokenizer

    def _text_key(self, text: str) -> str:
        return hashlib.sha256(f"text|{self.model_key}|{text}".encode()).hexdigest()

    def _image_key(self, content_hash: str) -> str:
        return hashlib.sha256(f"image|{self.model_key}|{content_hash}".encode()).hexdigest()

    # -- text ------------------------------------------------------------
    def encode_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 512), dtype=np.float32)
        unique = list(dict.fromkeys(texts))
        pending: list[str] = []
        vectors: dict[str, np.ndarray] = {}
        for text in unique:
            key = self._text_key(text)
            cached = self._text_cache.get(key)
            if cached is None and self.repository is not None:
                cached = self.repository.get_embedding(key)
            if cached is not None:
                vectors[text] = cached
                self.cache_hits += 1
            else:
                pending.append(text)

        if pending:
            session = self.manager.text_session
            if session is None:  # pragma: no cover - defensive
                raise ModelError("text session unavailable")
            for text in pending:
                ids = self.tokenizer.encode(text)
                try:
                    output = session.run(
                        ["text_embeds"], {"input_ids": np.asarray([ids], dtype=np.int64)}
                    )[0]
                except Exception as exc:
                    raise ModelError(f"CLIP text inference failed: {exc}") from exc
                vector = l2_normalize(output)[0]
                vectors[text] = vector
                self.text_calls += 1
                key = self._text_key(text)
                self._text_cache[key] = vector
                if self.repository is not None:
                    self.repository.put_embedding(
                        key,
                        "text",
                        vector,
                        model_id=self.settings.vision.model_id,
                        model_revision=self.settings.vision.revision,
                    )

        order = {text: index for index, text in enumerate(texts)}
        out = np.zeros((len(texts), 512), dtype=np.float32)
        for text, index in order.items():
            out[index] = vectors[text]
        return out

    # -- images ----------------------------------------------------------
    def encode_images(self, items: list[tuple[Path, str]]) -> np.ndarray:
        """Encode ``(path, content_hash)`` pairs; returns normalized embeddings."""
        if not items:
            return np.zeros((0, 512), dtype=np.float32)
        out = np.zeros((len(items), 512), dtype=np.float32)
        pending: list[int] = []
        for index, (_path, content_hash) in enumerate(items):
            key = self._image_key(content_hash)
            cached = self._image_cache.get(key)
            if cached is None and self.repository is not None:
                cached = self.repository.get_embedding(key)
            if cached is not None:
                out[index] = cached
                self.cache_hits += 1
            else:
                pending.append(index)

        batch_size = max(1, self.settings.vision.image_batch_size)
        session = self.manager.vision_session if pending else None
        for start in range(0, len(pending), batch_size):
            chunk = pending[start : start + batch_size]
            paths = [items[i][0] for i in chunk]
            try:
                batch = preprocess_batch(paths, self.preprocess)
                output = session.run(["image_embeds"], {"pixel_values": batch})[0]
            except ModelError:
                raise
            except Exception as exc:
                raise ModelError(f"CLIP image inference failed: {exc}") from exc
            normalized = l2_normalize(output)
            self.image_batches += 1
            for offset, item_index in enumerate(chunk):
                vector = normalized[offset]
                out[item_index] = vector
                key = self._image_key(items[item_index][1])
                self._image_cache[key] = vector
                if self.repository is not None:
                    self.repository.put_embedding(
                        key,
                        "image",
                        vector,
                        model_id=self.settings.vision.model_id,
                        model_revision=self.settings.vision.revision,
                    )
        return out

    def stats(self) -> dict[str, int]:
        return {
            "text_inference_calls": self.text_calls,
            "image_batches": self.image_batches,
            "cache_hits": self.cache_hits,
        }
