"""CLIP preprocessing and tokenization.

Matches the model's ``preprocessor_config.json``: resize the shortest edge to
224px (bicubic), center-crop 224x224, rescale to [0, 1] and normalize with the
CLIP channel statistics. Tokenization uses the model's own ``tokenizer.json``
through the Rust ``tokenizers`` package, so no PyTorch/transformers dependency is
needed.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from core.exceptions import MediaValidationError, ModelError

CLIP_MAX_TOKENS = 77
CLIP_PAD_TOKEN_ID = 49407


@dataclass(frozen=True)
class PreprocessConfig:
    size: int = 224
    mean: tuple[float, float, float] = (0.48145466, 0.4578275, 0.40821073)
    std: tuple[float, float, float] = (0.26862954, 0.26130258, 0.27577711)


def load_rgb(path: Path | str) -> Image.Image:
    try:
        with Image.open(path) as image:
            return image.convert("RGB")
    except (OSError, ValueError) as exc:
        raise MediaValidationError(f"cannot load image {path}: {exc}") from exc


def resize_shortest_edge(image: Image.Image, size: int) -> Image.Image:
    width, height = image.size
    if width <= 0 or height <= 0:
        raise MediaValidationError("image has zero dimensions")
    scale = size / min(width, height)
    new_width = max(size, round(width * scale))
    new_height = max(size, round(height * scale))
    return image.resize((new_width, new_height), Image.Resampling.BICUBIC)


def center_crop(image: Image.Image, size: int) -> Image.Image:
    width, height = image.size
    left = max(0, (width - size) // 2)
    top = max(0, (height - size) // 2)
    return image.crop((left, top, left + size, top + size))


def to_chw_array(image: Image.Image, config: PreprocessConfig) -> np.ndarray:
    resized = resize_shortest_edge(image, config.size)
    cropped = center_crop(resized, config.size)
    array = np.asarray(cropped, dtype=np.float32) / 255.0
    mean = np.asarray(config.mean, dtype=np.float32)
    std = np.asarray(config.std, dtype=np.float32)
    array = (array - mean) / std
    return np.transpose(array, (2, 0, 1))


def preprocess_image(path: Path | str, config: PreprocessConfig) -> np.ndarray:
    return to_chw_array(load_rgb(path), config)


def preprocess_batch(paths: list[Path | str], config: PreprocessConfig) -> np.ndarray:
    if not paths:
        return np.zeros((0, 3, config.size, config.size), dtype=np.float32)
    arrays = [preprocess_image(path, config) for path in paths]
    return np.stack(arrays, axis=0)


class ClipTokenizer:
    """Thin wrapper over the model's own tokenizer.json."""

    def __init__(self, tokenizer_path: Path | str) -> None:
        try:
            from tokenizers import Tokenizer
        except ImportError as exc:  # pragma: no cover - dependency is declared
            raise ModelError("the `tokenizers` package is required for CLIP text encoding") from exc
        try:
            self._tokenizer = Tokenizer.from_file(str(tokenizer_path))
        except Exception as exc:
            raise ModelError(f"failed to load tokenizer: {exc}") from exc

    def encode(self, text: str) -> list[int]:
        encoded = self._tokenizer.encode(text)
        ids = list(encoded.ids[:CLIP_MAX_TOKENS])
        if len(ids) < CLIP_MAX_TOKENS:
            ids.extend([CLIP_PAD_TOKEN_ID] * (CLIP_MAX_TOKENS - len(ids)))
        return ids

    def encode_batch(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, CLIP_MAX_TOKENS), dtype=np.int64)
        return np.asarray([self.encode(t) for t in texts], dtype=np.int64)
