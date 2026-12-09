"""Shared test fixtures.

Everything here is deterministic and offline: images are generated with Pillow,
embeddings come from a stub engine, and network access is mocked with respx or by
replacing the downloader.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from core.config import Config, load_config
from core.schemas import MediaType


class StubEmbeddingEngine:
    """Deterministic stand-in for :class:`vision.embeddings.EmbeddingEngine`.

    Text prompts that mention the topic subject map to direction ``e0``; every
    other prompt (i.e. the negative/confusable prompts) maps to ``e1``. Images are
    mapped by filename through ``image_vectors``:

    * ``unit(0)`` -> relevant to the exact subject
    * ``unit(1)`` -> a confusable, wrong subject
    * ``blended(0, 1, weight)`` -> partial evidence
    """

    def __init__(
        self,
        *,
        subject_terms: tuple[str, ...] = (),
        image_vectors: dict[str, np.ndarray] | None = None,
        default_vector: np.ndarray | None = None,
    ) -> None:
        self.subject_terms = tuple(term.lower() for term in subject_terms)
        self.image_vectors = image_vectors or {}
        self.default_vector = default_vector if default_vector is not None else unit(0)
        self.text_calls: list[str] = []

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        self.text_calls.extend(texts)
        rows = []
        for text in texts:
            lowered = text.lower()
            if (
                self.subject_terms and any(term in lowered for term in self.subject_terms)
            ) or not self.subject_terms:
                rows.append(unit(0))
            else:
                rows.append(unit(1))
        return np.asarray(rows, dtype=np.float32).reshape(len(texts), 512)

    def encode_images(self, items: list[tuple[Path, str]]) -> np.ndarray:
        rows = []
        for path, _content_hash in items:
            vector = self.image_vectors.get(Path(path).name, self.default_vector)
            rows.append(np.asarray(vector, dtype=np.float32).reshape(512))
        return np.asarray(rows, dtype=np.float32)


def unit(index: int, size: int = 512) -> np.ndarray:
    vector = np.zeros(size, dtype=np.float32)
    vector[index] = 1.0
    return vector


def blended(a: int, b: int, weight: float = 0.5, size: int = 512) -> np.ndarray:
    vector = np.zeros(size, dtype=np.float32)
    vector[a] = weight
    vector[b] = 1.0 - weight
    return vector / np.linalg.norm(vector)


@pytest.fixture
def config(tmp_path: Path) -> Config:
    """Real config files, with outputs/database redirected into tmp_path."""
    cfg = load_config()
    cfg.settings.app.output_dir = str(tmp_path / "outputs")
    cfg.settings.app.data_dir = str(tmp_path / "data")
    cfg.settings.database.path = str(tmp_path / "data" / "phase1.sqlite3")
    cfg.root = tmp_path
    # Keep tests fast and network-free.
    cfg.settings.discovery.provider_timeout_s = 5.0
    cfg.settings.limits.max_concurrent_requests = 4
    cfg.settings.http.backoff_base_s = 0.01
    cfg.settings.http.max_retry_after_s = 0.02
    return cfg


@pytest.fixture
def sharp_image(tmp_path: Path) -> Path:
    """A sharp, well-exposed, photo-like test image (smooth blobs, not stripes)."""
    import random

    from PIL import ImageFilter

    path = tmp_path / "sharp.jpg"
    rng = random.Random(7)
    image = Image.new("RGB", (1280, 720), (34, 62, 92))
    draw = ImageDraw.Draw(image)
    for _ in range(22):
        x = rng.randint(0, 1100)
        y = rng.randint(0, 600)
        width = rng.randint(70, 280)
        height = rng.randint(70, 280)
        draw.ellipse(
            [x, y, x + width, y + height],
            fill=(rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255)),
        )
    image = image.filter(ImageFilter.GaussianBlur(1.2))
    image.save(path, quality=92)
    return path


@pytest.fixture
def blurred_image(tmp_path: Path) -> Path:
    from PIL import ImageFilter

    path = tmp_path / "blurred.jpg"
    image = Image.new("RGB", (640, 480), (128, 128, 128))
    image.filter(ImageFilter.GaussianBlur(radius=12)).save(path, quality=85)
    return path


@pytest.fixture
def tiny_image(tmp_path: Path) -> Path:
    path = tmp_path / "tiny.png"
    Image.new("RGB", (120, 90), (200, 20, 20)).save(path)
    return path


@pytest.fixture
def corrupted_image(tmp_path: Path) -> Path:
    path = tmp_path / "corrupt.jpg"
    path.write_bytes(b"\xff\xd8\xff\xe0" + b"not really a jpeg" * 40)
    return path


def sha256_of(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture
def sample_video(tmp_path: Path) -> Path:
    """Two-second H.264 clip generated with FFmpeg (skipped if unavailable)."""
    import shutil
    import subprocess

    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg is not installed")
    path = tmp_path / "clip.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=640x360:rate=24:duration=2",
            "-pix_fmt",
            "yuv420p",
            "-c:v",
            "libx264",
            "-y",
            str(path),
        ],
        check=True,
        capture_output=True,
    )
    return path


__all__ = [
    "MediaType",
    "StubEmbeddingEngine",
    "blended",
    "sha256_of",
    "unit",
]
