"""Duplicate detection across providers.

Three layers, cheapest first:

1. normalized URL (identical asset referenced by two providers)
2. SHA-256 of the downloaded bytes (exact duplicate)
3. perceptual hash of the image / of representative video frames

Semantically similar images of the same subject are **not** duplicates: only
perceptual near-duplicates (Hamming distance below a threshold) are merged.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import imagehash
from PIL import Image

from core.logging import get_logger

logger = get_logger(__name__)


def normalize_url(url: str) -> str:
    parts = urlsplit(url.strip())
    scheme = parts.scheme.lower()
    host = (parts.netloc or "").lower()
    if scheme == "http" and host.endswith(":80"):
        host = host[:-3]
    if scheme == "https" and host.endswith(":443"):
        host = host[:-4]
    path = parts.path.rstrip("/") or "/"
    # Query strings are preserved: many CDNs identify the asset by query.
    return urlunsplit((scheme, host, path, parts.query, ""))


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def phash_image(path: Path) -> str | None:
    """64-bit perceptual hash as hex; returns None if the image cannot be read."""
    try:
        with Image.open(path) as image:
            return str(imagehash.phash(image.convert("RGB")))
    except (OSError, ValueError) as exc:
        logger.debug("phash failed for %s: %s", path, exc)
        return None


def phash_distance(left: str, right: str) -> int:
    return imagehash.hex_to_hash(left) - imagehash.hex_to_hash(right)


def phash_from_frames(paths: list[Path]) -> str | None:
    hashes = [phash_image(p) for p in paths]
    valid = [h for h in hashes if h]
    if not valid:
        return None
    # Use the first frame with content as the representative hash.
    return valid[0]


@dataclass
class DuplicateVerdict:
    is_duplicate: bool
    kind: str | None = None  # url | sha256 | phash
    existing_id: str | None = None
    distance: int | None = None


@dataclass
class Deduplicator:
    url_distance: int = 6
    frame_distance: int = 8
    _urls: dict[str, str] = field(default_factory=dict)
    _hashes: dict[str, str] = field(default_factory=dict)
    _phashes: list[tuple[str, str]] = field(default_factory=list)

    def check(
        self,
        *,
        url: str,
        content_sha256: str | None = None,
        phash: str | None = None,
        distance: int | None = None,
    ) -> DuplicateVerdict:
        key = normalize_url(url)
        if key in self._urls:
            return DuplicateVerdict(True, "url", self._urls[key])
        if content_sha256 and content_sha256 in self._hashes:
            return DuplicateVerdict(True, "sha256", self._hashes[content_sha256])
        if phash:
            threshold = self.url_distance if distance is None else distance
            for existing_hash, existing_id in self._phashes:
                try:
                    delta = phash_distance(phash, existing_hash)
                except ValueError:
                    continue
                if delta <= threshold:
                    return DuplicateVerdict(True, "phash", existing_id, delta)
        return DuplicateVerdict(False)

    def register(
        self,
        *,
        candidate_id: str,
        url: str,
        content_sha256: str | None = None,
        phash: str | None = None,
    ) -> None:
        self._urls.setdefault(normalize_url(url), candidate_id)
        if content_sha256:
            self._hashes.setdefault(content_sha256, candidate_id)
        if phash:
            self._phashes.append((phash, candidate_id))

    @property
    def size(self) -> int:
        return len(self._hashes) + len(self._phashes)
