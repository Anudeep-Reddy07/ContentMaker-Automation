"""Duplicate detection tests."""

from __future__ import annotations

import shutil

from PIL import Image, ImageDraw

from media.deduplicator import (
    Deduplicator,
    normalize_url,
    phash_distance,
    phash_image,
    sha256_file,
)


def test_url_normalization():
    assert normalize_url("HTTPS://Example.COM/a.jpg/") == "https://example.com/a.jpg"
    assert normalize_url("http://example.com:80/a.jpg") == "http://example.com/a.jpg"
    assert normalize_url("https://example.com/a.jpg?w=100") != normalize_url(
        "https://example.com/a.jpg"
    )


def test_identical_files_share_sha_and_phash(sharp_image, tmp_path):
    copy = tmp_path / "copy.jpg"
    shutil.copy(sharp_image, copy)
    assert sha256_file(sharp_image) == sha256_file(copy)
    left = phash_image(sharp_image)
    right = phash_image(copy)
    assert left and right
    assert phash_distance(left, right) == 0


def test_exact_content_duplicate_detected(sharp_image, tmp_path):
    dedup = Deduplicator()
    digest = sha256_file(sharp_image)
    dedup.register(candidate_id="a", url="https://one/x.jpg", content_sha256=digest)
    verdict = dedup.check(url="https://two/y.jpg", content_sha256=digest)
    assert verdict.is_duplicate
    assert verdict.kind == "sha256"
    assert verdict.existing_id == "a"


def test_url_duplicate_detected():
    dedup = Deduplicator()
    dedup.register(candidate_id="a", url="https://example.com/a.jpg")
    verdict = dedup.check(url="https://EXAMPLE.com/a.jpg/")
    assert verdict.is_duplicate
    assert verdict.kind == "url"


def test_near_duplicate_image_detected(sharp_image, tmp_path):
    resized = tmp_path / "resized.jpg"
    with Image.open(sharp_image) as image:
        image.resize((640, 360)).save(resized)
    left = phash_image(sharp_image)
    right = phash_image(resized)
    assert left and right
    dedup = Deduplicator(url_distance=6)
    dedup.register(candidate_id="a", url="https://one/x.jpg", phash=left)
    verdict = dedup.check(url="https://two/y.jpg", phash=right)
    assert verdict.is_duplicate
    assert verdict.kind == "phash"


def test_different_images_are_not_duplicates(sharp_image, tmp_path):
    other = tmp_path / "other.png"
    image = Image.new("RGB", (1280, 720), (10, 10, 10))
    draw = ImageDraw.Draw(image)
    draw.ellipse([400, 200, 900, 600], fill=(250, 250, 250))
    image.save(other)
    left = phash_image(sharp_image)
    right = phash_image(other)
    assert left and right
    dedup = Deduplicator(url_distance=6)
    dedup.register(candidate_id="a", url="https://one/x.jpg", phash=left)
    assert dedup.check(url="https://two/y.jpg", phash=right).is_duplicate is False


def test_different_photo_of_same_subject_not_merged(sharp_image, tmp_path):
    """A different framing of the same subject is not a duplicate."""
    variant = tmp_path / "variant.jpg"
    with Image.open(sharp_image) as image:
        image.crop((180, 90, 1000, 640)).save(variant, quality=90)
    dedup = Deduplicator(url_distance=6)
    dedup.register(candidate_id="a", url="https://one/x.jpg", phash=phash_image(sharp_image))
    verdict = dedup.check(url="https://two/y.jpg", phash=phash_image(variant))
    assert verdict.is_duplicate is False
