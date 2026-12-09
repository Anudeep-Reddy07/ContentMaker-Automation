"""End-to-end pipeline tests with controlled fixtures.

Network access, model files and ONNX inference are all replaced by deterministic
fakes, so these run in CI without credentials, model downloads or a GPU.
"""

from __future__ import annotations

import asyncio
import shutil
import uuid
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from core.exceptions import ModelError, PipelineError, ProviderError
from core.pipeline import Phase1Pipeline, PipelineOptions
from core.schemas import (
    LicenseInfo,
    LicenseStatus,
    MediaCandidate,
    MediaType,
    stable_id,
)
from media.downloader import DownloadResult, SafeDownloader
from media.segment_extractor import SegmentResult
from tests.conftest import StubEmbeddingEngine, blended, sha256_of, unit

SUBJECT_TERMS = ("axolotl", "ambystoma")


def make_image(directory: Path, name: str, seed: int) -> Path:
    """Visually distinct synthetic image per seed (so perceptual hashes differ)."""
    import random

    path = directory / name
    rng = random.Random(seed)
    image = Image.new("RGB", (1280, 720), (12, 16, 24))
    draw = ImageDraw.Draw(image)
    for index in range(7 + seed % 5):
        x0 = rng.randint(0, 1100)
        y0 = rng.randint(0, 480)
        width = rng.randint(90, 420)
        height = rng.randint(90, 320)
        fill = (rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255))
        if index % 2:
            draw.ellipse([x0, y0, x0 + width, y0 + height], fill=fill)
        else:
            draw.rectangle([x0, y0, x0 + width, y0 + height], fill=fill)
    image.save(path, quality=92)
    return path


def make_candidate(
    provider: str,
    url: str,
    *,
    title: str = "Axolotl",
    license_ok: bool = True,
    media_type: MediaType = MediaType.IMAGE,
    source_page: str | None = None,
) -> MediaCandidate:
    status = LicenseStatus.VERIFIED if license_ok else LicenseStatus.UNVERIFIED
    return MediaCandidate(
        candidate_id=stable_id(provider, url),
        provider=provider,
        media_type=media_type,
        title=title,
        media_url=url,
        preview_url=None,
        source_page_url=source_page or "https://example.org/page",
        width=1280,
        height=720,
        license_name="CC0" if license_ok else None,
        license_url="https://creativecommons.org/publicdomain/zero/1.0/" if license_ok else None,
        license_status=status,
        license_info=LicenseInfo(
            license_name="CC0" if license_ok else None,
            status=status,
            reason="test fixture",
        ),
    )


class FakeProvider:
    def __init__(
        self, name: str, candidates: list[MediaCandidate], *, error: Exception | None = None
    ):
        self.name = name
        self.candidates = candidates
        self.error = error
        self.calls = 0

    async def search(self, query, *, limit, media_type=None):  # type: ignore[no-untyped-def]
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.candidates[:limit]


@pytest.fixture
def patched_downloads(monkeypatch, tmp_path):
    """Replace network downloads with local file copies keyed by URL."""
    mapping: dict[str, Path] = {}

    async def fake_download(self, url, *, media_type, max_bytes=None, expected_mime=None):
        source = mapping[url]
        target = Path(self.temp_dir) / source.name
        shutil.copy(source, target)
        return DownloadResult(
            path=target,
            url=url,
            mime_type="image/jpeg",
            size_bytes=target.stat().st_size,
            sha256=sha256_of(target),
        )

    monkeypatch.setattr(SafeDownloader, "download", fake_download)
    return mapping


def run_pipeline(config, options, providers, engine):
    return Phase1Pipeline(config, options, providers=providers, engine=engine)


async def test_multiple_providers_are_combined(config, tmp_path, patched_downloads):
    good1 = make_image(tmp_path, "good1.jpg", 1)
    good2 = make_image(tmp_path, "good2.jpg", 2)
    url1 = f"https://example.org/{uuid.uuid4().hex}.jpg"
    url2 = f"https://example.org/{uuid.uuid4().hex}.jpg"
    patched_downloads.update({url1: good1, url2: good2})

    providers = {
        "wikimedia": FakeProvider("wikimedia", [make_candidate("wikimedia", url1)]),
        "openverse": FakeProvider("openverse", [make_candidate("openverse", url2)]),
    }
    engine = StubEmbeddingEngine(
        subject_terms=SUBJECT_TERMS,
        image_vectors={"good1.jpg": unit(0), "good2.jpg": unit(0)},
    )
    pipeline = run_pipeline(
        config,
        PipelineOptions(
            topic="How axolotls regenerate their limbs", category="Animals", max_results=5
        ),
        providers,
        engine,
    )
    report, run_dir = await pipeline.run()

    assert report.counts["accepted"] == 2
    assert {p.provider for p in report.provider_stats if p.status == "ok"} >= {
        "wikimedia",
        "openverse",
    }
    assert all(c.subject_status.value == "verified" for c in report.accepted)
    assert all(c.final_score and c.final_score > 0.8 for c in report.accepted)
    assert (run_dir / "report.html").exists()
    assert (run_dir / "accepted_media.json").exists()
    assert (run_dir / "accepted").is_dir()


async def test_provider_failure_is_isolated(config, tmp_path, patched_downloads):
    image = make_image(tmp_path, "good1.jpg", 3)
    url = "https://example.org/good.jpg"
    patched_downloads[url] = image
    providers = {
        "wikimedia": FakeProvider("wikimedia", [make_candidate("wikimedia", url)]),
        "openverse": FakeProvider("openverse", [], error=ProviderError("boom")),
        "nasa": FakeProvider("nasa", [], error=TimeoutError("slow")),
    }
    engine = StubEmbeddingEngine(subject_terms=SUBJECT_TERMS, image_vectors={"good1.jpg": unit(0)})
    pipeline = run_pipeline(
        config,
        PipelineOptions(
            topic="How axolotls regenerate their limbs", category="Animals", max_results=3
        ),
        providers,
        engine,
    )
    report, _ = await pipeline.run()

    assert report.counts["accepted"] == 1
    statuses = {p.provider: p.status for p in report.provider_stats}
    assert statuses["wikimedia"] == "ok"
    assert statuses["openverse"] == "failed"
    assert statuses["nasa"] == "failed"


async def test_duplicate_across_providers_keeps_one(config, tmp_path, patched_downloads):
    image = make_image(tmp_path, "same.jpg", 4)
    url_a = "https://a.example.org/x.jpg"
    url_b = "https://b.example.org/y.jpg"
    patched_downloads.update({url_a: image, url_b: image})
    providers = {
        "wikimedia": FakeProvider("wikimedia", [make_candidate("wikimedia", url_a)]),
        "openverse": FakeProvider("openverse", [make_candidate("openverse", url_b)]),
    }
    engine = StubEmbeddingEngine(subject_terms=SUBJECT_TERMS, image_vectors={"same.jpg": unit(0)})
    pipeline = run_pipeline(
        config,
        PipelineOptions(
            topic="How axolotls regenerate their limbs", category="Animals", max_results=5
        ),
        providers,
        engine,
    )
    report, _ = await pipeline.run()

    assert report.counts["accepted"] == 1
    duplicates = [c for c in report.rejected if "duplicate" in (c.rejection_reasons or [])]
    assert len(duplicates) == 1
    assert duplicates[0].duplicate_of is not None


async def test_missing_license_rejected(config, tmp_path, patched_downloads):
    image = make_image(tmp_path, "good1.jpg", 5)
    url = "https://example.org/unlicensed.jpg"
    patched_downloads[url] = image
    providers = {
        "wikimedia": FakeProvider("wikimedia", [make_candidate("wikimedia", url, license_ok=False)])
    }
    engine = StubEmbeddingEngine(subject_terms=SUBJECT_TERMS)
    pipeline = run_pipeline(
        config,
        PipelineOptions(topic="How axolotls regenerate their limbs", category="Animals"),
        providers,
        engine,
    )
    report, _ = await pipeline.run()
    assert report.counts["accepted"] == 0
    assert any("license_unknown" in (c.rejection_reasons or []) for c in report.rejected)


async def test_corrupted_media_rejected(config, tmp_path, patched_downloads, corrupted_image):
    good = make_image(tmp_path, "good1.jpg", 6)
    url_good = "https://example.org/good.jpg"
    url_bad = "https://example.org/bad.jpg"
    patched_downloads.update({url_good: good, url_bad: corrupted_image})
    providers = {
        "wikimedia": FakeProvider(
            "wikimedia",
            [
                make_candidate("wikimedia", url_good),
                make_candidate("wikimedia", url_bad, title="broken"),
            ],
        )
    }
    engine = StubEmbeddingEngine(subject_terms=SUBJECT_TERMS, image_vectors={"good1.jpg": unit(0)})
    pipeline = run_pipeline(
        config,
        PipelineOptions(topic="How axolotls regenerate their limbs", category="Animals"),
        providers,
        engine,
    )
    report, _ = await pipeline.run()
    assert report.counts["accepted"] == 1
    assert any(
        c.rejection_reason in {"corrupted_media", "download_failed"} for c in report.rejected
    )


async def test_incorrect_subject_is_rejected(config, tmp_path, patched_downloads):
    good = make_image(tmp_path, "good1.jpg", 7)
    wrong = make_image(tmp_path, "wrong1.jpg", 8)
    url_good = "https://example.org/axolotl.jpg"
    url_wrong = "https://example.org/salamander.jpg"
    patched_downloads.update({url_good: good, url_wrong: wrong})
    providers = {
        "wikimedia": FakeProvider(
            "wikimedia",
            [
                make_candidate("wikimedia", url_good, title="Axolotl"),
                make_candidate("wikimedia", url_wrong, title="Tiger salamander"),
            ],
        )
    }
    engine = StubEmbeddingEngine(
        subject_terms=SUBJECT_TERMS,
        image_vectors={"good1.jpg": unit(0), "wrong1.jpg": unit(1)},
    )
    pipeline = run_pipeline(
        config,
        PipelineOptions(topic="How axolotls regenerate their limbs", category="Animals"),
        providers,
        engine,
    )
    report, _ = await pipeline.run()
    assert report.counts["accepted"] == 1
    assert report.accepted[0].title == "Axolotl"
    mismatched = [c for c in report.rejected if "subject_mismatch" in (c.rejection_reasons or [])]
    assert mismatched and mismatched[0].title == "Tiger salamander"


async def test_insufficient_media_does_not_lower_gates(config, tmp_path, patched_downloads):
    wrong = make_image(tmp_path, "wrong1.jpg", 9)
    url = "https://example.org/wrong.jpg"
    patched_downloads[url] = wrong
    providers = {
        "wikimedia": FakeProvider("wikimedia", [make_candidate("wikimedia", url, title="Newt")])
    }
    engine = StubEmbeddingEngine(subject_terms=SUBJECT_TERMS, image_vectors={"wrong1.jpg": unit(1)})
    pipeline = run_pipeline(
        config,
        PipelineOptions(
            topic="How axolotls regenerate their limbs", category="Animals", max_results=5
        ),
        providers,
        engine,
    )
    report, _ = await pipeline.run()
    assert report.counts["accepted"] == 0
    assert report.insufficient_media is True
    assert (
        report.thresholds["semantic_relevance_min"] == config.scoring.gates.semantic_relevance_min
    )
    assert any("Gates were not lowered" in w for w in report.warnings)


async def test_excluded_subject_rejected(config, tmp_path, patched_downloads):
    good = make_image(tmp_path, "good1.jpg", 10)
    excluded = make_image(tmp_path, "leopard1.jpg", 11)
    url_good = "https://example.org/good.jpg"
    url_excluded = "https://example.org/leopard.jpg"
    patched_downloads.update({url_good: good, url_excluded: excluded})
    providers = {
        "wikimedia": FakeProvider(
            "wikimedia",
            [
                make_candidate("wikimedia", url_good, title="Axolotl"),
                make_candidate("wikimedia", url_excluded, title="Leopard portrait"),
            ],
        )
    }
    engine = StubEmbeddingEngine(
        subject_terms=SUBJECT_TERMS,
        image_vectors={"good1.jpg": unit(0), "leopard1.jpg": unit(0)},
    )
    pipeline = run_pipeline(
        config,
        PipelineOptions(
            topic="How axolotls regenerate their limbs",
            category="Animals",
            excluded=["leopard"],
        ),
        providers,
        engine,
    )
    report, _ = await pipeline.run()
    assert report.counts["accepted"] == 1
    assert any("excluded_subject" in (c.rejection_reasons or []) for c in report.rejected)


async def test_identity_uncertainty_goes_to_uncertain_bucket(config, tmp_path, patched_downloads):
    image = make_image(tmp_path, "partial1.jpg", 12)
    url = "https://example.org/partial.jpg"
    patched_downloads[url] = image
    # Widen the normalization so a mid-range similarity is not saturated, and
    # raise the margin scale so the subject score lands below the identity gate.
    config.scoring.normalization.clip_similarity.min = 0.0
    config.scoring.normalization.clip_similarity.max = 1.0
    config.scoring.normalization.margin_scale = 0.5
    config.scoring.gates.identity_sensitive_subject_min = 0.95

    providers = {
        "wikimedia": FakeProvider(
            "wikimedia", [make_candidate("wikimedia", url, title="Unclear axolotl")]
        )
    }
    engine = StubEmbeddingEngine(
        subject_terms=SUBJECT_TERMS,
        image_vectors={"partial1.jpg": blended(0, 1, weight=0.6)},
    )
    pipeline = run_pipeline(
        config,
        PipelineOptions(topic="How axolotls regenerate their limbs", category="Animals"),
        providers,
        engine,
    )
    report, _ = await pipeline.run()
    assert report.counts["accepted"] == 0
    assert report.counts["uncertain"] == 1
    assert report.uncertain[0].subject_status.value in {"uncertain", "mismatch"}


async def test_model_failure_is_fatal(config, tmp_path):
    config.settings.vision.model_dir = str(tmp_path / "missing-model")
    providers = {"wikimedia": FakeProvider("wikimedia", [])}
    pipeline = Phase1Pipeline(
        config,
        PipelineOptions(
            topic="How axolotls regenerate their limbs", category="Animals", offline=True
        ),
        providers=providers,
    )
    with pytest.raises(ModelError):
        await pipeline.run()


async def test_reports_and_database_are_written(config, tmp_path, patched_downloads):
    image = make_image(tmp_path, "good1.jpg", 13)
    url = "https://example.org/good.jpg"
    patched_downloads[url] = image
    providers = {"wikimedia": FakeProvider("wikimedia", [make_candidate("wikimedia", url)])}
    engine = StubEmbeddingEngine(subject_terms=SUBJECT_TERMS, image_vectors={"good1.jpg": unit(0)})
    pipeline = run_pipeline(
        config,
        PipelineOptions(topic="How axolotls regenerate their limbs", category="Animals"),
        providers,
        engine,
    )
    report, run_dir = await pipeline.run()

    for name in (
        "report.json",
        "report.html",
        "accepted_media.json",
        "rejected_media.json",
        "uncertain_media.json",
        "provider_stats.json",
        "performance.json",
        "execution.log",
    ):
        assert (run_dir / name).exists(), name

    assert report.performance.total_seconds is not None
    assert report.performance.peak_rss_mb is not None
    assert config.database_path.exists()

    import sqlite3

    with sqlite3.connect(config.database_path) as connection:
        rows = connection.execute("SELECT run_id, status FROM runs").fetchall()
    assert rows and rows[0][1] in {"completed", "insufficient_media"}


async def test_empty_provider_stops_after_three_queries(config):
    provider = FakeProvider("cleveland", [])
    pipeline = Phase1Pipeline(
        config,
        PipelineOptions(topic="How axolotls regenerate their limbs", category="Animals"),
        providers={"cleveland": provider},
        engine=StubEmbeddingEngine(subject_terms=SUBJECT_TERMS),
    )
    queries = [
        __import__("core.schemas", fromlist=["SearchQuery"]).SearchQuery(text=f"query {i}")
        for i in range(8)
    ]
    result = await pipeline._search_provider("cleveland", provider, queries, budget=20)
    assert provider.calls == 3
    assert result.candidates == []
    assert result.stats.queries_sent == 3


async def test_provenance_gate_downgrades_generic_historical_illustration(
    config, tmp_path, patched_downloads
):
    generic = make_image(tmp_path, "generic.jpg", 21)
    authentic = make_image(tmp_path, "authentic.jpg", 22)
    url_generic = "https://example.org/generic-manuscript.jpg"
    url_authentic = "https://example.org/dancing-mania.jpg"
    patched_downloads.update({url_generic: generic, url_authentic: authentic})
    providers = {
        "wikimedia": FakeProvider(
            "wikimedia",
            [
                make_candidate(
                    "wikimedia",
                    url_generic,
                    title="Medieval manuscript of a crowd",
                ),
                make_candidate(
                    "wikimedia",
                    url_authentic,
                    title="Dancing mania engraving 1518",
                ),
            ],
        )
    }
    engine = StubEmbeddingEngine(
        subject_terms=("dancing", "plague"),
        image_vectors={"generic.jpg": unit(0), "authentic.jpg": unit(0)},
    )
    report, _ = await Phase1Pipeline(
        config,
        PipelineOptions(topic="The dancing plague of 1518", category="Stories", max_results=5),
        providers=providers,
        engine=engine,
    ).run()

    # Both look correct to CLIP; only the metadata-corroborated one is accepted.
    assert report.counts["accepted"] == 1
    assert report.accepted[0].title == "Dancing mania engraving 1518"
    assert report.accepted[0].provenance.status.value == "authentic"
    uncertain = [c for c in report.uncertain if c.title == "Medieval manuscript of a crowd"]
    assert uncertain and uncertain[0].provenance.status.value == "generic_context"
    assert "provenance_unverified" in (uncertain[0].rejection_reasons or [])
    assert report.provenance_summary.get("authentic") == 1
    assert report.provenance_summary.get("generic_context") == 1


async def test_provenance_gate_rejects_unrelated_metadata(config, tmp_path, patched_downloads):
    image = make_image(tmp_path, "party.jpg", 23)
    url = "https://example.org/dance-party.jpg"
    patched_downloads[url] = image
    providers = {
        "wikimedia": FakeProvider(
            "wikimedia",
            [make_candidate("wikimedia", url, title="Modern dance party in a nightclub")],
        )
    }
    engine = StubEmbeddingEngine(
        subject_terms=("dancing", "plague"), image_vectors={"party.jpg": unit(0)}
    )
    report, _ = await Phase1Pipeline(
        config,
        PipelineOptions(topic="The dancing plague of 1518", category="Stories"),
        providers=providers,
        engine=engine,
    ).run()
    assert report.counts["accepted"] == 0
    assert any("provenance_mismatch" in (c.rejection_reasons or []) for c in report.rejected)


async def test_api_only_skips_web_discovery(config, tmp_path, patched_downloads):
    image = make_image(tmp_path, "good1.jpg", 24)
    url = "https://example.org/good.jpg"
    patched_downloads[url] = image
    providers = {
        "wikimedia": FakeProvider("wikimedia", [make_candidate("wikimedia", url)]),
        "web:pixnio": FakeProvider("web:pixnio", [make_candidate("web:pixnio", url)]),
    }
    engine = StubEmbeddingEngine(subject_terms=SUBJECT_TERMS, image_vectors={"good1.jpg": unit(0)})
    report, _ = await Phase1Pipeline(
        config,
        PipelineOptions(
            topic="How axolotls regenerate their limbs",
            category="Animals",
            disable_web_discovery=True,
        ),
        providers=providers,
        engine=engine,
    ).run()
    assert all(not stat.provider.startswith("web:") for stat in report.provider_stats)
    assert any("web discovery disabled" in warning for warning in report.warnings)
    assert set(report.discovery_summary) == {"media_api"}


async def test_long_video_uses_bounded_segment(config, tmp_path, monkeypatch, sample_video):
    url = "https://example.org/long-video.mp4"
    candidate = make_candidate("wikimedia", url, media_type=MediaType.VIDEO, title="Axolotl")
    candidate.duration = 600.0
    captured: dict[str, float] = {}

    async def fake_segment(
        downloader, segment_url, *, out_dir, start_s, duration_s, max_bytes, timeout_s=180
    ):
        captured.update(start_s=start_s, duration_s=duration_s, max_bytes=max_bytes)
        target = Path(out_dir) / "segment.mp4"
        shutil.copy(sample_video, target)
        return SegmentResult(
            path=target,
            url=segment_url,
            sha256=sha256_of(target),
            size_bytes=target.stat().st_size,
            mime_type="video/mp4",
            start_s=start_s,
            requested_seconds=duration_s,
        )

    monkeypatch.setattr("core.pipeline.extract_http_segment", fake_segment)
    providers = {"wikimedia": FakeProvider("wikimedia", [candidate])}
    engine = StubEmbeddingEngine(subject_terms=SUBJECT_TERMS)
    report, _ = await Phase1Pipeline(
        config,
        PipelineOptions(
            topic="How axolotls regenerate their limbs",
            category="Animals",
            media_type="video",
            max_results=3,
        ),
        providers=providers,
        engine=engine,
    ).run()

    assert captured["duration_s"] == config.settings.download.video_segment_seconds
    analyzed = [c for c in report.accepted + report.uncertain + report.rejected if c.local_path]
    assert analyzed
    assert analyzed[0].original_duration == 600.0
    assert analyzed[0].analysis_window_seconds is not None
    assert analyzed[0].analysis_window_seconds <= 2.5


async def test_pipeline_timeout_is_enforced(config, monkeypatch):
    pipeline = Phase1Pipeline(
        config,
        PipelineOptions(topic="How axolotls regenerate their limbs", category="Animals"),
        providers={"wikimedia": FakeProvider("wikimedia", [])},
        engine=StubEmbeddingEngine(subject_terms=SUBJECT_TERMS),
    )
    object.__setattr__(pipeline.limits, "pipeline_timeout_minutes", 0.0005)

    async def slow(_started: float) -> None:
        await asyncio.sleep(5)

    monkeypatch.setattr(pipeline, "_run_pipeline", slow)
    with pytest.raises(PipelineError, match="exceeded"):
        await pipeline.run()


async def test_preview_download_budget_is_enforced(config, tmp_path, patched_downloads):
    good1 = make_image(tmp_path, "cap1.jpg", 11)
    good2 = make_image(tmp_path, "cap2.jpg", 12)
    url1 = f"https://example.org/{uuid.uuid4().hex}.jpg"
    url2 = f"https://example.org/{uuid.uuid4().hex}.jpg"
    patched_downloads.update({url1: good1, url2: good2})
    config.settings.limits.max_preview_downloads = 1

    providers = {
        "wikimedia": FakeProvider("wikimedia", [make_candidate("wikimedia", url1)]),
        "openverse": FakeProvider("openverse", [make_candidate("openverse", url2)]),
    }
    engine = StubEmbeddingEngine(
        subject_terms=SUBJECT_TERMS,
        image_vectors={"cap1.jpg": unit(0), "cap2.jpg": unit(0)},
    )
    report, _ = await Phase1Pipeline(
        config,
        PipelineOptions(
            topic="How axolotls regenerate their limbs", category="Animals", max_results=5
        ),
        providers=providers,
        engine=engine,
    ).run()

    assert report.counts["candidates"] == 1
    assert any("max_preview_downloads" in warning for warning in report.warnings)
