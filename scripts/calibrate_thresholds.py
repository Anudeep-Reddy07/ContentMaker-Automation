"""Derive CLIP normalization bounds and acceptance thresholds from labelled data.

Method (documented so it can be audited):

1. Labelled images are scored with the *same* prompt construction the pipeline
   uses (topic prompts, subject prompts, confusable negatives).
2. ``normalization.clip_similarity.min`` is set to the median topic similarity of
   labelled negatives, and ``max`` to the 75th percentile of labelled positives.
   This mapping is monotonic, not a probability.
3. ``gates.semantic_relevance_min`` is the mapped value of the 10th percentile of
   positive topic similarities (it tolerates a small false-rejection rate).
4. ``gates.subject_min`` / ``identity_sensitive_subject_min`` are chosen by
   maximising balanced accuracy (TPR - FPR) over a grid of subject scores on the
   labelled positives vs confusable negatives.
5. Nothing is written unless both classes have samples. The calibration block in
   ``config/scoring.yaml`` records the date, sample count and method.

Usage:
    uv run python -m scripts.calibrate_thresholds --download
    uv run python -m scripts.calibrate_thresholds --no-write
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import httpx
import numpy as np
import yaml

from core.config import Config, load_config
from core.logging import configure_logging, get_logger
from database.connection import Database
from database.repository import Repository
from discovery.query_builder import build_query_plan
from vision.embeddings import EmbeddingEngine
from vision.model_manager import ClipModelManager
from vision.semantic_scorer import PromptSet, SemanticScorer

logger = get_logger("scripts.calibrate_thresholds")

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "tests" / "fixtures" / "calibration_manifest.yaml"
TARGET_DIR = ROOT / "data" / "calibration"
COMMONS_API = "https://commons.wikimedia.org/w/api.php"
MIN_SAMPLES_PER_CLASS = 4


@dataclass
class Sample:
    topic: str
    category: str | None
    subject: str | None
    label: str  # positive | negative
    file_title: str
    local_path: Path | None = None


def load_manifest(path: Path) -> list[Sample]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    samples: list[Sample] = []
    for entry in data.get("samples", []):
        local = entry.get("local")
        local_path = (ROOT / local) if local else None
        if local_path is None:
            candidate = TARGET_DIR / local_name(entry["file"])
            if candidate.exists():
                local_path = candidate
        samples.append(
            Sample(
                topic=entry["topic"],
                category=entry.get("category"),
                subject=entry.get("subject"),
                label=entry["label"],
                file_title=entry["file"],
                local_path=local_path,
            )
        )
    return samples


def local_name(title: str) -> str:
    digest = hashlib.sha256(title.encode()).hexdigest()[:12]
    safe = re.sub(r"[^A-Za-z0-9]+", "-", title.replace("File:", "")).strip("-")[:50]
    return f"{safe}-{digest}.jpg"


async def download_samples(samples: list[Sample], config: Config) -> int:
    """Resolve Commons metadata in batches and download each file politely.

    The MediaWiki API rate-limits aggressive clients, so titles are resolved in
    batches with a delay and 429 responses are honoured rather than retried
    blindly.
    """
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    missing = [s for s in samples if s.local_path is None or not s.local_path.exists()]
    if not missing:
        return 0

    by_title = {sample.file_title: sample for sample in missing}
    titles = list(by_title)
    downloaded = 0
    metadata: dict[str, dict] = {}

    async with httpx.AsyncClient(
        headers={"User-Agent": config.settings.app.user_agent}, follow_redirects=True
    ) as client:
        for start in range(0, len(titles), 10):
            batch = titles[start : start + 10]
            params = {
                "action": "query",
                "format": "json",
                "formatversion": "2",
                "titles": "|".join(batch),
                "prop": "imageinfo",
                "iiprop": "url|size|mime",
                "iiurlwidth": "1024",
            }
            payload = await _get_json_with_backoff(client, COMMONS_API, params)
            for page in (payload or {}).get("query", {}).get("pages", []):
                if "imageinfo" in page:
                    metadata[page.get("title", "")] = page["imageinfo"][0]
            await asyncio.sleep(1.0)

        for title, sample in by_title.items():
            info = metadata.get(title)
            if not info:
                logger.warning("no imageinfo for %s", title)
                continue
            url = info.get("thumburl") or info.get("url")
            if not url:
                continue
            target = TARGET_DIR / local_name(title)
            try:
                async with client.stream("GET", url) as download:
                    download.raise_for_status()
                    with target.open("wb") as handle:
                        async for chunk in download.aiter_bytes(1 << 16):
                            handle.write(chunk)
            except httpx.HTTPError as exc:
                logger.warning("download failed for %s: %s", title, exc)
                continue
            if target.stat().st_size < 5000:
                logger.warning("downloaded file too small for %s", title)
                target.unlink(missing_ok=True)
                continue
            sample.local_path = target
            downloaded += 1
            logger.info("downloaded %s", target.name)
            await asyncio.sleep(0.4)

    for sample in samples:
        if sample.local_path is None:
            candidate = TARGET_DIR / local_name(sample.file_title)
            if candidate.exists():
                sample.local_path = candidate
    return downloaded


async def _get_json_with_backoff(
    client: httpx.AsyncClient, url: str, params: dict, attempts: int = 4
) -> dict | None:
    for attempt in range(attempts):
        try:
            response = await client.get(url, params=params, timeout=30.0)
        except httpx.HTTPError as exc:
            logger.warning("metadata request failed (%s); retrying", exc)
            await asyncio.sleep(2**attempt)
            continue
        if response.status_code == 429:
            retry_after = response.headers.get("retry-after")
            delay = float(retry_after) if retry_after and retry_after.isdigit() else 2**attempt
            logger.warning("rate limited by Commons; waiting %.1fs", delay)
            await asyncio.sleep(min(delay, 30))
            continue
        if response.status_code >= 400:
            logger.warning("metadata request failed: HTTP %s", response.status_code)
            return None
        try:
            return response.json()
        except ValueError:
            return None
    return None


def score_samples(samples: list[Sample], engine: EmbeddingEngine, config: Config) -> list[dict]:
    rows: list[dict] = []
    by_topic: dict[str, list[Sample]] = {}
    for sample in samples:
        if sample.local_path and sample.local_path.exists():
            by_topic.setdefault(sample.topic, []).append(sample)

    for topic, group in by_topic.items():
        first = group[0]
        plan = build_query_plan(
            topic=topic,
            vocabulary=config.vocabulary,
            category=first.category,
            subject=first.subject,
        )
        prompts = PromptSet.build(engine, plan)
        scorer = SemanticScorer(config.scoring, prompts)
        items = [(s.local_path, str(s.local_path)) for s in group]  # type: ignore[arg-type]
        embeddings = engine.encode_images(items)
        for sample, embedding in zip(group, embeddings, strict=False):
            assessment = scorer.assess(embedding, identity_sensitive=plan.identity_sensitive)
            rows.append(
                {
                    "topic": topic,
                    "label": sample.label,
                    "file": sample.file_title,
                    "local": str(sample.local_path),
                    "topic_sim": assessment.clip_topic_similarity,
                    "subject_sim": assessment.clip_subject_similarity,
                    "negative_sim": assessment.clip_negative_similarity,
                    "margin": assessment.subject_margin,
                    "semantic_score": assessment.semantic_score,
                    "subject_score": assessment.subject_score,
                }
            )
    return rows


def derive(rows: list[dict], scoring) -> dict:
    positives = [r for r in rows if r["label"] == "positive"]
    negatives = [r for r in rows if r["label"] == "negative"]
    if len(positives) < MIN_SAMPLES_PER_CLASS or len(negatives) < MIN_SAMPLES_PER_CLASS:
        raise SystemExit(
            f"Not enough labelled samples (positives={len(positives)}, negatives={len(negatives)}); "
            f"need at least {MIN_SAMPLES_PER_CLASS} per class."
        )

    pos_topic = np.array([r["topic_sim"] for r in positives])
    neg_topic = np.array([r["topic_sim"] for r in negatives])
    pos_subject = np.array([r["subject_score"] for r in positives])
    neg_subject = np.array([r["subject_score"] for r in negatives])
    pos_margin = np.array([r["margin"] for r in positives])

    lower = float(np.median(neg_topic))
    upper = float(np.percentile(pos_topic, 75))
    if upper <= lower + 0.01:
        upper = lower + 0.01
    span = upper - lower

    def scale(value: float) -> float:
        return float(np.clip((value - lower) / span, 0.0, 1.0))

    semantic_gate = round(scale(float(np.percentile(pos_topic, 10))), 3)

    grid = np.linspace(0.05, 0.95, 91)
    gains = []
    for threshold in grid:
        tpr = float((pos_subject >= threshold).mean())
        fpr = float((neg_subject >= threshold).mean())
        gains.append(tpr - fpr)
    best_gain = max(gains)
    best_thresholds = [
        float(t) for t, gain in zip(grid, gains, strict=True) if gain >= best_gain - 1e-9
    ]

    # If the two classes are fully separable, use the middle of the gap instead
    # of the first threshold that happens to separate them.
    if pos_subject.min() > neg_subject.max():
        subject_gate = float((pos_subject.min() + neg_subject.max()) / 2)
    else:
        subject_gate = float(np.median(best_thresholds))
    subject_gate = round(float(np.clip(subject_gate, 0.05, 0.95)), 3)
    best = (best_gain, subject_gate)

    return {
        "clip_min": round(lower, 4),
        "clip_max": round(upper, 4),
        "semantic_relevance_min": semantic_gate,
        "subject_min": subject_gate,
        "identity_sensitive_subject_min": subject_gate,
        "subject_margin_min": round(max(0.0, float(np.percentile(pos_margin, 5))), 4),
        "balanced_accuracy_gain": round(best[0], 3),
        "positives": len(positives),
        "negatives": len(negatives),
        "positive_topic_p10": round(float(np.percentile(pos_topic, 10)), 4),
        "negative_topic_median": round(float(np.median(neg_topic)), 4),
        "positive_subject_median": round(float(np.median(pos_subject)), 4),
        "negative_subject_median": round(float(np.median(neg_subject)), 4),
    }


def update_scoring_yaml(path: Path, derived: dict, method: str) -> None:
    text = path.read_text(encoding="utf-8")
    replacements = {
        r"^(\s*semantic_relevance_min:\s*).*$": derived["semantic_relevance_min"],
        r"^(\s*subject_min:\s*).*$": derived["subject_min"],
        r"^(\s*subject_margin_min:\s*).*$": derived["subject_margin_min"],
        r"^(\s*identity_sensitive_subject_min:\s*).*$": derived["identity_sensitive_subject_min"],
        r"^(\s*min:\s*)0\.\d+$": derived["clip_min"],
        r"^(\s*max:\s*)0\.\d+$": derived["clip_max"],
    }
    for pattern, value in replacements.items():
        text = re.sub(pattern, lambda m, v=value: f"{m.group(1)}{v}", text, count=1, flags=re.M)

    now = datetime.now(UTC).date().isoformat()
    text = re.sub(
        r"^(\s*source:\s*).*$", lambda m: f"{m.group(1)}calibrated", text, count=1, flags=re.M
    )
    text = re.sub(
        r"^(\s*status:\s*).*$", lambda m: f"{m.group(1)}calibrated", text, count=1, flags=re.M
    )
    text = re.sub(
        r"^(\s*derived_at:\s*).*$", lambda m: f"{m.group(1)}{now}", text, count=1, flags=re.M
    )
    text = re.sub(
        r"^(\s*samples:\s*).*$",
        lambda m: f"{m.group(1)}{derived['positives'] + derived['negatives']}",
        text,
        count=1,
        flags=re.M,
    )
    text = re.sub(
        r"^(\s*method:\s*).*$",
        lambda m: f"{m.group(1)}{json.dumps(method)}",
        text,
        count=1,
        flags=re.M,
    )
    notes = (
        f"Calibrated on {derived['positives']} positive and {derived['negatives']} confusable-negative "
        f"images; semantic gate from positive p10 topic similarity; subject gate from balanced "
        f"accuracy (gain {derived['balanced_accuracy_gain']})."
    )
    text = re.sub(
        r"^(\s*notes:\s*).*$",
        lambda m: f"{m.group(1)}{json.dumps(notes)}",
        text,
        count=1,
        flags=re.M,
    )
    path.write_text(text, encoding="utf-8")


async def run_async(args: argparse.Namespace) -> int:
    config = load_config()
    configure_logging(config.settings.app.log_level)
    samples = load_manifest(args.manifest)
    if args.download:
        downloaded = await download_samples(samples, config)
        logger.info("downloaded %d calibration images", downloaded)

    available = [s for s in samples if s.local_path and s.local_path.exists()]
    if len(available) < 2 * MIN_SAMPLES_PER_CLASS:
        print(
            f"Only {len(available)} calibration images are present in {TARGET_DIR}. "
            "Run with --download first."
        )
        return 2

    manager = ClipModelManager(config.settings, model_dir=config.model_dir)
    manager.ensure_files(download=not args.offline)
    db = Database(config.database_path)
    engine = EmbeddingEngine(config.settings, manager, repository=Repository(db))

    rows = score_samples(available, engine, config)
    derived = derive(rows, config.scoring)

    report_dir = config.output_dir / "calibration"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "calibration_samples.json").write_text(
        json.dumps(rows, indent=2), encoding="utf-8"
    )
    (report_dir / "calibration_derived.json").write_text(
        json.dumps(derived, indent=2), encoding="utf-8"
    )

    method = (
        "clip bounds: median negative topic similarity -> p75 positive topic similarity; "
        "semantic gate: mapped positive p10; subject gate: max(TPR-FPR) over labelled samples"
    )
    if args.write:
        update_scoring_yaml(ROOT / "config" / "scoring.yaml", derived, method)
        logger.info("updated config/scoring.yaml with calibrated thresholds")

    db.close()
    print(json.dumps(derived, indent=2))
    print(f"reports: {report_dir}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Calibrate CLIP thresholds on labelled samples")
    parser.add_argument(
        "--download", action="store_true", help="download missing calibration images"
    )
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--write", action="store_true", default=True)
    parser.add_argument("--no-write", dest="write", action="store_false")
    parser.add_argument(
        "--offline", action="store_true", help="fail instead of downloading the model"
    )
    return parser


if __name__ == "__main__":
    raise SystemExit(asyncio.run(run_async(build_parser().parse_args())))
