"""Real-world benchmark runner.

Runs the Phase 1 pipeline over ``tests/benchmark_topics.yaml`` (optionally split
into batches), records per-topic metrics, and writes a manually reviewable
report plus a labelling sheet.

Precision@K is only reported when ground-truth labels exist for the returned
candidates; otherwise it is explicitly marked as pending.

Usage:
    uv run python -m scripts.benchmark --all
    uv run python -m scripts.benchmark --group 1 --groups 3 --media-type image
    uv run python -m scripts.benchmark --topics "Mantis shrimp,Cheetah versus leopard"
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path

import yaml

from core.config import load_config
from core.exceptions import ModelError
from core.logging import configure_logging, get_logger
from core.pipeline import Phase1Pipeline, PipelineOptions
from core.schemas import RunReport

logger = get_logger("scripts.benchmark")

ROOT = Path(__file__).resolve().parent.parent
TOPICS_PATH = ROOT / "tests" / "benchmark_topics.yaml"
LABELS_PATH = ROOT / "tests" / "fixtures" / "benchmark_labels.yaml"


def load_topics(path: Path) -> list[dict]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return list(data.get("topics", []))


def load_labels(path: Path) -> dict:
    if not path.exists():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return data.get("topics", {}) or {}


def select_topics(topics: list[dict], args: argparse.Namespace) -> list[dict]:
    if args.topics:
        wanted = [t.strip().lower() for t in args.topics.split(",") if t.strip()]
        topics = [t for t in topics if t["topic"].lower() in wanted]
    if args.groups > 1:
        index = max(1, args.group) - 1
        topics = topics[index :: args.groups]
    return topics


def topic_metrics(report: RunReport, elapsed: float, labels: dict) -> dict:
    counts = report.counts
    discovered = sum(s.raw_items for s in report.provider_stats)
    license_rejections = sum(
        count for reason, count in report.gate_summary.items() if reason.startswith("license")
    )
    duplicate_rejections = report.gate_summary.get("duplicate", 0)
    provider_contribution = {
        s.provider: s.candidates_kept for s in report.provider_stats if s.candidates_kept
    }
    metrics = {
        "topic": report.topic,
        "category": report.category,
        "accepted": counts.get("accepted", 0),
        "uncertain": counts.get("uncertain", 0),
        "rejected": counts.get("rejected", 0),
        "candidates_evaluated": counts.get("candidates", 0),
        "discovered": discovered,
        "runtime_s": round(elapsed, 1),
        "peak_rss_mb": report.performance.peak_rss_mb,
        "download_mb": round(report.performance.download_bytes / (1024 * 1024), 1),
        "license_rejection_rate": (
            round(license_rejections / discovered, 3) if discovered else None
        ),
        "duplicate_rate": (
            round(duplicate_rejections / counts.get("candidates", 1), 3)
            if counts.get("candidates")
            else None
        ),
        "provider_contribution": provider_contribution,
        "insufficient_media": report.insufficient_media,
        "gate_summary": report.gate_summary,
        "warnings": report.warnings,
    }
    metrics.update(precision_metrics(report, labels))
    return metrics


def precision_metrics(report: RunReport, labels: dict) -> dict:
    """Precision@5/@10 from manual labels, or explicit pending markers."""
    topic_labels = labels.get(report.topic) or {}
    if not topic_labels:
        return {
            "precision_at_5": None,
            "precision_at_10": None,
            "precision_status": "pending: no ground-truth labels",
            "judged": 0,
        }
    judged = 0
    hits = 0
    for candidate in report.accepted[:5]:
        verdict = lookup_label(candidate, topic_labels)
        if verdict is None:
            continue
        judged += 1
        hits += 1 if verdict else 0
    if judged == 0:
        return {
            "precision_at_5": None,
            "precision_at_10": None,
            "precision_status": "pending: returned candidates not yet labelled",
            "judged": 0,
        }
    precision_at_5 = round(hits / judged, 3)
    return {
        "precision_at_5": precision_at_5,
        "precision_at_10": precision_at_5 if len(report.accepted) < 10 else None,
        "precision_status": f"computed on {judged} labelled candidates",
        "judged": judged,
    }


def lookup_label(candidate, topic_labels: dict) -> bool | None:
    haystacks = [candidate.media_url or "", candidate.source_page_url or "", candidate.title or ""]
    for key, value in topic_labels.items():
        if any(key.lower() in haystack.lower() for haystack in haystacks):
            if isinstance(value, bool):
                return value
            if isinstance(value, dict) and "relevant" in value:
                return bool(value["relevant"])
    return None


async def run_topic(config, topic_cfg: dict, args: argparse.Namespace, labels: dict) -> dict:
    started = time.perf_counter()
    options = PipelineOptions(
        topic=topic_cfg["topic"],
        category=topic_cfg.get("category"),
        subject=topic_cfg.get("subject"),
        max_results=int(args.max_results),
        media_type=args.media_type,
        run_id=None,
    )
    pipeline = Phase1Pipeline(config, options)
    report, run_dir = await pipeline.run()
    elapsed = time.perf_counter() - started
    metrics = topic_metrics(report, elapsed, labels)
    metrics["run_dir"] = str(run_dir)
    metrics["difficulty"] = topic_cfg.get("difficulty")
    metrics["notes"] = topic_cfg.get("notes")
    return metrics


def write_review_sheet(path: Path, results: list[dict], config) -> None:
    """CSV for manual relevance labelling of the highest-ranked candidates."""
    rows: list[dict] = []
    for result in results:
        run_dir = Path(result["run_dir"])
        report_path = run_dir / "report.json"
        if not report_path.exists():
            continue
        report = json.loads(report_path.read_text(encoding="utf-8"))
        for candidate in report.get("accepted", [])[:10]:
            rows.append(
                {
                    "topic": result["topic"],
                    "category": result["category"] or "",
                    "rank": candidate.get("rank"),
                    "provider": candidate.get("provider"),
                    "title": candidate.get("title") or "",
                    "media_url": candidate.get("media_url"),
                    "source_page_url": candidate.get("source_page_url") or "",
                    "final_score": candidate.get("final_score"),
                    "subject_status": candidate.get("subject_status"),
                    "relevant_1_0": "",
                    "correct_subject_1_0": "",
                    "reviewer_notes": "",
                }
            )
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aggregate(results: list[dict]) -> dict:
    if not results:
        return {}
    accepted = [r["accepted"] for r in results]
    runtimes = [r["runtime_s"] for r in results if r["runtime_s"]]
    peaks = [r["peak_rss_mb"] for r in results if r["peak_rss_mb"]]
    with_three = sum(1 for count in accepted if count >= 3)
    licensed = [r for r in results if r.get("discovered")]
    return {
        "topics_run": len(results),
        "topics_with_3plus_accepted": with_three,
        "coverage_ratio": round(with_three / len(results), 3),
        "total_accepted": sum(accepted),
        "mean_accepted": round(statistics.mean(accepted), 2),
        "median_runtime_s": round(statistics.median(runtimes), 1) if runtimes else None,
        "max_runtime_s": max(runtimes) if runtimes else None,
        "max_peak_rss_mb": max(peaks) if peaks else None,
        "mean_license_rejection_rate": (
            round(
                statistics.mean(
                    [
                        r["license_rejection_rate"]
                        for r in licensed
                        if r["license_rejection_rate"] is not None
                    ]
                ),
                3,
            )
            if licensed
            else None
        ),
        "precision_at_5": (
            round(
                statistics.mean(
                    [r["precision_at_5"] for r in results if r.get("precision_at_5") is not None]
                ),
                3,
            )
            if any(r.get("precision_at_5") is not None for r in results)
            else None
        ),
        "precision_status": (
            "computed from labelled candidates"
            if any(r.get("precision_at_5") is not None for r in results)
            else "pending: manual labelling required"
        ),
    }


def write_markdown(
    path: Path, results: list[dict], summary: dict, args: argparse.Namespace
) -> None:
    lines = [
        "# Phase 1 benchmark",
        "",
        f"- generated: {datetime.now(UTC).isoformat(timespec='seconds')}",
        f"- media type: `{args.media_type}`, max results: {args.max_results}",
        f"- topics: {summary.get('topics_run', 0)}",
        "",
        "| topic | category | difficulty | accepted | candidates | runtime | peak RSS | precision@5 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for result in results:
        precision = result.get("precision_at_5")
        lines.append(
            f"| {result['topic']} | {result['category']} | {result.get('difficulty') or ''} "
            f"| {result['accepted']} | {result['candidates_evaluated']} "
            f"| {result['runtime_s']}s | {result['peak_rss_mb']} MB "
            f"| {precision if precision is not None else 'pending'} |"
        )
    lines += [
        "",
        "## Aggregate",
        "",
        f"- topics returning 3+ accepted assets: {summary.get('topics_with_3plus_accepted')}"
        f"/{summary.get('topics_run')} ({summary.get('coverage_ratio')})",
        f"- total accepted: {summary.get('total_accepted')} "
        f"(mean {summary.get('mean_accepted')} per topic)",
        f"- median runtime: {summary.get('median_runtime_s')}s, "
        f"max {summary.get('max_runtime_s')}s",
        f"- max peak RSS: {summary.get('max_peak_rss_mb')} MB",
        f"- mean license rejection rate: {summary.get('mean_license_rejection_rate')}",
        f"- precision@5: {summary.get('precision_status')}",
        "",
        "## Per-topic gate summary",
        "",
    ]
    for result in results:
        gates = ", ".join(f"{k}={v}" for k, v in sorted(result["gate_summary"].items())) or "none"
        lines.append(f"- **{result['topic']}**: {gates}")
        for warning in result.get("warnings") or []:
            lines.append(f"  - warning: {warning}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def evaluate_only(directory: Path, args: argparse.Namespace, config) -> int:
    """Recompute metrics for an existing benchmark directory with current labels."""
    payload_path = directory / "benchmark.json"
    if not payload_path.exists():
        print(f"No benchmark.json in {directory}")
        return 2
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    labels = load_labels(args.labels_file)
    results: list[dict] = []
    for entry in payload.get("topics", []):
        report_path = Path(entry["run_dir"]) / "report.json"
        if not report_path.exists():
            continue
        report = RunReport.model_validate_json(report_path.read_text(encoding="utf-8"))
        metrics = topic_metrics(report, float(entry.get("runtime_s") or 0.0), labels)
        metrics["run_dir"] = entry["run_dir"]
        metrics["difficulty"] = entry.get("difficulty")
        metrics["notes"] = entry.get("notes")
        results.append(metrics)
    if not results:
        print("No run reports found to evaluate.")
        return 2
    summary = aggregate(results)
    summary["failures"] = payload.get("summary", {}).get("failures", [])
    payload["topics"] = results
    payload["summary"] = summary
    payload["evaluated_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    payload_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    write_markdown(directory / "benchmark.md", results, summary, args)
    print(json.dumps({"output_dir": str(directory), "summary": summary}, indent=2))
    return 0


async def run_async(args: argparse.Namespace) -> int:
    config = load_config()
    configure_logging(
        "WARNING" if args.quiet else config.settings.app.log_level,
        secrets=[p.api_key for p in config.providers.providers.values() if p.api_key],
    )
    if args.evaluate_only:
        return evaluate_only(Path(args.evaluate_only), args, config)

    topics = select_topics(load_topics(args.topics_file), args)
    if not topics:
        print("No topics selected.")
        return 2
    labels = load_labels(args.labels_file)

    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    out_dir = config.output_dir / f"benchmark-{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict] = []
    failures: list[dict] = []
    for index, topic_cfg in enumerate(topics, start=1):
        logger.info("benchmark %d/%d: %s", index, len(topics), topic_cfg["topic"])
        try:
            results.append(await run_topic(config, topic_cfg, args, labels))
        except ModelError as exc:
            failures.append({"topic": topic_cfg["topic"], "error": f"model: {exc.message}"})
            break
        except Exception as exc:
            logger.exception("benchmark topic failed: %s", topic_cfg["topic"])
            failures.append({"topic": topic_cfg["topic"], "error": f"{type(exc).__name__}: {exc}"})

    summary = aggregate(results)
    summary["failures"] = failures
    payload = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "arguments": vars(args),
        "summary": summary,
        "topics": results,
    }
    (out_dir / "benchmark.json").write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8"
    )
    write_markdown(out_dir / "benchmark.md", results, summary, args)
    write_review_sheet(out_dir / "review_sheet.csv", results, config)

    print(json.dumps({"output_dir": str(out_dir), "summary": summary}, indent=2))
    return 0 if not failures else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the Phase 1 real-world benchmark")
    parser.add_argument("--all", action="store_true", help="run every benchmark topic")
    parser.add_argument("--topics", default=None, help="comma-separated topic names")
    parser.add_argument("--group", type=int, default=1, help="1-based batch number")
    parser.add_argument("--groups", type=int, default=1, help="total number of batches")
    parser.add_argument("--max-results", default="5", help="maximum accepted results per topic")
    parser.add_argument("--media-type", choices=["image", "video", "both"], default="image")
    parser.add_argument(
        "--evaluate-only",
        default=None,
        help="recompute metrics for an existing benchmark directory using current labels",
    )
    parser.add_argument("--topics-file", type=Path, default=TOPICS_PATH)
    parser.add_argument("--labels-file", type=Path, default=LABELS_PATH)
    parser.add_argument("--quiet", action="store_true")
    return parser


if __name__ == "__main__":
    raise SystemExit(asyncio.run(run_async(build_parser().parse_args())))
