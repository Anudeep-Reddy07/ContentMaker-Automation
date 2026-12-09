"""Real-world benchmark runner.

Runs the Phase 1 pipeline over a topic file (the original 15-topic set, the
held-out set, or the video set), records per-topic metrics, and writes a
manually reviewable report, labelling sheet and contact sheets.

Precision@K and subject accuracy are only reported when ground-truth labels
exist for the returned candidates; otherwise they are explicitly marked as
pending.

Usage:
    uv run python -m scripts.benchmark --all
    uv run python -m scripts.benchmark --topics-file tests/heldout_topics.yaml
    uv run python -m scripts.benchmark --topics-file tests/video_topics.yaml --media-type video
    uv run python -m scripts.benchmark --topics "Mantis shrimp" --api-only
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
from typing import Any

import yaml

from core.config import load_config
from core.exceptions import ModelError
from core.logging import configure_logging, get_logger
from core.pipeline import Phase1Pipeline, PipelineOptions
from core.schemas import RunReport
from scripts.contact_sheet import generate_for_benchmark, generate_for_report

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


def enable_sites(config, spec: str | None) -> list[str]:
    """Enable named, normally-disabled web registry sites for a comparison run."""
    if not spec:
        return []
    wanted = {name.strip() for name in spec.split(",") if name.strip()}
    enabled: list[str] = []
    for site in config.providers.web_registry.sites:
        if site.name in wanted:
            site.enabled = True
            enabled.append(site.name)
    if any(site.enabled and site.render_js for site in config.providers.web_registry.sites):
        config.providers.web_registry.allow_js_rendering = True
    return enabled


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
        "evaluation_set": None,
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
        "discovery_summary": report.discovery_summary,
        "provenance_summary": report.provenance_summary,
        "provenance_sensitive": bool(report.thresholds.get("provenance_sensitive")),
        "insufficient_media": report.insufficient_media,
        "gate_summary": report.gate_summary,
        "warnings": report.warnings,
    }
    metrics.update(precision_metrics(report, labels))
    return metrics


def _label_values(value: Any) -> dict[str, bool] | None:
    if isinstance(value, bool):
        return {"relevant": value, "correct_subject": value}
    if isinstance(value, dict) and "relevant" in value:
        relevant = bool(value["relevant"])
        return {
            "relevant": relevant,
            "correct_subject": bool(value.get("correct_subject", relevant)),
        }
    return None


def lookup_label(candidate, topic_labels: dict) -> dict[str, bool] | None:
    haystacks = [candidate.media_url or "", candidate.source_page_url or "", candidate.title or ""]
    for key, value in topic_labels.items():
        if any(key.lower() in haystack.lower() for haystack in haystacks):
            return _label_values(value)
    return None


def _judge(report: RunReport, topic_labels: dict, limit: int | None = None) -> dict:
    judged = 0
    relevant = 0
    subject = 0
    accepted = report.accepted if limit is None else report.accepted[:limit]
    for candidate in accepted:
        verdict = lookup_label(candidate, topic_labels)
        if verdict is None:
            continue
        judged += 1
        relevant += 1 if verdict["relevant"] else 0
        subject += 1 if verdict["correct_subject"] else 0
    return {"judged": judged, "relevant": relevant, "subject": subject}


def precision_metrics(report: RunReport, labels: dict) -> dict:
    """Precision@5 and subject accuracy from manual labels, or pending markers."""
    topic_labels = labels.get(report.topic) or {}
    if not topic_labels:
        return {
            "precision_at_5": None,
            "precision_all": None,
            "subject_accuracy_at_5": None,
            "subject_accuracy_all": None,
            "precision_status": "pending: no ground-truth labels",
            "judged": 0,
            "accepted_judged": 0,
        }
    top = _judge(report, topic_labels, limit=5)
    every = _judge(report, topic_labels)
    if every["judged"] == 0:
        return {
            "precision_at_5": None,
            "precision_all": None,
            "subject_accuracy_at_5": None,
            "subject_accuracy_all": None,
            "precision_status": "pending: returned candidates not yet labelled",
            "judged": 0,
            "accepted_judged": 0,
        }
    return {
        "precision_at_5": round(top["relevant"] / top["judged"], 3) if top["judged"] else None,
        "precision_all": round(every["relevant"] / every["judged"], 3),
        "subject_accuracy_at_5": (
            round(top["subject"] / top["judged"], 3) if top["judged"] else None
        ),
        "subject_accuracy_all": round(every["subject"] / every["judged"], 3),
        "precision_status": (
            f"computed on {every['judged']} labelled accepted candidates "
            f"({'all accepted labelled' if every['judged'] == len(report.accepted) else 'partial'})"
        ),
        "judged": every["judged"],
        "accepted_judged": top["judged"],
        "_hits": every["relevant"],
        "_subject_hits": every["subject"],
        "_top_hits": top["relevant"],
        "_top_judged": top["judged"],
        "_top_subject_hits": top["subject"],
    }


async def run_topic(config, topic_cfg: dict, args: argparse.Namespace, labels: dict) -> dict:
    started = time.perf_counter()
    options = PipelineOptions(
        topic=topic_cfg["topic"],
        category=topic_cfg.get("category"),
        subject=topic_cfg.get("subject"),
        max_results=int(args.max_results),
        media_type=args.media_type,
        run_id=None,
        disable_web_discovery=bool(args.api_only),
    )
    pipeline = Phase1Pipeline(config, options)
    report, run_dir = await pipeline.run()
    elapsed = time.perf_counter() - started
    metrics = topic_metrics(report, elapsed, labels)
    metrics["run_dir"] = str(run_dir)
    metrics["difficulty"] = topic_cfg.get("difficulty")
    metrics["notes"] = topic_cfg.get("notes")
    metrics["evaluation_set"] = args.evaluation_set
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
                    "discovery_method": candidate.get("discovery_method"),
                    "title": candidate.get("title") or "",
                    "media_url": candidate.get("media_url"),
                    "source_page_url": candidate.get("source_page_url") or "",
                    "final_score": candidate.get("final_score"),
                    "subject_status": candidate.get("subject_status"),
                    "provenance_status": (candidate.get("provenance") or {}).get("status"),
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


def _sum_discovery(results: list[dict]) -> dict[str, dict[str, int]]:
    totals: dict[str, dict[str, int]] = {}
    for result in results:
        for method, values in (result.get("discovery_summary") or {}).items():
            bucket = totals.setdefault(method, {"discovered": 0, "eligible": 0, "accepted": 0})
            for key in ("discovered", "eligible", "accepted"):
                bucket[key] += int(values.get(key, 0))
    return totals


def _sum_provenance(results: list[dict]) -> dict[str, int]:
    totals: dict[str, int] = {}
    for result in results:
        for status, count in (result.get("provenance_summary") or {}).items():
            totals[status] = totals.get(status, 0) + int(count)
    return totals


def aggregate(results: list[dict]) -> dict:
    if not results:
        return {}
    accepted = [r["accepted"] for r in results]
    runtimes = [r["runtime_s"] for r in results if r["runtime_s"]]
    peaks = [r["peak_rss_mb"] for r in results if r["peak_rss_mb"]]
    with_three = sum(1 for count in accepted if count >= 3)
    licensed = [r for r in results if r.get("discovered")]
    judged = sum(r.get("judged") or 0 for r in results)
    hits = sum(r.get("_hits") or 0 for r in results)
    subject_hits = sum(r.get("_subject_hits") or 0 for r in results)
    top_judged = sum(r.get("_top_judged") or 0 for r in results)
    top_hits = sum(r.get("_top_hits") or 0 for r in results)
    top_subject_hits = sum(r.get("_top_subject_hits") or 0 for r in results)
    candidates = sum(r.get("candidates_evaluated") or 0 for r in results)
    total_accepted = sum(accepted)
    discovery = _sum_discovery(results)

    def _ratio(numerator: int, denominator: int) -> float | None:
        return round(numerator / denominator, 3) if denominator else None

    return {
        "topics_run": len(results),
        "topics_with_3plus_accepted": with_three,
        "coverage_ratio": round(with_three / len(results), 3),
        "total_accepted": total_accepted,
        "mean_accepted": round(statistics.mean(accepted), 2),
        "acceptance_rate": _ratio(total_accepted, candidates),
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
        "precision_at_5": _ratio(top_hits, top_judged) if top_judged else None,
        "precision_all": _ratio(hits, judged) if judged else None,
        "subject_accuracy_at_5": _ratio(top_subject_hits, top_judged) if top_judged else None,
        "subject_accuracy": _ratio(subject_hits, judged) if judged else None,
        "judged_candidates": judged,
        "labelled_share": _ratio(judged, total_accepted),
        "precision_status": (
            f"computed on {judged} labelled accepted candidates"
            if judged
            else "pending: manual labelling required"
        ),
        "discovery_summary": discovery,
        "provenance_summary": _sum_provenance(results),
    }


def write_markdown(
    path: Path, results: list[dict], summary: dict, args: argparse.Namespace
) -> None:
    lines = [
        "# Phase 1 benchmark",
        "",
        f"- generated: {datetime.now(UTC).isoformat(timespec='seconds')}",
        f"- evaluation set: `{args.evaluation_set}`",
        f"- media type: `{args.media_type}`, max results: {args.max_results}",
        f"- retrieval: {'API-only' if args.api_only else 'API + web discovery'}",
        f"- topics: {summary.get('topics_run', 0)}",
        "",
        "| topic | category | difficulty | accepted | candidates | runtime | peak RSS "
        "| precision@5 | subject acc. |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for result in results:
        precision = result.get("precision_at_5")
        subject = result.get("subject_accuracy_at_5")
        lines.append(
            f"| {result['topic']} | {result['category']} | {result.get('difficulty') or ''} "
            f"| {result['accepted']} | {result['candidates_evaluated']} "
            f"| {result['runtime_s']}s | {result['peak_rss_mb']} MB "
            f"| {precision if precision is not None else 'pending'} "
            f"| {subject if subject is not None else 'pending'} |"
        )
    lines += [
        "",
        "## Aggregate",
        "",
        f"- topics returning 3+ accepted assets: {summary.get('topics_with_3plus_accepted')}"
        f"/{summary.get('topics_run')} ({summary.get('coverage_ratio')})",
        f"- total accepted: {summary.get('total_accepted')} "
        f"(mean {summary.get('mean_accepted')} per topic, "
        f"acceptance rate {summary.get('acceptance_rate')})",
        f"- median runtime: {summary.get('median_runtime_s')}s, "
        f"max {summary.get('max_runtime_s')}s",
        f"- max peak RSS: {summary.get('max_peak_rss_mb')} MB",
        f"- mean license rejection rate: {summary.get('mean_license_rejection_rate')}",
        f"- precision@5: {summary.get('precision_at_5')} ({summary.get('precision_status')})",
        f"- precision (all accepted): {summary.get('precision_all')}",
        f"- subject accuracy@5: {summary.get('subject_accuracy_at_5')}",
        f"- subject accuracy (all accepted): {summary.get('subject_accuracy')}",
        f"- labelled accepted share: {summary.get('labelled_share')}",
        "",
        "## Discovery method",
        "",
        "| method | discovered | eligible | accepted |",
        "| --- | --- | --- | --- |",
    ]
    for method, values in sorted((summary.get("discovery_summary") or {}).items()):
        lines.append(
            f"| {method} | {values.get('discovered')} | {values.get('eligible')} "
            f"| {values.get('accepted')} |"
        )
    lines += ["", "## Provenance status", ""]
    provenance = summary.get("provenance_summary") or {}
    if provenance:
        for status, count in sorted(provenance.items()):
            lines.append(f"- {status}: {count}")
    else:
        lines.append("- not evaluated (no provenance-sensitive topics)")

    lines += ["", "## Per-topic gate summary", ""]
    for result in results:
        gates = ", ".join(f"{k}={v}" for k, v in sorted(result["gate_summary"].items())) or "none"
        lines.append(f"- **{result['topic']}**: {gates}")
        for warning in result.get("warnings") or []:
            lines.append(f"  - warning: {warning}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _recompute_contact_sheets(directory: Path, args: argparse.Namespace) -> list[Path]:
    if not args.contact_sheets:
        return []
    return generate_for_benchmark(directory)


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
        metrics["evaluation_set"] = entry.get("evaluation_set") or args.evaluation_set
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
    sheets = _recompute_contact_sheets(directory, args)
    print(
        json.dumps(
            {
                "output_dir": str(directory),
                "summary": summary,
                "contact_sheets": [str(path) for path in sheets],
            },
            indent=2,
        )
    )
    return 0


async def run_async(args: argparse.Namespace) -> int:
    config = load_config()
    configure_logging(
        "WARNING" if args.quiet else config.settings.app.log_level,
        secrets=[p.api_key for p in config.providers.providers.values() if p.api_key],
    )
    if args.evaluate_only:
        return evaluate_only(Path(args.evaluate_only), args, config)
    enabled_sites = enable_sites(config, args.enable_sites)
    if enabled_sites:
        logger.info("enabled web registry sites for this run: %s", enabled_sites)

    topics = select_topics(load_topics(args.topics_file), args)
    if not topics:
        print("No topics selected.")
        return 2
    labels = load_labels(args.labels_file)

    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    out_dir = config.output_dir / f"benchmark-{args.evaluation_set}-{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict] = []
    failures: list[dict] = []
    for index, topic_cfg in enumerate(topics, start=1):
        logger.info("benchmark %d/%d: %s", index, len(topics), topic_cfg["topic"])
        try:
            result = await run_topic(config, topic_cfg, args, labels)
            results.append(result)
            if args.contact_sheets:
                generate_for_report(Path(result["run_dir"]) / "report.json", out_dir / "sheets")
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
        "evaluation_set": args.evaluation_set,
        "api_only": bool(args.api_only),
        "topics_file": str(args.topics_file),
        "arguments": vars(args),
        "summary": summary,
        "topics": results,
    }
    (out_dir / "benchmark.json").write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8"
    )
    write_markdown(out_dir / "benchmark.md", results, summary, args)
    write_review_sheet(out_dir / "review_sheet.csv", results, config)
    if not args.contact_sheets:
        generate_for_benchmark(out_dir)

    print(
        json.dumps(
            {
                "output_dir": str(out_dir),
                "summary": summary,
                "sheets": sorted(str(p) for p in (out_dir / "sheets").glob("*.jpg")),
            },
            indent=2,
        )
    )
    return 0 if not failures else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the Phase 1 real-world benchmark")
    parser.add_argument("--all", action="store_true", help="run every topic in the topic file")
    parser.add_argument("--topics", default=None, help="comma-separated topic names")
    parser.add_argument("--group", type=int, default=1, help="1-based batch number")
    parser.add_argument("--groups", type=int, default=1, help="total number of batches")
    parser.add_argument("--max-results", default="5", help="maximum accepted results per topic")
    parser.add_argument("--media-type", choices=["image", "video", "both"], default="image")
    parser.add_argument(
        "--topics-file",
        type=Path,
        default=TOPICS_PATH,
        help="topic YAML (main, held-out or video set)",
    )
    parser.add_argument(
        "--evaluation-set",
        default="main",
        help="label stored with the results (main, heldout, video, ...)",
    )
    parser.add_argument(
        "--api-only",
        action="store_true",
        help="disable approved-site/web discovery for an API-only comparison",
    )
    parser.add_argument(
        "--enable-sites",
        default=None,
        help="comma-separated names of normally-disabled web registry sites to enable",
    )
    parser.add_argument(
        "--contact-sheets",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="generate accepted+rejected contact sheets",
    )
    parser.add_argument(
        "--evaluate-only",
        default=None,
        help="recompute metrics for an existing benchmark directory using current labels",
    )
    parser.add_argument("--labels-file", type=Path, default=LABELS_PATH)
    parser.add_argument("--quiet", action="store_true")
    return parser


if __name__ == "__main__":
    raise SystemExit(asyncio.run(run_async(build_parser().parse_args())))
