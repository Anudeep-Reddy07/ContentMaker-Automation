"""CLI entry point for a single Phase 1 run.

Example:
    uv run python -m scripts.run_phase1 \\
        --topic "How axolotls regenerate their limbs" \\
        --category Animals \\
        --max-results 10
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from core.config import load_config
from core.exceptions import ModelError, PipelineError
from core.logging import configure_logging, get_logger
from core.pipeline import Phase1Pipeline, PipelineOptions
from reporting.reports import summary_markdown

logger = get_logger("scripts.run_phase1")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_phase1",
        description="Discover, validate and visually score media for one topic.",
    )
    parser.add_argument("--topic", required=True, help="Topic to gather media for")
    parser.add_argument("--category", default=None, help="e.g. Animals, Space, History")
    parser.add_argument("--subject", default=None, help="Explicit subject / named entity")
    parser.add_argument("--context", default=None, help="Additional disambiguating context")
    parser.add_argument(
        "--excluded",
        default="",
        help="Comma-separated subjects to exclude (also added as negative prompts)",
    )
    parser.add_argument("--scene", default=None, help="Optional scene description")
    parser.add_argument(
        "--max-results", type=int, default=None, help="Maximum accepted results to keep"
    )
    parser.add_argument(
        "--media-type",
        choices=["image", "video", "both"],
        default="both",
        help="Media to search for",
    )
    parser.add_argument("--run-id", default=None, help="Override the generated run id")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Do not download the model; fail if it is not already present",
    )
    parser.add_argument(
        "--api-only",
        action="store_true",
        help="Disable approved-site/web discovery (API-only comparison run)",
    )
    parser.add_argument("--quiet", action="store_true", help="Only warnings and errors in console")
    return parser


async def run_async(args: argparse.Namespace) -> int:
    config = load_config()
    configure_logging(
        "WARNING" if args.quiet else config.settings.app.log_level,
        secrets=[p.api_key for p in config.providers.providers.values() if p.api_key],
    )
    excluded = [part.strip() for part in args.excluded.split(",") if part.strip()]
    options = PipelineOptions(
        topic=args.topic,
        category=args.category,
        subject=args.subject,
        context=args.context,
        excluded=excluded,
        max_results=args.max_results,
        media_type=args.media_type,
        scene=args.scene,
        run_id=args.run_id,
        offline=args.offline,
        disable_web_discovery=args.api_only,
    )
    pipeline = Phase1Pipeline(config, options)
    try:
        report, run_dir = await pipeline.run()
    except ModelError as exc:
        logger.error("model unavailable: %s (%s)", exc.message, exc.detail or "")
        return 2
    except PipelineError as exc:
        logger.error("pipeline error: %s", exc.message)
        return 1
    except KeyboardInterrupt:  # pragma: no cover
        return 130

    counts = report.counts
    print(
        json.dumps(
            {
                "run_id": report.run_id,
                "run_dir": str(run_dir),
                "accepted": counts.get("accepted", 0),
                "uncertain": counts.get("uncertain", 0),
                "rejected": counts.get("rejected", 0),
                "candidates": counts.get("candidates", 0),
                "discovery": report.discovery_summary,
                "provenance": report.provenance_summary,
                "insufficient_media": report.insufficient_media,
                "total_seconds": report.performance.total_seconds,
                "peak_rss_mb": report.performance.peak_rss_mb,
                "report_html": str(run_dir / "report.html"),
            },
            indent=2,
        )
    )

    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        Path(summary_path).write_text(summary_markdown(report), encoding="utf-8")

    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.max_results is not None and args.max_results <= 0:
        print("--max-results must be positive", file=sys.stderr)
        return 2
    return asyncio.run(run_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
