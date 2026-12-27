"""Load real Phase 2 artifacts and produce grounded scripts without audio/rendering."""

import argparse
import asyncio
import json
from pathlib import Path

import httpx

from core.config import load_config
from database.connection import Database
from storytelling.models import Settings
from storytelling.pipeline import Pipeline
from topics.config import load
from topics.http import USER_AGENT
from topics.llm import Groq


def priority(path):
    try:
        package = json.loads(path.read_text())
        claims = {c["text"].strip().casefold() for c in package["verified_claims"]}
        clips = [
            m
            for m in package["accepted_media"]
            if m["media_type"] == "video" and not m.get("context_only")
        ]
        # Treat counts beyond four claims or two clips as diminishing returns.
        breadth = min(len(claims), 4) / 4
        motion = sum(min(1, (m.get("duration") or 0) / 5) for m in clips)
        return (
            0.45 * breadth + 0.3 * min(1, motion / 2) + 0.25 * package["scoring"]["total"],
            len(claims),
            len(clips),
        )
    except (ValueError, KeyError, TypeError):
        return (0, 0, 0)


async def run(args):
    core = load_config()
    settings = Settings(
        balance_captions=True,
        max_seconds=args.target_duration,
        enrichment=args.enrichment,
        revisions=args.revisions,
        request_budget=args.request_budget,
        token_budget=args.token_budget,
    )
    llm_settings = load()
    llm_settings.request_budget = settings.request_budget
    llm_settings.token_budget = settings.token_budget
    llm_settings.completion_tokens = 3000
    source = Path(args.input)
    packages = [source] if source.is_file() else sorted(source.rglob("topic_packages/*.json"))
    if not source.is_file():
        packages.sort(key=priority, reverse=True)
    if args.topic_id:
        packages = [p for p in packages if p.stem == args.topic_id]
    if not packages:
        raise ValueError("no Phase 2 topic package found")
    successful = 0
    with Database(core.database_path) as db:
        async with httpx.AsyncClient(
            headers={"User-Agent": USER_AGENT}, follow_redirects=False
        ) as client:
            llm = Groq(client, llm_settings, db)
            for path in packages[: args.max_packages]:
                output = Path("outputs/phase3") / args.run_id / path.stem
                try:
                    active = settings
                    if json.loads(path.read_text()).get("story_profile"):
                        active = settings.model_copy(
                            update=dict(story_timing=True, max_seconds=59.96, enrichment=False)
                        )
                    await Pipeline(active, llm, db, core, client, output).run(
                        path, force=args.force
                    )
                    successful += 1
                except Exception as exc:
                    print(json.dumps(dict(package=path.name, error=str(exc))))
            print(json.dumps(dict(ready=successful, usage=llm.metrics()), indent=2))
    if not successful:
        raise SystemExit("NO_PRODUCTION_PACKAGE: validation failed; diagnostics preserved")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--topic-id", default="")
    parser.add_argument("--target-duration", type=float, default=55)
    parser.add_argument("--enrichment", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--revisions", type=int, default=2)
    parser.add_argument("--request-budget", type=int, default=12)
    parser.add_argument("--token-budget", type=int, default=25000)
    parser.add_argument("--max-packages", type=int, choices=range(1, 4), default=1)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if Path(args.run_id).name != args.run_id or args.run_id in {".", ".."}:
        parser.error("run-id must be a filename")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
