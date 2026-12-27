"""Manual Phase 2 entry point; all external AI use is confined to Groq."""

import argparse
import asyncio
import os

import httpx

from core.config import load_config
from database.connection import Database
from database.repository import Repository
from topics.config import load
from topics.discovery import Discovery
from topics.http import USER_AGENT
from topics.llm import Groq
from topics.media import Media
from topics.models import Topic, identity
from topics.pipeline import Pipeline
from topics.research import Researcher, Retriever
from topics.store import Store
from vision.embeddings import EmbeddingEngine
from vision.model_manager import ClipModelManager


async def run(args):
    core, settings = load_config(), load()
    settings.story_mode = os.getenv("CONTENTMAKER_STORY") == "1"
    for name in [
        "candidates",
        "selected",
        "research_budget",
        "media_budget",
        "request_budget",
        "token_budget",
    ]:
        if getattr(args, name) is not None:
            setattr(settings, name, getattr(args, name))
    settings = type(settings).model_validate(settings.model_dump())
    categories = (
        list(settings.categories)
        if args.category == "all"
        else [s.strip() for s in args.category.split(",")]
    )
    if any(name not in settings.categories for name in categories):
        raise ValueError("unknown category; configure it in config/topics.yaml")
    with Database(core.database_path) as db:
        repository = Repository(db)
        # Use installed local embeddings when available; discovery never downloads models.
        manager = ClipModelManager(core.settings, model_dir=core.model_dir)
        engine = (
            EmbeddingEngine(core.settings, manager, repository=repository)
            if (core.model_dir / "onnx/text_model.onnx").exists()
            else None
        )
        store = Store(
            db,
            engine=engine,
            semantic_threshold=settings.semantic_duplicate_threshold,
            retry_minutes=settings.retry_cooldown_minutes,
            provider_minutes=settings.provider_cooldown_minutes,
        )
        async with httpx.AsyncClient(
            headers={"User-Agent": USER_AGENT}, follow_redirects=False
        ) as client:
            llm = Groq(client, settings, db)
            discovery = Discovery(client, settings)
            discovery.covered = store.duplicate
            researcher = Researcher(
                Retriever(client, settings, core.settings), llm, settings, store
            )
            researcher.retriever.wikipedia = discovery.wikipedia
            pipeline = Pipeline(
                settings,
                store,
                discovery,
                llm,
                researcher,
                Media(core, repository, client, args.run_id or "phase2-media"),
                output=core.output_dir,
                run_id=args.run_id,
            )
            pipeline.media.run_id = pipeline.run_id
            manual = (
                Topic(
                    topic_id=identity(args.topic),
                    title=args.topic,
                    category=categories[0],
                    primary_subject=args.topic,
                    discovery_source="manual",
                    source_url="https://en.wikipedia.org/wiki/" + args.topic.replace(" ", "_"),
                )
                if args.topic
                else None
            )
            path = await pipeline.run(categories, manual)
            print(path)
            print((path / "performance.json").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--category", default="all", help="all or comma-separated configured categories"
    )
    parser.add_argument("--topic")
    parser.add_argument("--run-id")
    for flag in [
        "candidates",
        "selected",
        "research-budget",
        "media-budget",
        "request-budget",
        "token-budget",
    ]:
        parser.add_argument("--" + flag, type=int)
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
