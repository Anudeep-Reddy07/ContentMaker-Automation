"""Six bounded diagnostic cases; never added to production discovery configuration."""

import asyncio
import json
import time
from pathlib import Path
from urllib.parse import quote

import httpx

from core.config import load_config
from database.connection import Database
from topics.config import load
from topics.http import USER_AGENT
from topics.llm import Groq
from topics.models import Topic, identity
from topics.research import Researcher, Retriever
from topics.store import Store

CASES = [
    ("Printing press", "History"),
    ("Eleusinian Mysteries", "History"),
    ("Enceladus", "Space"),
    ("Firefly", "Nature"),
    ("Socotra", "Geography"),
    ("Platypus", "Animals"),
]


async def main():
    settings, core = load(), load_config()
    settings.request_budget, settings.token_budget = 25, 45000
    output = Path("outputs/phase2-research-diagnostics")
    output.mkdir(parents=True, exist_ok=True)
    results = []
    async with httpx.AsyncClient(headers={"User-Agent": USER_AGENT}) as client:
        with Database(None) as db:
            store = Store(db)
            llm = Groq(client, settings, db)
            researcher = Researcher(
                Retriever(client, settings, core.settings), llm, settings, store
            )
            for subject, category in CASES:
                topic = Topic(
                    topic_id=identity(subject),
                    title=subject,
                    category=category,
                    primary_subject=subject,
                    source_url="https://en.wikipedia.org/wiki/" + quote(subject.replace(" ", "_")),
                    discovery_source="diagnostic",
                )
                topic.research_query = {
                    "Printing press": "Gutenberg movable type printing",
                    "Enceladus": "Enceladus water plumes",
                    "Firefly": "firefly bioluminescence light production",
                }.get(subject, subject)
                topic.narrative_angle = topic.research_query
                store.save(topic)
                started = time.perf_counter()
                before = llm.tokens
                try:
                    research = await researcher.run(topic)
                    result = research.model_dump(mode="json")
                except Exception as exc:
                    result = {"accepted": False, "failure_reason": str(exc)}
                results.append(
                    dict(
                        subject=subject,
                        category=category,
                        narrative_angle=topic.narrative_angle,
                        runtime_s=time.perf_counter() - started,
                        tokens=llm.tokens - before,
                        research=result,
                    )
                )
                (output / "cases.json").write_text(json.dumps(results, indent=2))
                (output / "usage.json").write_text(json.dumps(llm.metrics(), indent=2))
                print(subject, result["accepted"], result.get("failure_reason"), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
