"""One blind first draft per provider per checkpoint, without production side effects."""

import asyncio
import json
import os
from pathlib import Path

import httpx

from database.connection import Database
from storytelling.models import Draft
from storytelling.pipeline import DRAFT_PROMPT
from storytelling.planning import check_draft
from topics.config import load
from topics.llm import Deferred, Groq


async def main():
    results = []
    settings = load()
    settings.request_budget = 14
    settings.token_budget = 45000
    settings.completion_tokens = 2400
    with Database(None) as db, Path("tests/fixtures/comparison74.json").open() as source:
        async with httpx.AsyncClient() as client:
            llm = Groq(client, settings, db)
            for subject, claims in json.load(source).items():
                for provider in ("gemini", "groq"):
                    os.environ["GEMINI_TASKS"] = "Draft" if provider == "gemini" else ""
                    row = dict(subject=subject, provider=provider)
                    start = len(llm.attempts)
                    try:
                        draft = await llm.ask(
                            DRAFT_PROMPT, dict(subject=subject, claims=claims), Draft
                        )
                        row["draft"] = draft.model_dump()
                        check_draft(draft, dict(claims=claims))
                        row["checks"] = "pass"
                    except (Deferred, ValueError) as exc:
                        row["checks"] = str(exc)[:150]
                    row["calls"] = llm.attempts[start:]
                    results.append(row)
                    Path("comparison.json").write_text(json.dumps(results, indent=2))
                    print(subject, provider, row["checks"], flush=True)
                    if provider == "gemini" and not row.get("draft") and len(results) == 1:
                        raise SystemExit("Gemini preflight failed")
                await asyncio.sleep(12)


if __name__ == "__main__":
    asyncio.run(main())
