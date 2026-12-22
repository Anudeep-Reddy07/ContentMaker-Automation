import asyncio
import gzip
import json

import httpx

from database.connection import Database
from topics.config import load
from topics.evidence import SupportedAngle
from topics.llm import Groq
from topics.models import EvidenceReview


def test_hybrid_isolation_cache_and_accounting(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-google")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
    monkeypatch.setenv("GEMINI_TASKS", "SupportedAngle,EvidenceReview")

    def handle(request):
        if request.url.host == "generativelanguage.googleapis.com":
            assert request.headers["x-goog-api-key"] == "test-google"
            assert "authorization" not in request.headers
            if request.method == "GET":
                return httpx.Response(
                    200,
                    json={
                        "models": [
                            {
                                "name": "models/gemini-3.1-flash-lite",
                                "supportedGenerationMethods": ["generateContent"],
                            }
                        ]
                    },
                )
            body = dict(
                candidates=[
                    dict(
                        finishReason="STOP",
                        content=dict(
                            parts=[
                                dict(
                                    text=json.dumps(
                                        dict(title="Topic", angle="Question", claim_ids=["C1"])
                                    )
                                )
                            ]
                        ),
                    )
                ],
                usageMetadata=dict(totalTokenCount=42),
            )
            return httpx.Response(
                200,
                content=gzip.compress(json.dumps(body).encode()),
                headers={"Content-Encoding": "gzip"},
            )
        assert "x-goog-api-key" not in request.headers
        if request.method == "GET":
            return httpx.Response(200, json=dict(data=[dict(id=load().model)]))
        return httpx.Response(
            200,
            json=dict(
                usage=dict(total_tokens=6),
                choices=[
                    dict(message=dict(content='{"supported_pairs":[],"contradicted_pairs":[]}'))
                ],
            ),
        )

    async def run():
        with Database(None) as db:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
                llm = Groq(client, load(), db)
                for _ in range(2):
                    assert (await llm.ask("write", {}, SupportedAngle)).title == "Topic"
                await llm.ask("audit", {}, EvidenceReview)
                assert llm.tokens == llm.reserved_tokens == 48
                assert llm.cache_hits == 1
                assert llm.metrics()["by_provider"]["groq"]["reported"] == 6
                assert "test-google" not in json.dumps(llm.metrics())

    asyncio.run(run())
