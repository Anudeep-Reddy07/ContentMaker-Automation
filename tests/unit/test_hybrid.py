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


def test_local_visual_slots_keep_temporal_bounds_and_variety():
    from types import SimpleNamespace

    from storytelling.models import Settings
    from storytelling.pipeline import plan_context

    shot = dict(
        media_type="video",
        title="coastal cliffs",
        frame_evidence=[{}, {}, {}],
        subject_status="verified",
        duration=30,
    )
    assets = {
        "M1": dict(shot, clip_window=[4, 0.5]),
        "M2": shot,
        "M3": dict(media_type="image"),
        "M4": dict(media_type="image"),
    }
    draft = SimpleNamespace(
        segments=[
            SimpleNamespace(segment_id=f"S{i}", text=text)
            for i, text in enumerate(
                ["Where are the cliffs?", "Look more closely.", "A coastal view."], 1
            )
        ]
    )
    plan = plan_context(draft, assets, Settings())
    assert plan.scenes[0].media_id == "M2"
    assert plan.scenes[0].motion == "none"
    assert {s.media_id for s in plan.scenes} == {"M2", "M3", "M4"}


def test_outage_fallback_keeps_usage_and_avoids_google_retry(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "secret-google")
    monkeypatch.setenv("GROQ_API_KEY", "secret-groq")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
    monkeypatch.setenv("GEMINI_TASKS", "SupportedAngle")
    monkeypatch.setenv("GEMINI_FALLBACK", "1")

    def handle(request):
        if request.url.host == "generativelanguage.googleapis.com":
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
            return httpx.Response(503, json={"error": {"message": "sensitive not for logs"}})
        if request.method == "GET":
            return httpx.Response(200, json=dict(data=[dict(id=load().model)]))
        return httpx.Response(
            200,
            json=dict(
                usage=dict(total_tokens=12),
                choices=[
                    dict(
                        message=dict(
                            content='{"title":"Topic","angle":"What happens?","claim_ids":["C1"]}'
                        )
                    )
                ],
            ),
        )

    async def run():
        with Database(None) as db:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
                llm = Groq(client, load(), db)
                for x in range(2):
                    await llm.ask("draft", dict(x=x), SupportedAngle)
                m = llm.metrics()
                assert m["requests"] == 3 and m["tokens"] == 24
                assert m["by_provider"]["gemini"]["unknown_reserved"] > 0
                assert "sensitive" not in json.dumps(m)

    asyncio.run(run())


def test_hook_replacement_preserves_the_explanation():
    from types import SimpleNamespace

    from storytelling.models import Segment
    from storytelling.pipeline import bind_opening

    a = Segment(
        segment_id="S1",
        text="What matters? Both factors may matter.",
        claim_ids=["C1"],
        factual=True,
    )
    b = Segment(segment_id="S2", text="Look closely.", claim_ids=[], factual=False)
    hook = SimpleNamespace(hook_id="H1", text="What matters?", claim_ids=["C1"], style="question")
    draft = SimpleNamespace(segments=[a, b], hooks=[hook], selected_hook_id="H1")
    for _ in range(2):
        bind_opening(draft, {"C1": {}})
    assert [s.segment_id for s in draft.segments] == ["S1", "S2", "S3"]
    assert draft.segments[1].text == "Both factors may matter."


def test_extraction_excludes_reference_titles_before_ranking():
    from topics.links import excerpt_window

    sentence = "Its appendages produce cavitation bubbles."
    text = sentence + '\n- ↑ Author (2012). "Title about a resilient club".'
    assert excerpt_window(text, None).strip() == sentence


def test_recovery_identifies_bibliography_only_not_article_text(tmp_path):
    from storytelling.content import bibliography_only

    excerpt = '"A paper about the structure of a club".'
    evidence = dict(url="https://example.org/article", excerpt=excerpt)
    package = dict(topic=dict(topic_id="id"), verified_claims=[dict(supporting=[evidence])])
    source = tmp_path / "records.json"
    for text, expected in [("- ↑ Smith. " + excerpt, True), ("Article states " + excerpt, False)]:
        source.write_text(
            json.dumps([dict(topic_id="id", sources=[dict(url=evidence["url"], text=text)])])
        )
        assert bibliography_only(package, source) is expected


def test_aac_rounded_tail_must_be_silent():
    import numpy as np
    import pytest

    from scripts.run_phase5 import narration_correlation

    samples = np.arange(512, dtype=np.int16)
    assert narration_correlation(np.pad(samples, (0, 2)), samples) > 0.999
    with pytest.raises(ValueError, match="truncated"):
        narration_correlation(samples, samples[:-2])
    with pytest.raises(ValueError, match="truncated"):
        narration_correlation(np.pad(samples, (0, 49)), samples)


def test_general_feature_and_partial_resistance():
    from storytelling.content import scope_problem, stronger_than_evidence

    claims = [dict(supporting=[dict(excerpt="Some plants often use wind-borne seeds.")])]
    assert scope_problem("birch", "Does a birch use wind-borne seeds?", claims)
    assert not scope_problem("birch", "Some plants use wind-borne seeds.", claims)
    material = dict(supporting=[dict(excerpt="The surface is highly resistant to damage.")])
    assert stronger_than_evidence(dict(material, text="It prevents damage."))
    assert not stronger_than_evidence(dict(material, text="The surface resists damage."))


def test_fixed_direction_is_not_a_general_visual_approval():
    from storytelling.pipeline import fixed_directions

    direction = dict(id="VS1", text="Context only.", claim_ids=[])
    assert fixed_directions([direction])[0].reason.startswith("Local check")
    assert not fixed_directions(
        [
            direction | dict(id="S1"),
            direction | dict(text="Context only. All birds glow."),
            direction | dict(claim_ids=["C1"]),
        ]
    )
