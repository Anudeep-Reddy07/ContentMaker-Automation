"""Regressions from live Actions run 48604664467."""

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock

import httpx
import pytest

from database.connection import Database
from tests.unit.test_topics import assessment, evidence, topic
from topics.assessment import AssessmentBatch, assess
from topics.config import load
from topics.http import Wikipedia
from topics.links import article_url, body_links, relevance
from topics.llm import Deferred, Groq
from topics.models import Assessments
from topics.research import copied
from topics.store import Store


async def test_assessment_preserves_valid_entries_and_retries_missing_only():
    a, b = topic("Axolotl"), topic("Octopus")
    first = assessment().model_dump()
    first["topic_id"] = "T1"
    second = dict(first, topic_id="T2", primary_subject="Octopus")
    llm = AsyncMock()
    llm.ask.side_effect = [
        AssessmentBatch(items=[first, dict(second, topic_id="wrong")]),
        AssessmentBatch(items=[second]),
    ]
    valid, errors = await assess(llm, [a, b])
    assert set(valid) == {a.topic_id, b.topic_id}
    assert not errors
    assert [t["topic_id"] for t in llm.ask.call_args_list[1].args[1]] == ["T2"]


async def test_assessment_bad_score_does_not_discard_peer():
    first = dict(assessment().model_dump(), topic_id="T1")
    bad = dict(first, topic_id="T2", curiosity=99)
    llm = AsyncMock()
    llm.ask.side_effect = [AssessmentBatch(items=[first, bad]), AssessmentBatch(items=[bad])]
    a, b = topic(), topic("Octopus")
    valid, errors = await assess(llm, [a, b])
    assert set(valid) == {a.topic_id}
    assert set(errors) == {b.topic_id}


async def test_wikipedia_denial_logged_and_not_hammered():
    calls = []

    def respond(request):
        calls.append(request)
        return httpx.Response(403, text="Access denied: identify your automated client")

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        wiki = Wikipedia(client)
        with pytest.raises(httpx.HTTPStatusError):
            await wiki.query(action="query", titles="Axolotl")
        with pytest.raises(RuntimeError):
            await wiki.query(action="query", titles="Octopus")
    assert len(calls) == 1
    assert wiki.events[0]["status"] == 403
    assert "titles=Axolotl" in wiki.events[0]["endpoint"]
    assert "Access denied" in wiki.events[0]["reason"]


def test_body_links_exclude_observed_navigation_pollution():
    html = """<nav><a href="https://si.edu/history/irrelevant">Nav</a></nav><article>
    <p>Evidence <a href="https://nature.com/articles/real-paper">primary paper</a></p>
    <p><a href="/category/history/">Category</a><a href="/email/add/">subscribe</a>
    <a href="https://x.com/share">Share</a></p><aside><a href="/science/unrelated">Related</a></aside>
    </article><footer><a href="/history/footer">Footer</a></footer>"""
    links = body_links(html, "https://smithsonianmag.com/history/article")
    assert "https://nature.com/articles/real-paper" in links
    assert not any(
        "/category/" in u or "x.com" in u or "unrelated" in u or "footer" in u for u in links
    )
    assert not article_url("https://sciencedaily.com/news/matter_energy/")
    assert not article_url("https://news.mit.edu/topic/machine-learning")


def test_source_relevance_does_not_use_credibility_as_relevance():
    t = topic()
    t.research_query = "axolotl limb regeneration"
    assert relevance(t, "Axolotl limb regeneration", "Axolotls regrow limbs") >= 0.55
    assert relevance(t, "Smithsonian History", "Museums and culture") < 0.55


def test_expired_deferred_alias_does_not_block_new_id():
    with Database(None) as db:
        store = Store(db)
        old = topic("Axolotl regeneration")
        old.primary_subject = "Axolotl"
        old.state = "deferred"
        old.retry_at = "2000-01-01"
        store.save(old)
        new = topic("How axolotls regrow limbs")
        new.primary_subject = "Axolotl"
        assert store.duplicate(new) is None
        old.state = "selected"
        store.save(old)
        assert store.duplicate(new) == old.topic_id


def test_discovery_is_not_publication():
    with Database(None) as db:
        store = Store(db)
        t = topic()
        t.discovered_at = (datetime.now(UTC) - timedelta(days=2)).isoformat()
        store.save(t)
        assert store.duplicate(t) is None


@pytest.mark.parametrize("kind", ["json", "schema", "truncation", "http", "rate_limit", "timeout"])
async def test_groq_failure_classes_and_attempt_accounting(monkeypatch, kind):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setattr("topics.llm.asyncio.sleep", AsyncMock())

    def respond(request):
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": load().model}]})
        if kind == "timeout":
            raise httpx.ReadTimeout("timeout")
        if kind == "http":
            return httpx.Response(400, json={"error": {"code": "invalid_request"}})
        if kind == "rate_limit":
            return httpx.Response(429, headers={"retry-after": "0"})
        content = "not JSON" if kind == "json" else '{"items":[{"curiosity":4}]}'
        return httpx.Response(
            200,
            json={
                "usage": {"total_tokens": 17},
                "choices": [
                    {
                        "finish_reason": "length" if kind == "truncation" else "stop",
                        "message": {"content": content},
                    }
                ],
            },
        )

    with Database(None) as db:
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            llm = Groq(client, load(), db)
            with pytest.raises(Deferred):
                await llm.ask("test", {}, Assessments)
            assert all(e["outcome"] == kind for e in llm.attempts)
            assert llm.requests == len(llm.attempts)
            if kind in {"json", "schema", "truncation"}:
                assert llm.tokens == 17 * llm.requests
            if kind == "rate_limit":
                assert llm.reserved_tokens == 0
            if kind == "timeout":
                assert llm.metrics()["unknown_usage_attempts"] == 3


def test_same_origin_papers_are_not_independent():
    a, b = evidence()
    a.origin_id = b.origin_id = "https://doi.org/shared"
    assert copied(a, b)


async def test_retrieval_failure_is_recorded_not_masked():
    from topics.research import Researcher

    t = topic()
    retriever = AsyncMock()
    retriever.events = []
    retriever.index_records = {}
    retriever.links.return_value = [t.source_url]
    retriever.publisher = lambda u: "NASA"
    retriever.retrieve.side_effect = Deferred("research HTTP 403: denied")
    with Database(None) as db:
        store = Store(db)
        store.save(t)
        result = await Researcher(retriever, AsyncMock(), load(), store).run(t)
    assert not result.accepted
    assert "403" in result.retrieval_log[0]["reason"]


async def test_index_fulltext_is_actual_citable_document(monkeypatch):
    from core.config import Settings
    from topics.research import Retriever

    r = Retriever(None, load(), Settings())
    r.current_topic = topic()
    url = "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC123/fullTextXML"
    r.index_records[url] = {
        "title": "Axolotl limb regeneration",
        "doi": "10.1234/test",
        "authorString": "Researcher A; Researcher B",
        "journalInfo": {"journal": {"title": "Research Journal"}},
    }
    xml = (
        "<article><front><journal-meta><publisher><publisher-name>Academic Publisher</publisher-name></publisher></journal-meta></front><body><p>"
        + "Axolotl limb regeneration restores lost tissues after amputation. " * 8
        + "</p></body></article>"
    )
    r.bounded_get = AsyncMock(return_value=(200, {}, xml))
    result = await r.retrieve(url)
    assert result.url == url
    assert result.publisher == "Academic Publisher"
    assert result.origin_id == "https://doi.org/10.1234/test"
    assert result.credible
    assert "regeneration restores" in result.text


def test_assessment_envelope_ignores_descriptive_metadata():
    result = AssessmentBatch.model_validate(
        {"title": "Editorial assessments", "items": [{"topic_id": "T1"}]}
    )
    assert result.items == [{"topic_id": "T1"}]
