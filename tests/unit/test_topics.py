"""Deterministic Phase 2 contracts, failure paths and evidence gates."""

import json
from unittest.mock import AsyncMock

import httpx
import pytest

from core.config import Settings as CoreSettings
from core.schemas import MediaCandidate
from database.connection import Database
from topics.config import load
from topics.discovery import Discovery
from topics.llm import Deferred, Groq
from topics.media import distinct_accepted
from topics.models import (
    Assessment,
    Assessments,
    Citation,
    ClaimDraft,
    EvidenceReview,
    ResearchDraft,
    Source,
    Topic,
    identity,
    normalize,
)
from topics.research import Retriever, copied, independent_count, verify
from topics.state import export_state, restore_state
from topics.store import Store


def topic(title="Axolotl"):
    return Topic(
        topic_id=identity(title),
        title=title,
        category="Animals",
        primary_subject=title,
        discovery_source="wikipedia",
        source_url="https://en.wikipedia.org/wiki/Axolotl",
    )


def source(url="https://nasa.gov/a", publisher="NASA", text=None, **kwargs):
    return Source(
        url=url,
        title="Discovery",
        text=text
        or "The axolotl can regenerate its limbs after injury, including bones and nerves.",
        publisher=publisher,
        credible=True,
        canonical_url=url,
        **kwargs,
    )


def draft():
    return ResearchDraft(
        claims=[
            ClaimDraft(
                text="The axolotl can regenerate limbs.",
                central=True,
                supporting=[
                    Citation(
                        url="https://nasa.gov/a",
                        excerpt="The axolotl can regenerate its limbs after injury",
                    ),
                    Citation(
                        url="https://si.edu/b",
                        excerpt="Axolotls regrow lost limbs with bone and muscle tissue",
                    ),
                ],
            )
        ]
    )


def evidence():
    return [
        source(),
        source(
            "https://si.edu/b",
            "Smithsonian",
            "Axolotls regrow lost limbs with bone and muscle tissue after amputation.",
        ),
    ]


def assessment():
    return Assessment(
        topic_id=identity("Axolotl"),
        primary_subject="Axolotl",
        curiosity=0.9,
        novelty=0.8,
        short_form=0.9,
        suitable=True,
        reason="concise",
        narrative_angle="Regeneration",
    )


def test_normalization():
    assert normalize("  Ａxolotl—LIMBS! ") == "axolotl limbs"
    assert identity("Axolotl!") == identity("axolotl")


def test_categories_and_weights():
    config = load()
    assert len(config.categories) == 12
    assert config.weights == dict(
        curiosity=0.3, media=0.3, reliability=0.2, short_form=0.15, novelty=0.05
    )
    with pytest.raises(ValueError):
        type(config).model_validate(dict(config.model_dump(), weights={"curiosity": 1}))


def test_migrations_preserve_phase1(tmp_path):
    path = tmp_path / "existing.sqlite3"
    with Database(path) as db:
        db.connection.execute(
            "INSERT INTO runs(run_id,topic,started_at,status) VALUES ('old','animal','today','done')"
        )
        db.connection.commit()
        db.init_schema()
        assert len(db.query("SELECT * FROM schema_migrations")) == 1
    with Database(path) as db:
        assert db.query("SELECT topic FROM runs")[0][0] == "animal"
        assert len(db.query("SELECT * FROM schema_migrations")) == 1


def test_duplicate_and_retry():
    with Database(None) as db:
        store = Store(db)
        t = topic()
        assert store.discover(t, "first")
        assert not store.discover(topic("AXOLOTL!"), "second")
        store.transition(t, "deferred", "first", "provider failure")
        assert store.duplicate(t)
        t.retry_at = "2000-01-01"
        store.save(t)
        assert store.duplicate(t) is None
        store.transition(t, "selected", "second")
        with pytest.raises(ValueError):
            store.transition(t, "selected", "third")


def test_semantic_duplicate():
    import numpy as np

    class Engine:
        def encode_texts(self, texts):
            return np.array([[1.0, 0.0]] * len(texts))

    with Database(None) as db:
        store = Store(db, engine=Engine())
        store.save(topic())
        assert store.duplicate(topic("Mexican walking fish"))


def test_source_independence():
    a, b = evidence()
    assert independent_count([a, b]) == 2
    assert copied(a, a.model_copy(update={"url": "https://jpl.nasa.gov/news"}))
    assert copied(a, a.model_copy(update={"publisher": "Other", "canonical_url": "other"}))
    b.links = [a.url]
    assert independent_count([a, b]) == 1


@pytest.mark.parametrize("mutation", ["url", "excerpt"])
def test_fabricated_citations(mutation):
    data = draft()
    setattr(
        data.claims[0].supporting[0],
        mutation,
        "https://fake.example"
        if mutation == "url"
        else "Fabricated evidence that was never retrieved from any source",
    )
    with pytest.raises(Deferred, match="invalid citation"):
        verify(
            data,
            evidence(),
            EvidenceReview(supported_pairs=["0:s:0", "0:s:1"], contradicted_pairs=[]),
        )


def test_verification_states_and_entailment():
    data, docs = draft(), evidence()
    review = EvidenceReview(supported_pairs=["0:s:0", "0:s:1"], contradicted_pairs=[])
    assert verify(data, docs, review)[0].verification_status == "Supported"
    review.supported_pairs = ["0:s:0"]
    assert verify(data, docs, review)[0].verification_status == "Partially supported"
    review.supported_pairs = []
    assert verify(data, docs, review)[0].verification_status == "Unverified"
    data.claims[0].contradictory = [data.claims[0].supporting[0]]
    review.contradicted_pairs = ["0:c:0"]
    assert verify(data, docs, review)[0].verification_status == "Disputed"


def test_wikipedia_does_not_count_as_independent_authority():
    docs = evidence()
    docs[1].credible = False
    claim = verify(
        draft(), docs, EvidenceReview(supported_pairs=["0:s:0", "0:s:1"], contradicted_pairs=[])
    )[0]
    assert claim.independent_sources == 1
    assert claim.verification_status == "Partially supported"


async def test_extraction_and_robots(monkeypatch):
    retriever = Retriever(None, load(), CoreSettings())
    retriever.guard.validate_url = AsyncMock()
    monkeypatch.setattr("topics.research.asyncio.sleep", AsyncMock())
    article = (
        "<html><head><title>Regeneration discovery</title></head><body><nav>Buy now!</nav><article><h1>Regeneration discovery</h1><p>"
        + "Axolotls regenerate limbs, including bones and nerves after injury. " * 12
        + "</p></article></body></html>"
    )
    retriever.bounded_get = AsyncMock(
        side_effect=[
            (200, {}, "User-agent: *\nAllow: /"),
            (200, {"content-type": "text/html"}, article),
        ]
    )
    doc = await retriever.retrieve("https://nasa.gov/a")
    assert "Buy now!" not in doc.text
    assert doc.credible
    retriever.robots = {}
    retriever.bounded_get = AsyncMock(return_value=(200, {}, "User-agent: *\nDisallow: /"))
    with pytest.raises(Deferred, match="robots"):
        await retriever.retrieve("https://nasa.gov/a")
    assert retriever.bounded_get.call_count == 1


@pytest.mark.parametrize("code", [401, 403, 429, 503])
async def test_robots_errors_fail_closed(code):
    retriever = Retriever(None, load(), CoreSettings())
    retriever.bounded_get = AsyncMock(return_value=(code, {}, ""))
    with pytest.raises(Deferred):
        await retriever.permitted("https://nasa.gov/a")


async def test_discovery_three_categories():
    def respond(request):
        if "/pageviews/" in str(request.url):
            return httpx.Response(
                200, json={"items": [{"articles": [{"article": "Axolotl", "views": 500}]}]}
            )
        params = request.url.params
        if params.get("list") == "categorymembers":
            return httpx.Response(
                200,
                json={"query": {"categorymembers": [{"title": params["cmtitle"].split(":")[1]}]}},
            )
        title = params.get("titles", "Discovery")
        return httpx.Response(
            200,
            json={
                "query": {
                    "pages": [
                        {
                            "title": title,
                            "extract": "A narrow natural phenomenon.",
                            "fullurl": "https://en.wikipedia.org/wiki/" + title,
                        }
                    ]
                }
            },
        )

    settings = load()
    for cfg in settings.categories.values():
        cfg.feeds = []
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        topics = await Discovery(client, settings).run(["Animals", "Science", "Space"], 6)
    assert {t.category for t in topics} == {"Animals", "Science", "Space"}
    assert len({t.topic_id for t in topics}) == len(topics)


async def test_llm_validation_caching_and_usage(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "fake-test-key")
    calls = []

    def respond(request):
        calls.append(request.url.path)
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": load().model}]})
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": Assessments(items=[assessment()]).model_dump_json()}}
                ],
                "usage": {"total_tokens": 100},
            },
        )

    with Database(None) as db:
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            llm = Groq(client, load(), db)
            assert len((await llm.ask("assess", {}, Assessments)).items) == 1
            await llm.ask("assess", {}, Assessments)
            assert llm.requests == 1 and llm.tokens == 100 and llm.cache_hits == 1
            assert len(calls) == 2


@pytest.mark.parametrize("failure", ["rate", "invalid", "retired", "budget", "timeout"])
async def test_llm_failures_bounded(monkeypatch, failure):
    monkeypatch.setenv("GROQ_API_KEY", "fake-test-key")
    monkeypatch.setattr("topics.llm.asyncio.sleep", AsyncMock())

    def respond(request):
        if request.url.path.endswith("/models"):
            return httpx.Response(
                200, json={"data": [{"id": "retired" if failure == "retired" else load().model}]}
            )
        if failure == "timeout":
            raise httpx.ReadTimeout("timeout")
        if failure == "invalid":
            return httpx.Response(
                200, json={"choices": [{"message": {"content": '{"items":[{"curiosity":2}]}'}}]}
            )
        return httpx.Response(429, headers={"retry-after": "0"})

    with Database(None) as db:
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            settings = load()
            if failure == "budget":
                settings.token_budget = 0
            llm = Groq(client, settings, db)
            with pytest.raises(Deferred):
                await llm.ask("assess", {}, Assessments)
            assert llm.requests <= 3
            assert not db.query("SELECT * FROM llm_cache")


def test_llm_schema_rejects_scores():
    with pytest.raises(ValueError):
        Assessment.model_validate(dict(assessment().model_dump(), curiosity=1.1))


def test_distinct_media_requires_phase1_acceptance():
    base = dict(
        provider="wikimedia",
        media_url="https://example.org/a.jpg",
        media_type="image",
        decision="accepted",
        license_status="verified",
        local_path="a.jpg",
        content_sha256="hash-a",
        phash="0000000000000000",
    )
    a = MediaCandidate(candidate_id="a", **base)
    b = a.model_copy(
        update={
            "candidate_id": "b",
            "media_url": "https://example.org/b.jpg",
            "content_sha256": "hash-b",
            "phash": "0000000000000001",
        }
    )
    c = a.model_copy(update={"candidate_id": "c", "decision": "uncertain"})
    assert len(distinct_accepted([a, b, c])) == 1


def test_state_round_trip_and_no_large_caches(tmp_path):
    path = tmp_path / "state.json"
    with Database(None) as db:
        store = Store(db)
        t = topic()
        store.discover(t, "run")
        store.transition(t, "selected", "run")
        export_state(db, path)
    with Database(None) as db:
        restore_state(db, path)
        assert Store(db).duplicate(topic())
        assert len(db.query("SELECT * FROM selection_history")) == 1
        assert db.query("PRAGMA integrity_check")[0][0] == "ok"
        broken = json.loads(path.read_text())
        broken["tables"]["topics"][0]["bogus"] = "bad"
        path.write_text(json.dumps(broken))
        with pytest.raises(ValueError):
            restore_state(db, path)
        assert len(db.query("SELECT * FROM topics")) == 1
    assert "embeddings" not in broken["tables"]


def test_state_version_rejected(tmp_path):
    path = tmp_path / "state.json"
    path.write_text('{"version":999}')
    with Database(None) as db, pytest.raises(ValueError):
        restore_state(db, path)


async def test_rss_fills_wikipedia_outage():
    feed = (
        "<rss><channel>"
        + "".join(
            f"<item><title>Animal fact {i}</title><link>https://example.org/{i}</link></item>"
            for i in range(12)
        )
        + "</channel></rss>"
    )

    def respond(request):
        if request.url.host == "feeds.example.org":
            return httpx.Response(200, text=feed)
        return httpx.Response(503)

    settings = load()
    settings.categories["Animals"].feeds = ["https://feeds.example.org/rss"]
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        discovery = Discovery(client, settings)
        found = await discovery.run(["Animals"], 10)
    assert len(found) == 10
    assert discovery.errors


def test_recover_interrupted_and_semantic_retry():
    import numpy as np

    class Engine:
        def encode_texts(self, texts):
            return np.array([[1.0, 0.0]] * len(texts))

    with Database(None) as db:
        store = Store(db, engine=Engine())
        t = topic()
        store.discover(t, "interrupted")
        store.recover_interrupted()
        assert store.duplicate(t) is None
        assert store.discover(t, "retry")


def test_shared_doi_is_one_origin():
    a, b = evidence()
    a.links = b.links = ["https://doi.org/10.1234/example"]
    assert independent_count([a, b]) == 1


def test_citation_sign_changes_are_rejected():
    data = draft()
    docs = evidence()
    docs[0].text = "The measured temperature was -10 degrees in the chamber."
    data.claims[0].supporting[0].excerpt = "The measured temperature was 10 degrees in the chamber."
    with pytest.raises(Deferred, match="invalid citation"):
        verify(data, docs, EvidenceReview(supported_pairs=["0:s:0"], contradicted_pairs=[]))
