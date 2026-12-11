from tests.unit.test_topics import source
from topics.policy import decide


def test_ordinary_single_authority():
    s = source().model_copy(update={"reliability_tier": 1})
    assert decide("Axolotls regenerate limbs.", "ordinary", [s], 1, "adaptive")[1]
    assert not decide("Axolotls regenerate limbs.", "ordinary", [s], 1, "strict")[1]


def test_no_sources_and_extraordinary_fail():
    assert not decide("Axolotls regenerate limbs.", "ordinary", [], 0, "adaptive")[1]
    s = source().model_copy(update={"reliability_tier": 1})
    assert not decide("Alien life exists there.", "ordinary", [s], 1, "adaptive")[1]


async def test_robots_redirect_rules_are_applied(monkeypatch):
    from unittest.mock import AsyncMock

    import pytest

    from core.config import Settings
    from topics.config import load
    from topics.llm import Deferred
    from topics.research import Retriever

    r = Retriever(None, load(), Settings())
    r.bounded_get = AsyncMock(
        side_effect=[
            (301, {"location": "https://example.org/robots.txt"}, ""),
            (200, {}, "User-agent: *\nDisallow: /private"),
        ]
    )
    with pytest.raises(Deferred, match="disallows"):
        await r.permitted("http://example.org/private")
    assert r.bounded_get.call_count == 2


async def test_robots_redirect_loop_fails():
    from unittest.mock import AsyncMock

    import pytest

    from core.config import Settings
    from topics.config import load
    from topics.llm import Deferred
    from topics.research import Retriever

    r = Retriever(None, load(), Settings())
    r.bounded_get = AsyncMock(return_value=(302, {"location": "/robots.txt"}, ""))
    with pytest.raises(Deferred, match="loop"):
        await r.permitted("https://example.org/article")


async def test_provider_503_retries_then_opens_circuit(monkeypatch):
    from unittest.mock import AsyncMock

    import pytest

    from core.config import Settings
    from topics.config import load
    from topics.llm import Deferred
    from topics.research import Retriever

    r = Retriever(None, load(), Settings())
    r._get_once = AsyncMock(return_value=(503, {"retry-after": "0"}, "unavailable"))
    monkeypatch.setattr("topics.research.asyncio.sleep", AsyncMock())
    assert (await r.bounded_get("https://example.org/article"))[0] == 503
    assert r.requests == 2
    with pytest.raises(Deferred, match="circuit"):
        await r.bounded_get("https://example.org/another")
