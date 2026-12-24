"""Regression coverage for staged storytelling and publication-safe factual checks."""

import json
from unittest.mock import AsyncMock

import httpx
import pytest

from database.connection import Database
from storytelling.content import bibliography_only, source_context
from storytelling.integrity import MeaningReview
from storytelling.models import PhraseRepairs, Settings
from storytelling.pipeline import Pipeline, apply_repairs, local_failures, repair_lines
from storytelling.planning import validate_production
from tests.unit.test_storytelling import draft, package, review
from topics.config import load
from topics.evidence import evidence_blocks
from topics.llm import Groq
from topics.package import PackageError


def test_reference_lists_never_supply_facts(tmp_path):
    url = "https://example.org/animal"
    prose = "Aquila chrysaetos, commonly known as the golden eagle, is a bird of prey."
    paper = "Birds of prey use a similar capture technique."
    body = f"{prose}\n- ↑ Lee et al. {paper}\n[4] Kumar (2014) {paper}\nJournal Reference:\n{paper}"
    assert [e.excerpt for e in evidence_blocks([dict(url=url, text=body)]).values()] == [prose]
    archive = tmp_path / "research_results.json"
    archive.write_text(
        json.dumps([dict(topic_id="topic", sources=[dict(url=url, text=body, credible=True)])])
    )
    citation = dict(url=url, excerpt=paper)
    p = dict(
        topic=dict(topic_id="topic"),
        sources=[dict(url=url, title="Aquila chrysaetos")],
        verified_claims=[dict(supporting=[citation])],
    )
    assert bibliography_only(p, archive)
    with pytest.raises(PackageError, match="absent"):
        source_context(p, archive)
    citation["excerpt"] = prose
    assert not bibliography_only(p, archive)
    assert source_context(p, archive)["C1"][0]["identity_excerpt"].endswith("the golden eagle")


def test_targeted_repair_preserves_valid_lines_and_criterion():
    d = draft()
    d.segments[1].text = "The acceleration of a strike creates bubbles."
    c = {"C1": dict(text="The speed of a strike creates bubbles.", supporting=[])}
    defects = local_failures(d, c, "shrimp")
    assert defects == {"S2": "speed is not acceleration"}
    lines = repair_lines(d, c, defects)
    change = PhraseRepairs(
        repairs=[dict(segment_id="S2", text="The speed of the strike makes bubbles.")]
    )
    corrected = apply_repairs(d, lines, change)
    assert corrected.hooks == d.hooks
    assert corrected.segments[0] == d.segments[0] and corrected.segments[2] == d.segments[2]
    assert not local_failures(corrected, c, "shrimp")
    change.repairs[0].segment_id = "S3"
    with pytest.raises(PackageError, match="requested"):
        apply_repairs(d, lines, change)
    d.segments[1].text = "The blackbird uses this behavior."
    assert "S2" in local_failures(
        d,
        {"C1": dict(text="Alarm calls are often high-frequency sounds.", supporting=[])},
        "blackbird",
    )


async def test_strict_independent_review_retains_each_named_decision(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "mock")

    def answer(request):
        if request.method == "GET":
            return httpx.Response(200, json={"data": [{"id": load().model}]})
        schema = json.loads(request.content)["response_format"]["json_schema"]["schema"]
        decisions = schema["properties"]["decisions"]
        assert set(decisions["required"]) == {"title", "C1", "S1"}
        assert decisions["additionalProperties"] is False
        response = dict(
            decisions={
                k: dict(
                    supported=k != "S1",
                    verdict="unsupported" if k == "S1" else "supported",
                    reason="Compared with source",
                    changed_qualifier=None,
                    corrected_wording=None,
                )
                for k in decisions["required"]
            },
            scores=review(draft()).scores,
            issues=[],
        )
        return httpx.Response(
            200,
            json=dict(
                choices=[dict(message=dict(content=json.dumps(response)))],
                usage=dict(total_tokens=55),
            ),
        )

    with Database(None) as db:
        async with httpx.AsyncClient(transport=httpx.MockTransport(answer)) as client:
            llm = Groq(client, load(), db)
            payload = dict(assertions=[dict(id=k) for k in ("C1", "title", "S1")])
            r = await llm.ask("Compare independently", payload, MeaningReview)
            assert [(d.assertion_id, d.supported) for d in r.decisions] == [
                ("C1", True),
                ("title", True),
                ("S1", False),
            ]
            await llm.ask("Compare independently", payload, MeaningReview)
            assert llm.tokens == 55 and llm.cache_hits == 1


async def test_reviewer_correction_is_local_and_requires_a_fresh_decision(tmp_path, monkeypatch):
    from core.config import load_config

    source = tmp_path / "topic.json"
    p = package()
    source.write_text(json.dumps(p))
    monkeypatch.setenv("LOCAL_SCENES", "1")
    monkeypatch.setattr("storytelling.pipeline.restore_media", AsyncMock(return_value=(p, {})))
    d = draft()
    r = review(d)
    r.decisions.append(r.decisions[0].model_copy(update={"assertion_id": "C1"}))
    r1 = r.model_copy(deep=True)
    rejection = next(item for item in r1.decisions if item.assertion_id == "S3")
    rejection.supported = False
    rejection.reason = "Generalized beyond this species."
    patch = PhraseRepairs(
        repairs=[dict(segment_id="S3", text="For an axolotl, the loss need not be permanent.")]
    )
    llm = AsyncMock()
    llm.ask.side_effect = [d, r1, patch, r]
    llm.metrics = lambda: dict(requests=4, tokens=100)
    with Database(None) as db:
        result = await Pipeline(
            Settings(enrichment=False), llm, db, load_config(), None, tmp_path / "out"
        ).run(source)
        validate_production(result)
        assert list(llm.ask.call_args_list[2].args[1]["lines"]) == ["S3"]
        assert llm.ask.call_args_list[1].args[1] != llm.ask.call_args_list[3].args[1]
        assert result["narration"].endswith(patch.repairs[0].text)
        assert all(scene["framing"] == "cover" for scene in result["scenes"])


def test_contiguous_evidence_prevents_stranding_a_qualifier():
    first = "At a former U.S. base, the team found ancient sediment."
    second = "These samples preserved molecules left behind by bacteria."
    doc = dict(
        url="https://example.org", text=first + "\n" + second + "\nReferences\nBogus citation."
    )
    assert evidence_blocks([doc])["E1"].excerpt == first
    assert evidence_blocks([doc], paragraphs=True)["E2"].excerpt == first + "\n" + second


def test_possible_equality_is_not_a_ranking():
    from storytelling.integrity import check_meaning

    claims = [dict(text="Duration may be as important as intensity.")]
    check_meaning("How long it lasts could matter just as much as intensity.", claims)
    for text in ("Duration matters just as much as intensity.", "Duration beats intensity."):
        with pytest.raises(PackageError, match="qualifier"):
            check_meaning(text, claims)


async def test_gemini_repairs_are_keyed_to_exact_rejected_ids(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "mock")
    monkeypatch.setenv("GEMINI_TASKS", "PhraseRepairs")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.1-flash-lite")

    def answer(request):
        if request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "models": [
                        dict(
                            name="models/gemini-3.1-flash-lite",
                            supportedGenerationMethods=["generateContent"],
                        )
                    ]
                },
            )
        schema = json.loads(request.content)["generationConfig"]["responseJsonSchema"]
        assert schema["required"] == ["S2", "S5"] and not schema["additionalProperties"]
        assert set(schema["properties"]) == {"S2", "S5"}
        result = json.dumps({"S5": "It might matter just as much.", "S2": "This took time."})
        return httpx.Response(
            200,
            json=dict(
                candidates=[dict(finishReason="STOP", content=dict(parts=[dict(text=result)]))],
                usageMetadata=dict(totalTokenCount=60),
            ),
        )

    with Database(None) as db:
        async with httpx.AsyncClient(transport=httpx.MockTransport(answer)) as client:
            llm = Groq(client, load(), db)
            patch = await llm.ask("Fix", dict(lines={"S2": {}, "S5": {}}), PhraseRepairs)
            assert [v.segment_id for v in patch.repairs] == ["S2", "S5"]
            assert patch.repairs[0].text == "This took time."
