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


def test_rejects_changed_comparison_baseline_and_geographic_scope():
    from storytelling.integrity import comparison_issue

    claims = [
        dict(
            text="After the last Ice Age, warmth was comparable to an earlier warm period but ice remained over Camp Century."
        )
    ]
    assert comparison_issue("Summers matched modern conditions.", claims)
    assert comparison_issue("Greenland's ice didn't disappear.", claims)
    assert not comparison_issue(
        "Ice remained at Camp Century during the later warm period.", claims
    )
    assert not comparison_issue("How do the earlier summers compare?", claims)
    possible = [dict(text="The earlier warm period may have lasted longer.")]
    assert comparison_issue("It probably lasted longer.", possible)
    assert not comparison_issue("It might have lasted longer.", possible)


def test_scope_regression_withdraws_only_matching_unpublished_cut(tmp_path):
    from scripts.run_pipeline import reopen_defective_draft
    from storytelling.content import brief
    from topics.models import Topic
    from topics.store import Store

    p = package()
    ident = p["topic"]["topic_id"]
    root = tmp_path / "outputs"
    path = root / "phase3" / "story" / ident
    path.mkdir(parents=True)
    (root / "chosen.txt").write_text(ident)
    d = draft()
    d.segments[1].text = "Regeneration matched modern levels."
    prev = dict(script=d.model_dump(), brief=brief(p))
    source = path / "production_package.json"
    source.write_text(json.dumps(prev))
    before = dict(
        draft=d.model_dump(),
        production_package=prev,
        audio=dict(status="audio_ready"),
        video=dict(status="video_ready"),
        release=dict(status="review_required"),
        publications={"test": "receipt"},
    )
    with Database(None) as db:
        Store(db).save(Topic.model_validate(p["topic"]))
        with db.cursor() as c:
            c.execute(
                "INSERT INTO production_status(topic_id,status,payload) VALUES (?, 'script_ready', ?)",
                (ident, json.dumps(before)),
            )
        reopen_defective_draft(root, db)
        assert source.is_file()
        del before["publications"]
        with db.cursor() as c:
            c.execute(
                "UPDATE production_status SET payload=? WHERE topic_id=?",
                (json.dumps(before), ident),
            )
        reopen_defective_draft(root, db)
        row = db.query("SELECT status,payload FROM production_status WHERE topic_id=?", (ident,))[0]
        now = json.loads(row["payload"])
        assert row["status"] == "script_deferred" and list(now["repair_scope"]) == ["S2"]
        assert "video" not in now and "release" not in now
        assert now["prior_scripts"][-1]["script"] == prev
        assert not source.exists() and not (root / "chosen.txt").exists()


def test_review_exposes_verbatim_passages_by_exact_key_without_repeating_source():
    from storytelling.pipeline import review_body

    excerpt = "A comparison between earlier summers at an individual site."
    facts = {
        k: dict(
            text="Observation " + k,
            risk="ordinary",
            uncertainty=[],
            evidence=[dict(excerpt=excerpt)],
        )
        for k in ("C1", "C2")
    }
    rows = [dict(id=k, text=c["text"], claim_ids=[k]) for k, c in facts.items()]
    body = review_body(
        rows, dict(claims=facts, subject="site"), {key: ["study"] for key in facts}, "H1"
    )
    assert body["sources"] == {1: "study"}
    assert body["source_passages"]["C2"]["verbatim"] == [excerpt]
    assert body["source_passages"]["C1"]["source"] == [1]
    assert len(body["assertions"]) == 2
    facts["C2"]["text"] = excerpt
    literal = review_body(
        rows, dict(claims=facts, subject="site"), {key: ["study"] for key in facts}, "H1"
    )
    assert literal["assertions"][1] == {"id": "C2", "claim_is_verbatim_excerpt": True}
    assert literal["source_passages"]["C2"]["verbatim"] == [excerpt]


def test_tentative_comparison_cannot_become_a_winner_or_proven_cause():
    from storytelling.integrity import check_meaning, comparison_issue

    facts = [
        dict(
            text="The duration of a warm period may be as important as its intensity for ice sheet shrinkage."
        )
    ]
    for line in (
        "Thus, duration matters more than intensity.",
        "Does duration drive shrinkage more than intensity?",
        "Duration wins.",
        "The ice sheet shrank when warm periods lasted long.",
    ):
        assert comparison_issue(line, facts)
        with pytest.raises(PackageError):
            check_meaning(line, facts)
    for line in (
        "Which matters, duration or intensity?",
        "How long the heat lasts may matter just as much as how hot it gets.",
        "Maybe the ice retreated because the heat lasted longer.",
    ):
        check_meaning(line, facts)
    check_meaning("More than a month.", [dict(text="This period lasted more than a month.")])


def test_reaudit_cannot_reset_the_aggregate_spend(tmp_path):
    from scripts.run_pipeline import (
        HISTORICAL_CALLS,
        HISTORICAL_TOKENS,
        OPTIONAL_CALLS,
        OPTIONAL_TOKENS,
        reserve_final_audit,
    )

    class Snapshot:
        def query(self, *args):
            return [
                {
                    "payload": json.dumps(
                        dict(
                            av_origin="1",
                            scope_evidence=True,
                            prior_scripts=[{}],
                            declined_audit=True,
                            repair_scope={"S3": "invalid ranking"},
                        )
                    )
                }
            ]

    plan = dict(
        source_run="1",
        topic_id="example",
        request_limit=12,
        token_limit=35000,
        corrective_audit={"max_requests": 3},
    )
    path = tmp_path / "av_revision.json"
    for _ in range(2):
        reserve_final_audit(Snapshot(), plan, path)
        audit = plan["corrective_audit"]
        assert (
            audit["max_requests"] + plan["request_limit"] + 2 * OPTIONAL_CALLS
            == HISTORICAL_CALLS
            == 30
        )
        assert (
            audit["additional_tokens"] + plan["token_limit"] + 2 * OPTIONAL_TOKENS
            == HISTORICAL_TOKENS
            == 84000
        )
        assert json.loads(path.read_text()) == plan


def test_trim_only_repeated_answer_without_moving_claim_references():
    from storytelling.pipeline import trim_answer

    d = draft()
    d.segments[0].text = "Why do the edges change?"
    d.segments[1].text = "Warm duration may matter as much as intensity for ice loss."
    d.segments.extend(
        [
            d.segments[-1].model_copy(
                update={"segment_id": "S4", "text": "The two layers tell a different story."}
            ),
            d.segments[-1].model_copy(
                update={
                    "segment_id": "S5",
                    "text": "Maybe duration matters just as much as intensity.",
                }
            ),
        ]
    )
    edit = trim_answer(d)
    assert [s.segment_id for s in edit.segments] == ["S1", "S3", "S4", "S5"]
    assert len(d.segments) == 5 and edit.segments[-1] == d.segments[-1]
    d.segments[1].claim_ids = ["C2"]
    assert trim_answer(d) == d
    d.segments[1].claim_ids = ["C1"]
    d.segments[1].text = "Duration is not the same as intensity."
    assert trim_answer(d) == d
    d.segments[1].text = "The difference is about 20 percent."
    assert trim_answer(d) == d


def test_recut_cannot_transfer_a_review_to_changed_claims_or_words():
    from storytelling.integrity import seal
    from storytelling.pipeline import recut_review

    d = draft()
    old = {"brief": {"claims": {"C1": {"text": "First"}}}, "script": d.model_dump()}
    old["approval"] = {"policy": "meaning-v1", "status": "supported", "digest": seal(old)}
    with pytest.raises(PackageError, match="stale recut"):
        recut_review(old, d, {"claims": {"C1": {"text": "Other"}}}, {})
    d.segments[-1].text = "An invented ending."
    with pytest.raises(PackageError, match="stale recut"):
        recut_review(old, d, old["brief"], {})


def test_material_capability_and_scope_survive_paraphrase():
    from storytelling.integrity import check_meaning

    facts = [
        {
            "text": "The surface of its hammer-claw is made up of a dense mineral. The animal can break ordinary glass tanks."
        },
        {"text": "The strike weakens the armor of their prey."},
    ]
    check_meaning("The claw has a dense mineral surface.", facts)
    check_meaning("It can break an ordinary glass aquarium.", facts)
    for line in (
        "Its claw is made of dense mineral.",
        "It can smash even the toughest aquarium walls.",
        "This coating can break glass tanks.",
        "It uses dense armor to attack prey.",
    ):
        with pytest.raises(PackageError):
            check_meaning(line, facts)
    check_meaning(
        "The strongest species on record.", [{"text": "This is the strongest species on record."}]
    )


def test_recognition_difficulty_does_not_guarantee_safety_or_prevalence():
    from storytelling.integrity import check_meaning

    facts = [{"text": "The calls are harder to localize and familiar in many gardens."}]
    check_meaning("Many gardeners hear calls that are hard to locate.", facts)
    for line in (
        "A predator cannot find the source.",
        "They are nearly impossible to locate.",
        "You hear the call in almost every garden.",
    ):
        with pytest.raises(PackageError):
            check_meaning(line, facts)


def test_contextual_footage_cannot_exclude_another_cause():
    from storytelling.integrity import comparison_issue

    ordinary = [dict(text="Large males can display their teeth by yawning.")]
    assert comparison_issue("That yawn is not from sleep.", ordinary)
    assert comparison_issue("This reaction wasn't caused by pain.", ordinary)
    assert not comparison_issue("Can a yawn be a warning?", ordinary)
    assert not comparison_issue("A yawn can show teeth.", ordinary)
    assert not comparison_issue(
        "This reaction was not from pain.", [dict(text="The reaction was not from pain.")]
    )


def test_subtitle_balance_is_opt_in_for_legacy_seals():
    from storytelling.timing import captions

    seg = draft().segments[0]
    seg.text = "Watch the horizon for green flashes."
    assert [len(g["tokens"]) for g in captions(seg, set())] == [5, 1]
    for length in (6, 11, 16):
        seg.text = " ".join([f"token{chr(97 + i)}" for i in range(length)])
        groups = captions(seg, {"tokenf"}, balance=True)
        assert all(2 <= len(g["tokens"]) <= 5 for g in groups)
        assert " ".join(g["text"] for g in groups) == seg.text
        assert [g["tokens"][i] for g in groups for i in g["emphasis_indices"]] == ["tokenf"]


def test_spoken_repetition_does_not_hide_behind_additional_citations():
    d = draft()
    d.segments[1].text = "Large males flash their teeth to confront predators."
    d.segments[2].text = "They flash those canine teeth to confront and deter predators."
    d.segments[2].claim_ids = ["C1", "C2"]
    claims = {
        "C1": {"text": "Large males can show teeth by yawning to confront predators."},
        "C2": {"text": "Males have long canine teeth."},
    }
    for claim in claims.values():
        claim["supporting"] = [{"excerpt": claim["text"]}]
    assert "S2" in local_failures(d, claims, "animal")
    d.segments[1].text = "Large males can show their teeth by yawning."
    assert "S2" not in local_failures(d, claims, "animal")
    d.title = "Animal Yawning Displays"
    assert "S2" not in local_failures(d, claims, "animal")
    d.segments[1].text = "Large males flash canine teeth and eyelids."
    missing = local_failures(d, claims, "animal")
    assert "yawning" in missing["S2"] and "flash canine teeth" in missing["S2"]
    assert "S3" not in missing
    # This check requires a supported alternative detail, not just word overlap.
    d.title = "Animal Communication"
    assert "S2" not in local_failures(d, claims, "animal")


def test_perceived_identity_is_not_deception_or_measured_effect_size():
    from storytelling.content import stronger_than_evidence
    from storytelling.integrity import comparison_issue

    facts = [
        dict(text="Participants rated the speaker highest when they believed it was an expert.")
    ]
    for line in (
        "Your speaker might be lying to you.",
        "The ratings skyrocketed.",
        "You change your mind.",
    ):
        assert comparison_issue(line, facts)
    assert not comparison_issue("Who would you believe?", facts)
    assert not comparison_issue(
        "Participants gave the best ratings to the perceived expert.", facts
    )
    passage = [dict(excerpt="The effect could be limited by the experiment.")]
    assert stronger_than_evidence(
        dict(text="The effect is limited by the experiment.", supporting=passage)
    )
    assert not stronger_than_evidence(
        dict(text="The effect might be limited by the experiment.", supporting=passage)
    )
    assert stronger_than_evidence(
        dict(text="Ratings changed significantly.", supporting=[dict(excerpt="Ratings changed.")])
    )


def test_incomplete_audio_does_not_carry_forward_an_overstated_claim(tmp_path):
    from scripts.run_pipeline import reopen_defective_draft
    from storytelling.content import brief
    from topics.models import Topic
    from topics.store import Store

    p = package()
    ident = p["topic"]["topic_id"]
    root = tmp_path / "outputs"
    story = root / "phase3" / "story" / ident
    story.mkdir(parents=True)
    original = draft().model_dump()
    content = brief(p)
    content["claims"]["C1"].update(
        text="Participants changed significantly.",
        supporting=[dict(excerpt="Participants changed.")],
    )
    prev = dict(script=original, brief=content)
    (story / "production_package.json").write_text(json.dumps(prev))
    old = dict(production_package=prev, draft=original, audio=dict(status="audio_deferred"))
    with Database(None) as db:
        Store(db).save(Topic.model_validate(p["topic"]))
        with db.cursor() as c:
            c.execute(
                "INSERT INTO production_status(topic_id,status,payload) VALUES (?, 'script_ready', ?)",
                (ident, json.dumps(old)),
            )
        reopen_defective_draft(root, db, ident)
        row = db.query("SELECT status,payload FROM production_status WHERE topic_id=?", (ident,))[0]
        d = json.loads(row["payload"])
        assert row["status"] == "script_deferred" and d["replace_references"]
        assert not set(d) & {"production_package", "draft", "audio"}
        assert d["prior_scripts"][-1]["replace_claims"] == ["C1"]


def test_illustration_attached_only_to_evidenced_activity():
    from storytelling.pipeline import plan_context
    from topics.media import activity_query
    from topics.package import validate_package

    d = draft()
    d.segments[0].claim_ids = ["C1"]
    d.segments[1].claim_ids = ["C2"]
    d.segments[2].claim_ids = ["C3"]
    claims = {"C1": {"text": "A telescope exists."}, "C2": {"text": "A chatbot was used."}}
    assert activity_query({"C1": claims["C1"]}, d.segments) is None
    query, term, ids = activity_query(claims, d.segments)
    assert "typing" in query and ids == ["C2"]
    m = {
        "M1": dict(media_type="image", final_score=0.9),
        "M2": dict(
            media_type="video",
            context_only=term,
            activity_claims=ids,
            subject_status="verified",
            duration=12,
            frame_evidence=[1, 2, 3],
        ),
    }
    assert [s.media_id for s in plan_context(d, m, Settings()).scenes] == ["M1", "M2", "M1"]
    p = package()
    p["accepted_media"][0]["activity_claims"] = ["C9"]
    with pytest.raises(PackageError, match="unbound activity"):
        validate_package(p)


def test_recovery_preserves_only_intact_supported_findings(tmp_path):
    from storytelling.content import retained_findings

    p = package()
    claim = p["verified_claims"][0]
    source = tmp_path / "research_results.json"
    topic = p["topic"]["topic_id"]
    source.write_text(json.dumps([dict(topic_id=topic, sources=p["sources"])]))
    revision = dict(
        replace_claims=["C1"],
        script={"topic_id": topic, "brief": {"claims": {"C1": claim, "C2": claim}}},
    )
    assert retained_findings(revision, [], source) == [claim]
    assert not retained_findings(revision, [claim], source)
    claim["supporting"][0]["excerpt"] = "A title absent from the archived body."
    assert not retained_findings(revision, [], source)


async def test_reviewer_omission_needs_evidence_and_new_script_audit(tmp_path):
    from storytelling.content import suggested_omissions
    from topics.models import EvidenceReview, Topic
    from topics.store import Store

    p = package()
    source = tmp_path / "research_results.json"
    topic = p["topic"]["topic_id"]
    source.write_text(json.dumps([dict(topic_id=topic, sources=p["sources"])]))
    original = p["verified_claims"][0]
    correction = original["text"]
    verdict = dict(
        assertion_id="C1",
        supported=False,
        reason="No evidence for rapidly",
        corrected_wording=correction,
    )
    original["text"] = correction.replace("can ", "can rapidly ")
    assert suggested_omissions({"C1": original}, [verdict]) == {"C1": correction}
    qualified = dict(original, text=original["text"].replace("rapidly", "possibly"))
    assert not suggested_omissions({"C1": qualified}, [dict(verdict, reason="Delete possibly")])
    assert not suggested_omissions(
        {"C1": original}, [dict(verdict, corrected_wording="All animals can regenerate limbs.")]
    )
    with Database(None) as db:
        Store(db).save(Topic.model_validate(p["topic"]))
        model = AsyncMock()
        worker = Pipeline(Settings(), model, db, None, None, tmp_path)
        worker.topic_id = topic
        worker.saved = dict(
            revised_evidence=dict(verified_claims=[original]),
            draft=draft().model_dump(),
            review_0=dict(decisions=[verdict]),
            bindings={"draft": "prior"},
        )
        model.ask.return_value = EvidenceReview(supported_pairs=[], contradicted_pairs=[])
        with pytest.raises(PackageError, match="independent evidence"):
            await worker.reconsider_claims(source)
        assert "before_omission" not in worker.saved
        assert worker.saved["review_0"]["decisions"] == [verdict]
        # A failed answer stays failed on an unchanged replay.
        with pytest.raises(PackageError):
            await worker.reconsider_claims(source)
        model.ask.assert_awaited_once()
        worker.saved.pop("scope_evidence")
        model.ask.return_value = EvidenceReview(
            supported_pairs=["0:s:0", "0:s:1"], contradicted_pairs=[]
        )
        # The base fixture has two tier-three sources. Even positive model
        # decisions cannot substitute for an eligible source under adaptive review.
        with pytest.raises(PackageError, match="independent evidence"):
            await worker.reconsider_claims(source)
        p["sources"][0]["reliability_tier"] = 1
        source.write_text(json.dumps([dict(topic_id=topic, sources=p["sources"])]))
        await worker.reconsider_claims(source)
        assert model.ask.await_count == 2
        assert worker.saved["enriched"][0]["text"] == correction
        assert worker.saved["before_omission"]["claims"] == [original]
        assert "review_0" not in worker.saved and "draft" not in worker.saved["bindings"]


def test_activity_cutaway_rebinds_only_to_explicit_digital_communication():
    from topics.media import activity_bindings, activity_query

    d = draft()
    d.segments[1].claim_ids = ["C1"]
    d.segments[2].claim_ids = ["C2"]
    claims = dict(
        C1=dict(claim_id="a", text="People were chatting with an AI."),
        C2=dict(claim_id="b", text="The chatbot responded."),
    )
    cue = activity_query(claims, d.segments)
    links = activity_bindings(claims, d.segments, cue)
    assert [link["activity_claims"] for link in links] == [["C1"], ["C2"]]
    assert all(not link["claim_mapping"][0]["verified_fact_depiction"] for link in links)
    claims["C1"]["text"] = "They were chatting in person."
    assert activity_bindings(claims, d.segments, cue) == links[1:]


def test_repair_cannot_broaden_a_qualified_plural_in_the_next_sentence():
    story = draft()
    story.segments[1].text = "Adult females can signal with their wings."
    story.segments[2].text = "Females signal to their group."
    source = "Adult females can spread their wings to signal to their group."
    claims = {"C1": dict(text=source, supporting=[dict(excerpt=source)])}
    assert "Adult females" in local_failures(story, claims, "animal")["S3"]
    story.segments[2].text = "They use that signal to reach their group."
    assert "S3" not in local_failures(story, claims, "animal")


def test_purpose_edit_keeps_scope_and_does_not_join_different_claims():
    from storytelling.pipeline import trim_answer

    d = draft()
    d.segments.insert(2, d.segments[1].model_copy(update={"segment_id": "S4"}))
    a, b = d.segments[1:3]
    a.text = "Some males may turn, lifting their wings."
    b.text = "They lift wings to signal danger."
    edit = trim_answer(d)
    assert [s.text for s in edit.segments] == [
        d.segments[0].text,
        "Some males may turn, lifting their wings to signal danger.",
        d.segments[-1].text,
    ]
    assert edit.segments[1].claim_ids == ["C1"] and len(d.segments) == 4
    for key, value in (
        ("claim_ids", ["C2"]),
        ("factual", False),
        ("text", "They lift feet to signal danger."),
    ):
        changed = d.model_copy(deep=True)
        setattr(changed.segments[2], key, value)
        assert trim_answer(changed) == changed
    a.text = "They never turn, lifting their wings."
    assert trim_answer(d) == d


def test_optional_edit_outage_keeps_only_original_seal_and_never_reverses_a_refusal():
    from scripts.run_pipeline import preserve_unedited_review
    from topics.models import Topic
    from topics.store import Store

    p = package()
    ident = p["topic"]["topic_id"]
    script = {"approval": {"digest": "old"}}
    original = dict(
        production_package=script, release={"status": "review_required"}, review_0={"result": "old"}
    )
    failed = dict(
        prior_scripts=[dict(recut="shorter", script=script)], review_0=original["review_0"]
    )
    metrics = dict(
        failed_stage="review_0",
        failure_category="timeout",
        billing_run="new",
        groq={"requests": 1, "charged_or_reserved_tokens": 4500},
    )
    with Database(None) as db:
        Store(db).save(Topic.model_validate(p["topic"]))
        for extra in ({"publications": {"abc": 1}}, {"review_0": {"result": "rejected"}}, {}):
            with db.cursor() as c:
                c.execute(
                    "INSERT OR REPLACE INTO production_status(topic_id,status,payload) VALUES (?, 'script_deferred', ?)",
                    (ident, json.dumps(failed | extra)),
                )
            preserve_unedited_review(
                db, ident, json.dumps(original), metrics | {"failure_category": "PackageError"}
            )
            assert (
                db.query("SELECT status FROM production_status WHERE topic_id=?", (ident,))[0][
                    "status"
                ]
                == "script_deferred"
            )
            preserve_unedited_review(db, ident, json.dumps(original), metrics)
            status, record = db.query(
                "SELECT status,payload FROM production_status WHERE topic_id=?", (ident,)
            )[0]
            if extra:
                assert status == "script_deferred"
            else:
                assert status == "script_ready"
                saved = json.loads(record)
                assert saved.pop("unavailable_edit")["charged_or_reserved_tokens"] == 4500
                assert saved == original
