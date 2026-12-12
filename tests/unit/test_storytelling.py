"""Grounding, integrity and timeline regressions for the Phase 3 boundary."""

import copy
import hashlib
import json
from itertools import pairwise
from unittest.mock import AsyncMock

import pytest

from core.config import load_config
from database.connection import Database
from storytelling.content import brief, enrich, restore_media
from storytelling.models import Draft, Review, Settings, VisualPlan
from storytelling.pipeline import Pipeline
from storytelling.planning import assertions, build, review_result, validate_production
from storytelling.timing import estimate, tokens
from tests.unit.test_topics import draft as claim_draft
from tests.unit.test_topics import evidence, topic
from topics.models import EvidenceReview
from topics.package import PackageError, validate_package
from topics.research import verify


def package():
    docs = evidence()
    claims = verify(
        claim_draft(),
        docs,
        EvidenceReview(supported_pairs=["0:s:0", "0:s:1"], contradicted_pairs=[]),
    )
    return dict(
        schema_version=2,
        topic=topic().model_dump(),
        narrative_angle="Axolotl regeneration",
        verified_claims=[c.model_dump() for c in claims],
        sources=[s.model_dump() for s in docs],
        accepted_media=[
            dict(
                candidate_id=f"asset{i}",
                provider="wikimedia",
                media_type="image",
                media_url=f"https://example.org/{i}.jpg",
                license_name="CC0",
                license_url="https://creativecommons.org/publicdomain/zero/1.0/",
                attribution="Test creator / CC0",
                license_status="verified",
                decision="accepted",
                content_sha256=hashlib.sha256(str(i).encode()).hexdigest(),
                phash=p,
                artifact_path=f"media/{i}.jpg",
                claim_mapping=[
                    dict(
                        claim_id=claims[0].claim_id,
                        relation="subject_context",
                        verified_fact_depiction=False,
                    )
                ],
            )
            for i, p in enumerate(["0000000000000000", "ffffffffffffffff", "aaaaaaaaaaaaaaaa"])
        ],
    )


def draft():
    hook = "An axolotl can regrow a lost limb."
    return Draft(
        title="The axolotl can regrow limbs",
        angle="A look at limb regeneration",
        structure="compact",
        hooks=[
            dict(hook_id=f"H{i}", text=t, claim_ids=["C1"], style="statement")
            for i, t in enumerate(
                [hook, "A missing limb can grow back.", "Meet a limb-regrowing animal."], 1
            )
        ],
        selected_hook_id="H1",
        voice="curious",
        segments=[
            dict(segment_id="S1", text=hook, claim_ids=["C1"], factual=True),
            dict(
                segment_id="S2",
                text="This animal can regenerate lost limbs.",
                claim_ids=["C1"],
                factual=True,
            ),
            dict(
                segment_id="S3",
                text="A loss need not be permanent.",
                claim_ids=["C1"],
                factual=True,
            ),
        ],
    )


def visuals():
    return VisualPlan(
        scenes=[
            dict(
                segment_id=f"S{i}",
                media_id=f"M{i}",
                purpose="Subject context",
                framing="contain",
                motion="push_in",
                transition="cut",
                emphasis_words=["limb"],
            )
            for i in range(1, 4)
        ]
    )


def review(d):
    return Review(
        decisions=[
            dict(assertion_id=a["id"], supported=True, reason="Supported by the approved evidence")
            for a in assertions(d)
        ],
        scores=dict(
            hook=0.8,
            continuity=0.8,
            retention=0.7,
            naturalness=0.8,
            visual=0.8,
            payoff=0.7,
            originality=0.7,
        ),
    )


def test_package_legacy_and_missing_required_fields():
    p = package()
    validate_package(p)
    p["schema_version"] = 1
    validate_package(p)
    for key in ["verified_claims", "accepted_media", "sources", "narrative_angle"]:
        bad = copy.deepcopy(p)
        bad.pop(key)
        with pytest.raises(PackageError):
            validate_package(bad)


@pytest.mark.parametrize(
    "field,value",
    [
        ("content_sha256", "bad"),
        ("license_url", ""),
        ("attribution", ""),
        ("artifact_path", "../../secret"),
        ("phash", "0000000000000000"),
    ],
)
def test_package_asset_integrity(field, value):
    p = package()
    for asset in p["accepted_media"]:
        asset[field] = value
    with pytest.raises(PackageError):
        validate_package(p)


def test_excerpt_and_claim_id_validation():
    p = package()
    p["verified_claims"][0]["supporting"][0]["excerpt"] = (
        "This fabricated quotation was never retrieved."
    )
    with pytest.raises(PackageError, match="excerpt"):
        validate_package(p)
    p = package()
    p["accepted_media"][0]["claim_mapping"][0]["claim_id"] = "invented"
    with pytest.raises(PackageError, match="mapping"):
        validate_package(p)


def test_timing_and_complete_subtitle_sequence():
    d = draft()
    scenes, groups, duration = build(d, visuals(), brief(package()), Settings())
    assert scenes[0]["start"] == 0
    assert all(a["end"] == b["start"] for a, b in pairwise(scenes))
    assert duration < 25
    assert [w for g in groups for w in g["tokens"]] == [
        w for s in d.segments for w in tokens(s.text)
    ]
    assert all(i < len(g["tokens"]) for g in groups for i in g["emphasis_indices"])
    assert all(s["depiction"] == "contextual" for s in scenes)
    with pytest.raises(ValueError):
        estimate("It weighs 100 kg.")
    assert estimate("A complicated scientific explanation.") > estimate("A simple small fact.")


def test_unknown_claim_media_duration_and_review_gates():
    d = draft()
    d.segments[1].claim_ids = ["C999"]
    with pytest.raises(PackageError, match="claim"):
        build(d, visuals(), brief(package()), Settings())
    v = visuals()
    v.scenes[0].media_id = "M999"
    with pytest.raises(PackageError, match="media"):
        build(draft(), v, brief(package()), Settings())
    with pytest.raises(PackageError, match="duration"):
        build(draft(), visuals(), brief(package()), Settings(max_seconds=6))
    d = draft()
    r = review(d)
    r.decisions[0].supported = False
    with pytest.raises(PackageError, match="unsupported"):
        review_result(r, d, Settings())
    r = review(d)
    r.decisions.pop()
    with pytest.raises(PackageError, match="coverage"):
        review_result(r, d, Settings())


async def test_enrichment_does_not_invent_when_archived_evidence_missing(tmp_path):
    llm = AsyncMock()
    p, result = await enrich(package(), tmp_path / "missing", llm)
    assert len(p["verified_claims"]) == 1 and not result["attempted"]
    llm.ask.assert_not_called()


async def test_checksum_failure_does_not_accept_changed_asset(tmp_path):
    p = package()
    (tmp_path / "media").mkdir()
    for i in range(3):
        (tmp_path / f"media/{i}.jpg").write_bytes(b"changed")
    out = tmp_path / "output"
    out.mkdir()
    with pytest.raises(PackageError, match="three"):
        await restore_media(p, tmp_path, out, load_config(), AsyncMock())


async def test_pipeline_ready_roundtrip_and_tampered_storyboard(tmp_path, monkeypatch):
    p = package()
    source = tmp_path / "input.json"
    source.write_text(json.dumps(p))

    async def restored(package, *args):
        return package, dict(recovery_requests=0, errors=[])

    monkeypatch.setattr("storytelling.pipeline.restore_media", restored)
    d = draft()
    r = review(d)
    r.decisions.extend(
        [dict(assertion_id="VS" + str(i), supported=True, reason="Context only") for i in []]
    )
    raw = r.model_dump()
    raw["decisions"].append(
        dict(assertion_id="C1", supported=True, reason="Evidence entails claim")
    )
    raw["decisions"] += [
        dict(assertion_id="VS" + str(i), supported=True, reason="Context only") for i in range(1, 4)
    ]
    llm = AsyncMock()
    llm.ask.side_effect = [d, visuals(), Review.model_validate(raw)]
    llm.metrics = lambda: dict(requests=3, tokens=100)
    with Database(None) as db:
        pipeline = Pipeline(
            Settings(enrichment=False), llm, db, load_config(), None, tmp_path / "out"
        )
        production = await pipeline.run(source)
        assert db.query("SELECT status FROM production_status")[0]["status"] == "script_ready"
        validate_production(production)
        assert (tmp_path / "out/report.html").exists()
        bad = copy.deepcopy(production)
        bad["scenes"][1]["start"] += 1
        with pytest.raises(PackageError, match="timeline"):
            validate_production(bad)
        bad = copy.deepcopy(production)
        bad["subtitles"][0]["tokens"].pop()
        with pytest.raises(PackageError, match="subtitle"):
            validate_production(bad)
        with pytest.raises(Exception, match="already script_ready"):
            await Pipeline(Settings(), llm, db, load_config(), None, tmp_path / "again").run(source)
        assert db.query("SELECT status FROM production_status")[0]["status"] == "script_ready"


def test_live_excerpt_context_does_not_license_new_numbers():
    from storytelling.grounding import check_quantities, quantities

    assert quantities("about two hundred kilograms") == quantities("about 200 kilograms")
    check_quantities("two hundred kilograms", [{"text": "about 200 kilograms"}])
    with pytest.raises(PackageError, match="numerical"):
        check_quantities("three hundred kilograms", [{"text": "about 200 kilograms"}])
    d = draft()
    d.segments[1].text = "It ejects about two hundred kilograms per second."
    p = package()
    p["verified_claims"][0]["supporting"][0]["excerpt"] += (
        " It ejects about 200 kilograms per second."
    )
    with pytest.raises(PackageError, match="numerical"):
        build(d, visuals(), brief(p), Settings())


def test_evidence_blocks_split_wikipedia_citation_boundaries():
    from topics.evidence import evidence_blocks

    text = "Water-rich plumes vent from the south polar region.[21] The plumes contain ice particles and water vapour.[22]"
    blocks = evidence_blocks([dict(url="https://en.wikipedia.org/wiki/Enceladus", text=text)])
    assert len(blocks) == 2
    assert all(c.excerpt in text for c in blocks.values())


def test_asset_identifier_cannot_escape_output_directory():
    p = package()
    p["accepted_media"][0]["candidate_id"] = "../../escaped"
    with pytest.raises(PackageError, match="identity"):
        validate_package(p)


async def test_interrupted_generation_resumes_from_durable_draft(tmp_path, monkeypatch):
    from topics.models import Topic
    from topics.state import export_state, restore_state
    from topics.store import Store

    p = package()
    source = tmp_path / "input.json"
    source.write_text(json.dumps(p))
    d = draft()
    saved = dict(
        fingerprint=hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest(),
        updated_at="2000-01-01T00:00:00+00:00",
        draft=d.model_dump(),
    )
    snapshot = tmp_path / "state.json"
    with Database(None) as db:
        Store(db).save(Topic.model_validate(p["topic"]))
        with db.cursor() as cursor:
            cursor.execute(
                "INSERT INTO production_status VALUES (?,?,?)",
                (p["topic"]["topic_id"], "script_generating", json.dumps(saved)),
            )
        export_state(db, snapshot)

    async def restored(package, *args):
        return package, dict(recovery_requests=0, errors=[])

    monkeypatch.setattr("storytelling.pipeline.restore_media", restored)
    raw = review(d).model_dump()
    raw["decisions"].append(
        dict(assertion_id="C1", supported=True, reason="Evidence entails claim")
    )
    raw["decisions"] += [
        dict(assertion_id="VS" + str(i), supported=True, reason="Subject context")
        for i in range(1, 4)
    ]
    llm = AsyncMock()
    llm.ask.side_effect = [visuals(), Review.model_validate(raw)]
    llm.metrics = lambda: dict(requests=2, tokens=100)
    with Database(None) as db:
        restore_state(db, snapshot)
        result = await Pipeline(
            Settings(enrichment=False), llm, db, load_config(), None, tmp_path / "out"
        ).run(source)
        assert result["validation_status"] == "ready"
        assert llm.ask.call_count == 2
        assert db.query("SELECT state FROM topics")[0]["state"] != "published"


def test_enrichment_cannot_append_unsupported_causal_explanation():
    from topics.evidence import explicit_causal_support
    from topics.models import Citation, ClaimDraft

    claim = ClaimDraft(
        text="The subsurface ocean explains continuous plume activity.",
        central=False,
        supporting=[
            Citation(
                url="https://example.org/article",
                excerpt="Scientists found evidence of a subsurface ocean of liquid water.",
            )
        ],
    )
    assert not explicit_causal_support(claim)
    claim.text = "Scientists found evidence of a subsurface ocean of liquid water."
    assert explicit_causal_support(claim)


def test_static_slideshow_requires_targeted_visual_correction():
    v = visuals()
    for scene in v.scenes:
        scene.motion = "none"
    with pytest.raises(PackageError, match="static visual"):
        build(draft(), v, brief(package()), Settings())


def test_single_fact_story_does_not_pad_four_segments():
    from storytelling.models import Segment

    d = draft()
    d.segments.append(
        Segment(segment_id="S4", text="It regrows limbs once more.", claim_ids=["C1"], factual=True)
    )
    with pytest.raises(PackageError, match="single-fact padding"):
        build(d, visuals(), brief(package()), Settings())


def test_invalid_hook_candidate_does_not_discard_supported_alternatives():
    from storytelling.planning import select_supported_hook

    d = draft()
    r = review(d)
    for decision in r.decisions:
        if decision.assertion_id in {"H1", "S1"}:
            decision.supported = False
            decision.reason = "Unsupported mechanism implied"
    assert select_supported_hook(d, r)
    assert d.selected_hook_id == "H2"
    assert d.segments[0].text == d.hooks[1].text
    # Old rejection cannot be silently treated as a review of the changed narration.
    with pytest.raises(PackageError, match="unsupported"):
        review_result(r, d, Settings())
    fresh = review(d)
    next(x for x in fresh.decisions if x.assertion_id == "H1").supported = False
    result = review_result(fresh, d, Settings())
    assert result["rejected_hook_ids"] == ["H1"]
