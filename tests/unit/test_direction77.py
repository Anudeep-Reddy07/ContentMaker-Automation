"""A truthful story and edit are independent of the encoding or publishing status."""

import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from core.review import require_duration
from database.connection import Database
from scripts.diversity import audit, choose, fingerprint, identities, same_print, windows
from scripts.production_report import usage_report
from scripts.run_phase6 import rank_mobile_detail
from scripts.run_phase7 import authorize, decision
from scripts.youtube_api import PublicationError
from storytelling.development import narrative_order
from storytelling.integrity import digest
from storytelling.models import PhraseRepairs
from storytelling.pipeline import apply_repairs, repair_lines
from storytelling.storyboard import AudienceStory, ListeningChecks, ViewerReview, clarity_defects
from tests.unit.test_phase7 import CHOICES, ENV, PKG
from tests.unit.test_storytelling import draft, package
from tests.unit.test_topics import topic
from topics.illustration import attach
from topics.llm import response_format
from topics.package import PackageError, validate_package
from topics.pipeline import media_signals
from topics.state import export_state, restore_state
from topics.store import Store
from topics.visual_roles import cues, safe_substitute, validate_use

EXPEDITION = dict(primary_subject="Historical Antarctic expedition", category="History")


def test_label_pixels_are_outside_source_motion_measurement():
    from scripts.av_review import motion

    sample = np.zeros((30, 211, 270), dtype=np.uint8)
    sample[:, 51:68] = np.random.default_rng(11).integers(0, 255, (30, 17, 270))
    shot = dict(start_frame=0, end_frame=30, transition_frames=0, illustrative_label=True)
    assert motion(shot, sample, 1080, 211)["near_duplicate_seconds"] > 0.95
    sample[:, 100:117] = sample[:, 51:68]
    assert motion(shot, sample, 1080, 211)["near_duplicate_seconds"] == 0


@pytest.mark.asyncio
async def test_second_footage_batch_can_use_borrowed_connection_pool(tmp_path):
    import httpx

    from core.config import load_config
    from media.downloader import SafeDownloader

    transport = httpx.MockTransport(lambda req: httpx.Response(200, text=req.url.path))
    async with httpx.AsyncClient(transport=transport) as client:
        for query in ("a", "b"):
            dl = SafeDownloader(load_config().settings, client=client, temp_dir=tmp_path)
            assert (await dl.client.get("https://example.org/" + query)).text == "/" + query
            await dl.aclose()
            assert not client.is_closed
    assert client.is_closed
    standalone = SafeDownloader(load_config().settings, temp_dir=tmp_path)
    pool = standalone.client
    await standalone.aclose()
    assert pool.is_closed


def test_story_construction_cannot_read_out_whole_evidence_paragraphs():
    from storytelling.storyboard import copied_paragraphs, timing_scope

    writer = response_format("flash", AudienceStory, google=True)["json_schema"]["schema"]
    assert 6 <= writer["properties"]["body"]["minItems"] < writer["properties"]["body"]["maxItems"]
    story = draft()
    facts = dict(
        C1=dict(
            text="After the road closed, the workers established temporary camps on the coast.",
            supporting=[
                dict(excerpt="After months spent in temporary camps, the workers flew home.")
            ],
        ),
        C2=dict(text="The rest of the group boarded a ferry and returned to the village."),
    )
    story.segments[1].text = " ".join(v["text"] for v in facts.values())
    assert set(copied_paragraphs(story, facts)) == {"S2"}
    assert "established" not in timing_scope(facts["C1"])
    assert "established" in facts["C1"]["text"]  # historical evidence unchanged
    assert timing_scope(facts["C2"]) == facts["C2"]["text"]


def test_repeated_unnamed_actor_and_invalid_extra_edit():
    from storytelling.development import BeatEdits
    from storytelling.storyboard import anonymous_story, limited_edits

    story = draft()
    story.segments[0].text = "An inventor wanted to communicate."
    story.segments[1].text = "The inventor worked in London."
    facts = {"C1": {"text": "Alexander Bell worked in London."}}
    assert anonymous_story(story, facts, {"format": "chronology"})
    story.segments[0].text = "Inventor Alexander Bell wanted to communicate."
    assert not anonymous_story(story, facts, {"format": "chronology"})
    proposals = BeatEdits(
        segments=[
            story.segments[0],
            story.segments[1],
            story.segments[2].model_copy(update={"claim_ids": ["invented"]}),
        ]
    )
    assert limited_edits(proposals, dict(eligible_ids=["S2", "S3"], facts=facts)).segments == [
        story.segments[1]
    ]


def answers(**repairs):
    return SimpleNamespace(
        clarity=ListeningChecks.model_validate(
            {
                k: dict(
                    status="repair" if k in repairs else "pass",
                    line=repairs.get(k, "S1"),
                    note=k + " needs a clear link" if k in repairs else "Reviewed",
                )
                for k in ListeningChecks.model_fields
            }
        )
    )


def test_opening_context_and_unresolved_ending_do_not_depend_on_a_title():
    s = draft()
    s.segments[0].text = "Why did they return?"
    s.segments[-1].text = "Can you guess what comes next?"
    assert set(clarity_defects(s)) == {"S1", "S3"}
    s.segments[0].text = "A small salamander can grow a whole new leg."
    s.segments[-1].text = "The axolotl regains its lost limb."
    assert not clarity_defects(s)
    assert set(clarity_defects(s, answers(connected_story="S2", resolution="S3"))) == {"S2", "S3"}
    with pytest.raises(PackageError, match="unknown line"):
        clarity_defects(s, answers(progression="S19"))


def test_reader_requests_one_link_without_regenerating_supported_lines():
    s = draft()
    failure = clarity_defects(s, answers(accessible_terms="S2"))
    facts = {"C1": {"text": "Axolotls regenerate limbs."}}
    rows = repair_lines(s, facts, failure)
    assert list(rows) == ["S2"]
    update = apply_repairs(
        s,
        rows,
        PhraseRepairs(
            repairs=[dict(segment_id="S2", text="It grows back, right down to the bone.")]
        ),
    )
    assert update.segments[::2] == s.segments[::2] and update.segments[1] != s.segments[1]
    assert update.segments[1].claim_ids == s.segments[1].claim_ids


def test_reader_and_writer_use_distinct_closed_contracts():
    fmt = response_format("openai/gpt-oss-20b", ViewerReview, assertion_ids=("S1", "S2"))
    spec = fmt["json_schema"]["schema"]
    assert spec["properties"]["decisions"]["required"] == ["S1", "S2"]
    assert len(spec["$defs"]["ListeningChecks"]["required"]) == 8
    assert "clarity" in spec["required"]
    writer = response_format("flash", AudienceStory, google=True)["json_schema"]["schema"]
    assert next(iter(writer["properties"])) == "outline"
    assert {"setting", "action", "claim_ids"} <= set(writer["$defs"]["Beat"]["required"])
    with pytest.raises(ValidationError):
        ListeningChecks.model_validate({"subject": dict(status="pass", line="S1", note="A name")})


def test_earlier_recovery_is_not_a_later_action():
    s = draft()
    s.segments[1].text = "They recovered tools from a shed."
    claims = {
        "C1": {"supporting": [dict(excerpt="They used tools that had been recovered from a shed.")]}
    }
    revised = narrative_order(s, claims)
    assert revised.segments[1].text == "They used tools that had been recovered from a shed."
    assert revised.segments[0] == s.segments[0]


def test_contextual_icebreaker_and_environment_never_identify_the_expedition():
    ship = dict(title="An icebreaker passing through sea ice")
    assert safe_substitute(ship, EXPEDITION, "action", "ship passing through sea ice")
    assert not safe_substitute(ship, EXPEDITION, "direct", "expedition")
    assert safe_substitute(dict(title="Frozen ocean"), EXPEDITION, "environment", "sea ice")
    for title in [
        "Arctic sea ice",
        "Ship disaster reenactment",
        "Protesters and rescue ship",
        "Shipwreck victims",
        "3D ship animation",
        "A tourist on a ship",
    ]:
        assert not safe_substitute(dict(title=title), EXPEDITION, "action", "ice ship")
    assert not safe_substitute(dict(title="Beach sunset"), EXPEDITION, "action", "boat rescue")


def test_verified_identity_instead_of_an_animal_search_hit():
    animal = dict(
        category="Animals", primary_subject="Red panda", description="Red panda (Ailurus fulgens)"
    )
    other = dict(title="Giant panda eating", search_query="red panda")
    assert not safe_substitute(other, animal, "direct", "red panda")
    assert not safe_substitute(other, animal, "action", "panda eating")
    assert safe_substitute(
        dict(source_page_url="https://www.pexels.com/video/red-panda-playing-100/"),
        animal,
        "direct",
        "red panda",
    )


def test_stock_is_bound_to_approved_spoken_beats_and_labeled():
    story = draft()
    inputs = package()
    plan = dict(concepts={"S2a": "small boat in waves", "S3e": "ocean waves"})
    cue = cues(EXPEDITION, story.segments, plan["concepts"])[0]
    sample = {**inputs["accepted_media"][0], "media_type": "video", "title": "Small boat at sea"}
    clip = attach(sample, cue, EXPEDITION, story, {"C1": inputs["verified_claims"][0]})
    validate_use(clip, EXPEDITION, plan, story.segments)
    assert clip["visual_use"]["label"] and clip["visual_use"]["segments"] == ["S2"]
    inputs.update(audience_version=1)
    inputs["accepted_media"][0] = clip
    validate_package(inputs)
    clip["claim_mapping"][0]["verified_fact_depiction"] = True
    with pytest.raises(PackageError):
        validate_package(inputs)
    clip["visual_use"]["segments"].append("S3")
    with pytest.raises(ValueError, match="context"):
        validate_use(clip, EXPEDITION, plan, story.segments)


def test_recompressed_and_mirrored_crops_across_providers(tmp_path):
    rng = np.random.default_rng(77)
    raw = np.zeros((360, 540), np.uint8)
    for x, y, r, c in rng.integers([0, 0, 3, 20], [540, 360, 32, 255], size=(240, 4)):
        cv2.circle(raw, (int(x), int(y)), int(r), int(c), -1)
    crop = cv2.resize(raw[38:-28, 40:-48], (350, 222))
    changed = cv2.imdecode(
        cv2.imencode(".jpg", cv2.flip(crop, 1), [cv2.IMWRITE_JPEG_QUALITY, 70])[1], 0
    )
    assert same_print(raw, changed) and not same_print(raw, np.rot90(raw[:300, 60:360]) + 50)
    paths = {}
    media = {}
    for i, (provider, im) in enumerate([("pexels", raw), ("other", cv2.flip(raw, 1))]):
        paths[i + 1] = tmp_path / f"{i}.png"
        cv2.imwrite(str(paths[i + 1]), im)
        media[i + 1] = dict(provider=provider, media_type="image", content_sha256=str(i))
    assert identities(paths, media, {}) == {1: 1, 2: 1}


def test_video_aliases_use_multiple_source_frames():
    arrays = np.random.default_rng(7).integers(0, 255, (12, 80, 80), np.uint8)
    scans = {
        k: SimpleNamespace(hashes=[fingerprint(g) for g in frames])
        for k, frames in [("v", arrays), ("mirror", arrays[:, :, ::-1]), ("other", 255 - arrays)]
    }
    media = {k: dict(media_type="video", media_url=k) for k in scans}
    assert identities(dict.fromkeys(scans), media, scans) == {
        "v": "v",
        "mirror": "v",
        "other": "other",
    }


def media_item(name, role, video=False):
    return dict(
        media_type="video" if video else "image",
        visual_use=dict(role=role, concept=name, label=role == "environment"),
    )


def test_global_photo_budget_spreads_distinct_views_and_blocks_a_slideshow():
    media = {str(i): media_item(str(i), "archive") for i in range(7)}
    options = [
        (1 - 0.01 * i, k, dict(moving=False, local_start=0, layout="cover"))
        for i, k in enumerate(media)
    ]
    grid = [
        (i * 75, (i + 1) * 75, [dict(scene_id=f"S{i}", claim_ids=[])], options) for i in range(8)
    ]
    chosen = choose(grid, media, {}, {k: k for k in media}, None, True)
    facts = audit(chosen, media, 600)
    assert facts["unique_photos"] == 7 and facts["max_photo_reuse"] == 2
    assert len(facts["reuses"]) == 1 and facts["footage_pct"] == 0
    with pytest.raises(ValueError, match="diverse"):
        choose(grid, media, {}, dict.fromkeys(media, "same"), None, True)


def test_real_interval_overlap_cannot_increase_footage():
    media = dict(
        still=media_item("portrait", "archive"), clip=media_item("water", "environment", True)
    )

    def make(key, index, offset):
        use = media[key]["visual_use"]
        return dict(
            identity=key,
            media_id=key,
            start_frame=index * 60,
            end_frame=(index + 1) * 60,
            moving=key == "clip",
            relationship=use["role"],
            illustrative_label=use["label"],
            concept=use["concept"],
            active_fraction=0.7,
            source_start=offset,
            reuse_reason="later event" if index > 1 else "",
        )

    sequence = [make("clip", 0, 1), make("still", 1, 0), make("clip", 2, 4)]
    result = audit(sequence, media, 180, sequence)
    assert json.loads(json.dumps(result)) == audit(
        json.loads(json.dumps(sequence)), media, 180, sequence
    )
    assert result["unique_clips"] == 1 and result["footage_pct"] == 66.7
    assert result["role_pct"]["archive"] == 33.3
    sequence[-1]["source_start"] = 2.9
    with pytest.raises(ValueError, match="repeated source"):
        audit(sequence, media, 180)


def test_manifest_written_before_a_failed_handoff_is_not_a_ready_video(tmp_path):
    from scripts.run_pipeline import needs_render

    t = topic()
    with Database(None) as db:
        Store(db).save(t)
        assert needs_render(db, tmp_path, t.topic_id)
        (tmp_path / "video_package.json").write_text("{}")
        with pytest.raises(ValueError, match="unbound"):
            needs_render(db, tmp_path, t.topic_id)
        record = dict(audio={"status": "audio_ready"}, video={"status": "video_deferred"})

        def save():
            with db.cursor() as c:
                c.execute(
                    "INSERT OR REPLACE INTO production_status(topic_id,status,payload) VALUES(?,?,?)",
                    (t.topic_id, "script_ready", json.dumps(record)),
                )

        save()
        assert needs_render(db, tmp_path, t.topic_id)
        record["publications"] = {"receipt": "pending"}
        save()
        with pytest.raises(ValueError, match="unsafe"):
            needs_render(db, tmp_path, t.topic_id)
        record["video"]["status"] = "video_ready"
        save()
        assert not needs_render(db, tmp_path, t.topic_id)


def test_long_story_cut_grid_keeps_illustrations_on_the_correct_speech():
    scenes = [dict(start=i * 5, end=i * 5 + 5) for i in range(10)]
    grid = list(windows(dict(scenes=scenes, duration=50)))
    assert len(grid) == 20 and grid[0][0] == 0 and grid[-1][1] == 1500
    assert all(a // 150 == (b - 1) // 150 and 45 <= b - a <= 105 for a, b in grid)
    require_duration(40)
    require_duration(59.95)
    for t in [39.999, 59.99, 60]:
        with pytest.raises(ValueError):
            require_duration(t)


def test_a_promising_archival_lead_gets_credit_for_multiple_settings():
    baseline = dict(
        candidates=[dict(provider="wikimedia", title="Arctic journey", media_type="image")]
    )
    expanded = dict(
        baseline, illustration_leads={"storm": ["a", "b", "c"], "forest": ["b", "c", "d"]}
    )
    available, motion = media_signals("Arctic journey", expanded)
    same, none = media_signals("Arctic journey", baseline)
    assert available == same and motion > none
    expanded["illustration_leads"]["forest"] = []
    assert media_signals("Arctic journey", expanded)[1] < motion


def test_revision_reports_inherited_cost_without_billing_it_twice(tmp_path):
    (tmp_path / "research").mkdir()
    (tmp_path / "phase3/story").mkdir(parents=True)

    def ledger(run, count, reservation=0):
        return dict(
            attempts=[
                dict(
                    workflow=run,
                    provider="groq",
                    schema="ViewerReview",
                    reported_tokens=count,
                    reserved_tokens=reservation,
                )
            ]
        )

    (tmp_path / "research/performance.json").write_text(json.dumps(dict(groq=ledger("old", 80))))
    (tmp_path / "av_revision.json").write_text(
        json.dumps(dict(history={"old": ledger("old", None, 150)}))
    )
    (tmp_path / "phase3/story/usage_history.json").write_text(
        json.dumps(dict(new=ledger("new", 92), retry=ledger("retry", 20)))
    )
    report = usage_report(tmp_path)
    assert report["total"]["reported_tokens"] == 112 and report["subsequent_runs"]["requests"] == 1
    assert (
        report["inherited_usage"]["unknown_reserved"] == 150
        and report["inherited_usage"]["reported_tokens"] == 80
    )


def test_restored_review_never_confers_an_upload_approval(tmp_path):
    path = tmp_path / "state.json"
    subject = topic()
    package = dict(
        PKG, topic_id=subject.topic_id, editorial={"score": 100, "clarity": {"subject": "pass"}}
    )
    with Database(None) as db:
        Store(db).save(subject)
        with db.cursor() as cur:
            cur.execute(
                "INSERT INTO production_status(topic_id,status,payload) VALUES(?,?,?)",
                (subject.topic_id, "script_ready", json.dumps(dict(release=package))),
            )
        export_state(db, path)
    with Database(None) as db:
        restore_state(db, path)
        restored = json.loads(db.query("SELECT payload FROM production_status")[0]["payload"])[
            "release"
        ]
        req = decision(restored, "publish", "UC", CHOICES)
        with pytest.raises(PublicationError, match="human_review"):
            authorize(restored, req, "owner", digest(req), ENV)


def test_highest_scoring_mobile_cover_is_retained(tmp_path):
    candidates = []
    data = np.random.default_rng(42).integers(0, 255, (320, 180), np.uint8)
    for i in range(3):
        name = f"{i}.png"
        Image.fromarray(data if i == 2 else np.full_like(data, 90)).save(tmp_path / name)
        candidates.append(dict(file=name, score=0.81))
    assert rank_mobile_detail(candidates, tmp_path) is candidates[2]
    assert candidates[2]["score"] == max(c["score"] for c in candidates)


def test_detect_unattested_hazard_and_premature_resolution_in_copied_outline():
    from storytelling.storyboard import notes_instead_of_story, story_conflicts

    story = draft()
    s = story.segments[1]
    first = "The entire party returned home after several days at sea."
    other = "They traveled from the camp to a village across the river."
    story.segments[0].text = "The group was caught in a storm."
    story.segments[1].text = first
    story.segments.insert(2, s.model_copy(update={"segment_id": "S4", "text": other}))
    story.segments[-1].text = "Everyone returned home."
    history = {"format": "chronology"}
    facts = {"C1": {"text": first}, "C2": {"text": other}}
    assert set(story_conflicts(story, facts, history)) == {"S1", "S2"}
    assert notes_instead_of_story(story, facts, history)
    story.segments[0].text = "The party started at a camp."
    assert not notes_instead_of_story(story, facts, history)


async def test_reader_wire_format_rejects_unsupported_with_compact_reason(monkeypatch):
    import httpx

    from topics.config import load
    from topics.llm import Groq

    monkeypatch.setenv("GROQ_API_KEY", "test")
    cfg = load()
    cfg.model = "openai/gpt-oss-20b"

    def respond(req):
        if req.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": cfg.model}]})
        wire = json.loads(req.content)
        schema = wire["response_format"]["json_schema"]["schema"]
        assert set(schema["$defs"]["MeaningDecision"]["properties"]) == {"reason", "verdict"}
        response = dict(
            decisions=dict(
                S2=dict(reason="The first event was placed last.", verdict="unsupported")
            ),
            scores={},
            issues=[],
            clarity=answers().clarity.model_dump(),
            omit_visuals=[],
        )
        return httpx.Response(
            200,
            json={
                "usage": {"total_tokens": 114},
                "choices": [dict(finish_reason="stop", message={"content": json.dumps(response)})],
            },
        )

    with Database(None) as db:
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as c:
            llm = Groq(c, cfg, db)
            review = await llm.ask("Review", dict(assertions=[dict(id="S2")]), ViewerReview)
            assert not review.decisions[0].supported and llm.tokens == 114
            assert review.decisions[0].corrected_wording is None


def test_reader_recovery_has_one_nonrenewable_allocation(tmp_path):
    from scripts.run_pipeline import reserve_final_audit

    t = topic()
    root = tmp_path / "phase3/story"
    root.mkdir(parents=True)
    (root / "usage_history.json").write_text(
        json.dumps(
            {
                "old": {
                    "attempts": [
                        dict(
                            schema="ViewerReview",
                            provider_code="json_validate_failed",
                            reserved_tokens=6400,
                        )
                    ]
                }
            }
        )
    )
    revision = dict(topic_id=t.topic_id, source_run="1", token_limit=35000, request_limit=12)
    path = tmp_path / "av_revision.json"
    with Database(None) as db:
        Store(db).save(t)
        with db.cursor() as cur:
            cur.execute(
                "INSERT INTO production_status(topic_id,status,payload) VALUES(?,?,?)",
                (
                    t.topic_id,
                    "script_deferred",
                    json.dumps(dict(av_origin="1", audience_story={"body": ["draft"]})),
                ),
            )
        reserve_final_audit(db, revision, path)
        assert revision["corrective_audit"]["additional_tokens"] == 16000
        prior = path.read_bytes()
        reserve_final_audit(db, revision, path)
        assert prior == path.read_bytes() and "6400" in (root / "usage_history.json").read_text()


async def test_strict_reader_rejection_switches_transport_but_cannot_approve_partial_data(
    monkeypatch,
):
    from unittest.mock import AsyncMock

    import httpx

    from topics.config import load
    from topics.llm import Deferred, Groq

    monkeypatch.setenv("GROQ_API_KEY", "test")
    monkeypatch.delenv("READER_JSON_RECOVERY", raising=False)
    monkeypatch.setattr("topics.llm.asyncio.sleep", AsyncMock())
    cfg = load()
    cfg.model = "openai/gpt-oss-20b"
    formats = []

    def respond(req):
        if req.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": cfg.model}]})
        wire = json.loads(req.content)
        formats.append(wire["response_format"]["type"])
        if len(formats) == 1:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "code": "json_validate_failed",
                        "failed_generation": '{"decisions":{"unexpected_personal_data":"irrelevant"}}',
                    }
                },
            )
        response = dict(
            decisions={},
            scores={},
            issues=[],
            clarity=answers().clarity.model_dump(),
            omit_visuals=[],
        )
        return httpx.Response(
            200,
            json={
                "usage": {"total_tokens": 103},
                "choices": [dict(finish_reason="stop", message={"content": json.dumps(response)})],
            },
        )

    with Database(None) as db:
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as c:
            llm = Groq(c, cfg, db)
            with pytest.raises(Deferred, match="incorrect review coverage"):
                await llm.ask("Review", dict(assertions=[dict(id="S2")]), ViewerReview)
            assert formats == ["json_schema", "json_object"]
            assert llm.reserved_tokens == llm.attempts[0]["initial_reservation"] + 103
            assert "unexpected_personal_data" not in json.dumps(llm.attempts)
            assert llm.attempts[0]["failure_shape"]["missing_ids"] == ["S2"]


def test_prior_salvage_is_not_a_new_event_and_organizing_does_not_imply_personal_return():
    from storytelling.storyboard import chronology_edits

    story = draft()
    c = {
        "C1": {
            "text": "A coordinator arranged a rescue for the crew.",
            "supporting": [
                {"excerpt": "The crew used tools that had been salvaged from their boat."}
            ],
        }
    }
    story.segments[1].text = "They then salvaged tools near the shore."
    story.segments[2].text = "She returned for the crew."
    assert set(chronology_edits(story, c)) == {"S2", "S3"}
    story.segments[1].text = "They used tools they had already salvaged."
    story.segments[2].text = "She coordinated the crew's rescue."
    assert not chronology_edits(story, c)
    story.segments[1].text = "They used salvaged tools."
    assert not chronology_edits(story, c)
    assert cues(EXPEDITION, story.segments, dict(S2e="arctic ice floe"))[0].query == "ice floe"


def test_adjacent_citations_can_still_repeat_the_same_action():
    from storytelling.storyboard import echoed_action, polish_edit

    story = draft()
    story.segments[1].text = "They planned a search operation."
    story.segments[2].text = "The search operation began."
    assert set(echoed_action(story)) == {"S2", "S3"}
    story.segments[1].text = "They reached a rocky island for food."
    story.segments[2].text = "They searched for supplies."
    revised = polish_edit(story, {"S2"}, {"C1": {"text": "They reached an island."}})
    assert revised.segments[1].text == "They reached an island."
    assert revised.segments[2].text == story.segments[2].text


def test_coordinating_help_does_not_authorize_a_new_vehicle_or_journey():
    from storytelling.storyboard import chronology_edits, coordination_edit

    story = draft()
    story.segments.append(
        story.segments[-1].model_copy(update={"segment_id": "S4", "claim_ids": ["C3"]})
    )
    story.segments[1].text = "Lea planned a mission to the canyon."
    story.segments[2].text = "She flew the helicopter to the canyon."
    story.segments[2].claim_ids = ["C2"]
    claims = {
        "C1": {
            "text": "Lea organized a mission to help the remaining hikers stranded in the canyon."
        },
        "C2": {"text": "Lea organized a mission to help the hikers left in the canyon."},
        "C3": {"text": "The hikers made it home."},
    }
    assert "S3" in chronology_edits(story, claims)
    cut = coordination_edit(story, claims)
    assert cut.segments[1].text == "The remaining hikers were stranded in the canyon."
    assert cut.segments[2].text == "Lea organized a mission to help them."
    assert cut.segments[::3] == story.segments[::3] and not chronology_edits(cut, claims)
    assert "helicopter" in story.segments[2].text
    claims["C2"]["text"] = claims["C2"]["text"].replace("canyon", "gorge")
    assert coordination_edit(story, claims) is None
    claims["C2"]["text"] = "Lea flew the helicopter to coordinate assistance."
    assert not chronology_edits(story, claims)


def test_environmental_alternatives_have_their_own_spoken_scope_and_geography():
    from topics.visual_roles import physical_settings

    story = draft()
    story.segments[1].text = "The crew had to camp on the ice."
    story.segments[2].text = "The rest had reached land."
    setting = physical_settings(story.segments, {"S1e": "northern sea ice"}, EXPEDITION)
    assert [(cue.query, cue.segments) for cue in setting] == [("sea ice", ["S1", "S2"])]
    assert not safe_substitute(
        dict(title="Boating on a sunny lake"), EXPEDITION, "action", "small boat sailing"
    )
    assert not safe_substitute(dict(title="Urban canal"), EXPEDITION, "environment", "sea ice")
    assert safe_substitute(
        dict(title="Frozen island shores"), EXPEDITION, "environment", "polar island coast"
    )
    assert not safe_substitute(
        dict(title="Grassy island"), EXPEDITION, "environment", "polar island coast"
    )


def test_nearby_perceptual_hashes_need_real_motion_and_independent_frame_scores(monkeypatch):
    from copy import deepcopy

    from core.config import load_config
    from core.schemas import FrameAnalysis
    from scripts import shots
    from topics import illustration

    frames = [
        FrameAnalysis(
            timestamp_s=i,
            quality_score=0.85,
            subject_score=0.88,
            semantic_score=0.85,
            phash=f"{i:016x}",
            is_duplicate_of=0 if i else None,
        )
        for i in range(4)
    ]
    sample = SimpleNamespace(frames=frames, local_path="test")
    sample.model_copy = lambda **kw: deepcopy(sample)
    motion = np.zeros((13, 3))
    monkeypatch.setattr(shots, "_scan", lambda *args: SimpleNamespace(start=0, flow=motion))
    monkeypatch.setattr(shots, "_best", lambda *args: (1, {}))
    monkeypatch.setattr(
        illustration,
        "asset_record",
        lambda a, f: dict(
            frame_evidence=[v.timestamp_s for v in a.frames if v.is_duplicate_of is None]
        ),
    )

    def result():
        return illustration.moving_evidence(sample, None, load_config().scoring)["frame_evidence"]

    assert result() == [0]
    motion[:, 0] = 2
    motion[:, 2] = 7
    assert result() == [0, 1, 2, 3]
    assert sample.frames[-1].is_duplicate_of == 0
    sample.frames[1].semantic_score = 0.06
    assert result() == [0]
    sample.frames[1].semantic_score = 0.85
    for f in sample.frames:
        f.phash = "abc"
    assert result() == [0]


def test_winter_water_stays_eligible_but_a_green_treeline_is_detected():
    from scripts.shots import green_horizon

    frame = np.full((150, 240, 3), (140, 175, 201), np.uint8)
    frame[70:] = [14, 90, 140]
    frame[45:70, 110:118] = [20, 76, 25]
    assert not green_horizon(frame)
    frame[50:67, :121] = [41, 70, 22]
    assert green_horizon(frame)


def test_archive_spacing_keeps_shot_permissions_and_exact_beat_links():
    from scripts.diversity import archive_spacing

    photos = [(1, str(k), dict(moving=False)) for k in range(5)]
    archive = [
        (75 * i, 75 * (i + 1), [dict(scene_id=str(i), start=2.5 * i, end=2.5 * (i + 1))], photos)
        for i in range(5)
    ]
    action = (375, 450, [], [(1, "boat", dict(moving=True))])
    output = list(archive_spacing([*archive, action]))
    assert output[-1] == action
    assert len(output) == 5
    assert [s["scene_id"] for s in output[1][2]] == ["1", "2"]
    assert max(end - start for start, end, *_ in output) <= 108
    archive[2] = (*archive[2][:3], photos[:3])
    assert list(archive_spacing(archive)) == archive


def test_longer_clip_uses_verified_motion_and_cannot_steal_a_different_beat(monkeypatch):
    from scripts import shots

    edit = [
        dict(
            identity=k,
            media_id=k,
            scene_ids=[beat],
            start_frame=i * 75,
            end_frame=(i + 1) * 75,
            moving=k == "boat",
            local_start=2,
            source_start=22,
        )
        for i, (k, beat) in enumerate([("a", 1), ("boat", 1), ("b", 2)])
    ]

    def best(scan, duration, used):
        return (1, dict(local_start=1)) if duration < 3.1 else None

    monkeypatch.setattr(shots, "_best", best)
    shots.linger_on_action(edit, [dict(start=t) for t in (1.6, 2, 5.3)], {"boat": None})
    assert [(s["start_frame"], s["end_frame"]) for s in edit] == [(0, 60), (60, 150), (150, 225)]
    assert edit[1]["source_start"] == 21
    assert edit[1]["duration"] == 3


async def test_search_timeout_does_not_repeat_or_discard_other_catalogues():
    from unittest.mock import AsyncMock

    from core.config import load_config
    from core.pipeline import Phase1Pipeline, PipelineOptions

    pipe = Phase1Pipeline(
        load_config(), PipelineOptions(topic="fish", offline=True, run_id="r/media/t")
    )
    queries = [SimpleNamespace(text=t) for t in ("reef", "coral", "ocean")]
    stalled = SimpleNamespace(search=AsyncMock(side_effect=TimeoutError))
    first = await pipe._search_provider("smk", stalled, queries, 10)
    second = await pipe._search_provider("smk", stalled, queries, 10)
    assert first.stats.timeouts == 1 and second.stats.status == "skipped"
    assert stalled.search.await_count == 1 and not pipe._empty_searches
    other = SimpleNamespace(search=AsyncMock(return_value=[]))
    ok = await pipe._search_provider("openverse", other, queries, 10)
    assert ok.stats.status == "ok" and ok.stats.queries_sent == 3


def test_population_is_illustratable_without_claiming_documentary_identity():
    subject = dict(category="Nature", primary_subject="Coastal whale feeding")
    story = draft()
    story.segments[0].text = "Humpback whales have been spotted along this coast."
    story.segments[1].text = "Fin whales were spotted there too."
    facts = {
        "C1": dict(
            text="Observers saw fin and humpback whales.",
            claim_id="C1",
            supporting=[dict(excerpt="Researchers saw fin whales and humpback whales.")],
        )
    }
    for s in story.segments:
        s.claim_ids = ["C1"]
    plan = dict(concepts={}, role_version=3)
    cue = next(c for c in cues(subject, story.segments, {}, facts) if c.query == "humpback whale")
    assert cue.representative and "S1" in cue.segments and "S2" not in cue.segments
    clip = attach(
        dict(title="A humpback whale in the ocean", media_type="video"), cue, subject, story, facts
    )
    validate_use(clip, subject, plan, story.segments, facts)
    assert clip["visual_use"]["label"] and not safe_substitute(clip, subject, "direct", cue.query)
    with pytest.raises(ValueError):
        validate_use(clip, subject, plan, story.segments, {})
    for title in ("A whale", "Humpback whale at a zoo", "Dolphin and humpback whale"):
        with pytest.raises(ValueError):
            validate_use({**clip, "title": title}, subject, plan, story.segments, facts)


def test_observations_do_not_establish_cooperation_exclusion_or_cause():
    from storytelling.content import stronger_than_evidence
    from storytelling.storyboard import story_conflicts

    source = dict(supporting=[dict(excerpt="Rare sightings. The fish may have followed prey.")])
    for claim in ("The ice prevented access.", "Fish followed their prey."):
        assert stronger_than_evidence(dict(source, text=claim))
    assert not stronger_than_evidence(dict(source, text="Fish may have followed their prey."))
    story = draft()
    for seg, line in zip(
        story.segments,
        ["They worked together to feed.", "They smelled the fish.", "They fed in a group."],
        strict=True,
    ):
        seg.text = line
        seg.claim_ids = ["C1"]
    facts = {"C1": dict(text="The animals were observed feeding in groups.")}
    assert set(story_conflicts(story, facts, dict(format="behavior"))) == {"S1", "S2"}


def test_delivery_spelling_never_licenses_a_missing_syllable():
    from scripts.run_phase4 import alignment_vocabulary, key, spoken

    line = "A minke whale."
    assert spoken(line) == "A minky whale."
    assert "minke" in alignment_vocabulary(line)
    assert key("minke") != key("mink")


def test_tentative_explanation_does_not_make_an_independent_observation_tentative():
    from storytelling.development import qualification_edits

    story = draft()
    a, b, c = story.segments
    for line in story.segments:
        line.claim_ids = ["C1"]
        line.factual = True
    a.text = "Capelin relocated their feeding grounds to the Greenland Sea."
    b.text = "The whales followed the capelin to the Greenland Sea."
    c.text = "The whales may have followed those fish."
    claim = dict(
        text="Whales appear to have followed capelin, a fish that moved its feeding grounds to the Greenland Sea.",
        supporting=[
            dict(
                excerpt="Capelin gradually relocated their feeding grounds to the Greenland Sea. The whales appear to have followed their prey."
            )
        ],
    )
    assert set(qualification_edits(story, {"C1": claim})) == {"S2"}
    claim["supporting"][0]["excerpt"] = (
        "Capelin may have moved their feeding grounds to the Greenland Sea. The whales appear to have followed."
    )
    assert set(qualification_edits(story, {"C1": claim})) == {"S1", "S2"}
    claim["supporting"][0]["excerpt"] = (
        "Capelin never relocated their feeding grounds to the Greenland Sea. The whales appear to have followed."
    )
    assert "S1" in qualification_edits(story, {"C1": claim})


def test_more_sightings_do_not_mean_daily_dominance():
    from storytelling.storyboard import story_conflicts

    story = draft()
    for seg, text in zip(
        story.segments,
        [
            "They now dominate the waters.",
            "Observers watch them daily.",
            "They are seen more often.",
        ],
        strict=True,
    ):
        seg.text = text
        seg.claim_ids = ["C1"]
    facts = {"C1": dict(text="Observers see this species more often.")}
    assert set(story_conflicts(story, facts, dict(format="discovery"))) == {"S1", "S2"}


def test_hook_echo_removal_keeps_visual_cues_aligned():
    line = dict(text="Red crabs leave the forest.", claim_ids=["C1"])
    story = AudienceStory.model_validate(
        dict(
            outline=dict.fromkeys(
                (
                    "central_story",
                    "takeaway",
                    "interesting_detail",
                    "setup",
                    "turn",
                    "payoff",
                    "avoid",
                ),
                "A migration",
            ),
            title="Red Crabs",
            angle="Where do they go?",
            hooks=[line] * 3,
            body=[
                dict(line, action="crabs leaving", setting="tree roots"),
                dict(
                    text="They cross the road.",
                    claim_ids=["C2"],
                    action="crabs moving",
                    setting="road",
                ),
                dict(
                    text="The crabs reach the sea.",
                    claim_ids=["C3"],
                    action="water",
                    setting="coast",
                ),
            ],
        )
    )
    assert "S2" in clarity_defects(story.draft("behavior"))
    edited = story.without_echo()
    script = edited.draft("behavior")
    assert script.segments[1].text == "They cross the road."
    assert edited.concepts(script)["S2e"] == "road"
    assert not clarity_defects(script)
    assert story.body[0].setting == "tree roots"


async def test_writer_planning_stays_within_same_cap_and_provider_bill(monkeypatch):
    import httpx

    from topics.config import load
    from topics.evidence import EvidenceDraft
    from topics.llm import Groq

    model = "gemini-3.1-flash-lite"
    monkeypatch.setenv("GEMINI_API_KEY", "fixture")
    monkeypatch.setenv("GEMINI_TASKS", "EvidenceDraft")
    monkeypatch.setenv("GEMINI_MODEL", model)

    def handle(req):
        if req.method == "GET":
            return httpx.Response(
                200,
                json=dict(
                    models=[
                        dict(name="models/" + model, supportedGenerationMethods=["generateContent"])
                    ]
                ),
            )
        config = json.loads(req.content)["generationConfig"]
        assert config["thinkingConfig"]["thinkingLevel"] == "low"
        assert config["maxOutputTokens"] == load().completion_tokens
        body = dict(
            narrative_angle="Why did they run?",
            final_title="A migration",
            claims=[
                dict(
                    text="The crabs ran to the sea.",
                    central=True,
                    risk="ordinary",
                    supporting=["E1"],
                )
            ],
        )
        return httpx.Response(
            200,
            json=dict(
                candidates=[
                    dict(finishReason="STOP", content={"parts": [{"text": json.dumps(body)}]})
                ],
                usageMetadata=dict(
                    totalTokenCount=400,
                    promptTokenCount=165,
                    candidatesTokenCount=110,
                    thoughtsTokenCount=125,
                ),
            ),
        )

    with Database(None) as db:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            llm = Groq(client, load(), db)
            for _ in range(2):
                await llm.ask("Draft", dict(E1="The crabs ran to the sea."), EvidenceDraft)
            assert llm.cache_hits == 1 and llm.requests == 1
            assert llm.tokens == llm.reserved_tokens == 400
            assert llm.attempts[0]["thinking_tokens"] == 125
