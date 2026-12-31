"""The unified production policy, including recovery from out-of-window speech."""

import hashlib
import itertools
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest

from core.review import require_duration
from database.connection import Database
from scripts.run_phase4 import reconcile, reusable_speech, sha, wav
from scripts.run_phase5 import intervals
from scripts.run_phase7 import authorize
from scripts.shots import beats
from scripts.youtube_api import PublicationError
from storytelling.development import BeatEdits, apply_duration_edit, compact_review, duration_edit
from storytelling.integrity import digest
from storytelling.models import Segment
from storytelling.timing import speech_seconds
from tests.unit.test_phase7 import CHOICES, ENV, PKG
from tests.unit.test_storytelling import draft
from tests.unit.test_topics import source, topic
from topics.config import load
from topics.evidence import EvidenceDraft, ExtractedClaim
from topics.llm import Groq
from topics.models import EvidenceReview, Research
from topics.package import PackageError
from topics.research import Researcher, story_passages
from topics.store import Store
from topics.story import material, narrative_signal, story_brief


def test_archive_places_use_exact_landmarks_and_only_on_a_journey():
    from scripts.shots import event_landmarks

    places = ["At", "North", "Bay,", "then", "South", "Island."]
    words = [dict(display=w) for w in places]
    photos = {
        "a": {"title": "North Bay, evening"},
        "b": {"title": "Ship off South island"},
        "c": {"title": "South River"},
    }
    assert event_landmarks(words, photos) == {"a": "north", "b": "south"}
    assert event_landmarks(words[:3], photos) == {}


def test_rate_modifier_does_not_imply_the_speed_of_a_subject():
    from storytelling.development import clipped_modifiers

    story = draft()
    claim = dict(
        text="The change allows sustained effort in these fibers.",
        supporting=[dict(excerpt="The fast-fatiguing fibers become more resistant to fatigue.")],
    )
    facts = {"C1": claim}
    story.segments[1].text = "The change affects fast muscle fibers."
    assert set(clipped_modifiers(story, facts)) == {"S2"}
    assert "fast-fatiguing" in clipped_modifiers(story, facts)["S2"]
    story.segments[1].text = "The change affects fast-fatiguing fibers."
    assert not clipped_modifiers(story, facts)
    story.segments[1].text = "These fibers can sustain effort."
    assert not clipped_modifiers(story, facts)
    claim["supporting"].append(dict(excerpt="These are also fast muscle fibers."))
    story.segments[1].text = "The change affects fast muscle fibers."
    assert not clipped_modifiers(story, facts)


def test_inspection_budget_carries_prior_charges_and_does_not_reopen_on_resume():
    from scripts.run_pipeline import correction_window

    audit = dict(requests=19, charged_or_reserved=60978)
    assert correction_window(audit, 19, 60978, 12, 1297) == (3, 7200)
    assert correction_window(audit, 21, 66978, 10, -4703) == (1, 1200)
    assert correction_window(audit, 22, 68200, 9, -5925) == (0, 0)
    assert correction_window(audit, 19, 60978, 0, 10) == (0, 6010)
    with pytest.raises(ValueError, match="lost its prior charges"):
        correction_window(audit, 19, 0, 10, 60000)


def test_recover_cutaway_only_from_matching_verified_bytes_once(tmp_path):
    from scripts.run_pipeline import lost_activity

    clip = dict(artifact_path="source.mp4", content_sha256=hashlib.sha256(b"match").hexdigest())
    saved = dict(
        production_package=dict(brief=dict(media={})),
        prior_scripts=[
            dict(script=dict(brief=dict(media={"C": dict(clip, activity_claims=["A"])})))
        ],
        activity_pass=dict(clips=[clip]),
    )
    assert not lost_activity(saved, tmp_path)
    (tmp_path / "source.mp4").write_bytes(b"mismatch")
    assert not lost_activity(saved, tmp_path)
    (tmp_path / "source.mp4").write_bytes(b"match")
    assert lost_activity(saved, tmp_path)
    assert not lost_activity(dict(saved, rebound_activity=True), tmp_path)
    assert not lost_activity(dict(saved, prior_scripts=[]), tmp_path)


def test_alternate_location_has_to_match_passage_claim_and_spoken_beat():
    from topics.media import activity_bindings

    claim = dict(
        text="They heard noises in the woodland.",
        supporting=[dict(excerpt="The forest was quiet at first.")],
    )
    claims = {k: dict(claim, claim_id=k) for k in ("A", "B", "C", "D", "E")}
    claims["A"]["text"] = claims["B"]["text"] = "They heard noises in the forest."
    claims["E"]["text"] = "They left the forest for the beach."
    claims["C"]["supporting"] = []
    claims["D"]["text"] = "They heard surf."
    lines = [
        SimpleNamespace(claim_ids=[k], text="Crossing the woodland." if k != "E" else "Now at sea.")
        for k in claims
    ]
    links = activity_bindings(claims, lines, ("forest canopy", "forest", ["A"]))
    assert links[0]["activity_claims"] == ["A", "B"]
    # A mention in the quote alone cannot authorize a new claim mapping.
    claims["B"]["text"] = "They heard noises in the woodland."
    assert activity_bindings(claims, lines, ("forest canopy", "forest", ["A"]))[0][
        "activity_claims"
    ] == ["A"]
    assert all(
        v["relation"] == "setting_only" and not v["verified_fact_depiction"]
        for v in links[0]["claim_mapping"]
    )


def test_context_pacing_counts_only_eligible_locations_without_double_counting():
    from scripts.shots import footage_windows

    forest = dict(activity_claims=["C1"], context_only="forest")
    audio = dict(
        duration=45,
        media={"A": forest, "B": forest, "C": {}},
        scenes=[
            dict(start=0, end=5, claim_ids=["C2"], narration="The forest is quiet."),
            dict(start=5, end=15, claim_ids=["C1"], narration="They trek through the forest."),
            dict(start=15, end=45, claim_ids=["C1"], narration="They enter the sea."),
        ],
    )
    assert footage_windows(audio, ["A", "B"]) == [(150, 450)]
    assert footage_windows(audio, ["A", "C"]) == [(0, 1350)]


def test_chronology_separates_prior_actions_from_subsequent_use():
    from storytelling.development import narrative_order

    d = draft()
    d.segments.insert(
        -1,
        Segment(
            segment_id="S4",
            claim_ids=["C1"],
            factual=True,
            text="They recovered tools from the mine to escape.",
        ),
    )
    d.segments[1].text = "The workers established temporary shelters on the hill."
    claims = {
        "C1": {
            "supporting": [
                {
                    "excerpt": "After days spent in temporary shelters, they used tools that had been recovered from the mine."
                }
            ]
        }
    }
    revised = narrative_order(d, claims)
    assert revised.segments[1].text == "The workers stayed in temporary shelters on the hill."
    assert (
        revised.segments[2].text
        == "They used tools that had been recovered from the mine to escape."
    )
    assert narrative_order(revised, claims) == revised
    assert (
        narrative_order(
            d, {"C1": {"supporting": [{"excerpt": "They built shelters and recovered tools."}]}}
        )
        == d
    )


def test_edit_repeated_action_keeps_modality_and_named_population():
    from storytelling.development import tighten_links

    d = draft()
    d.segments[1].text = "Thousands of honey bees gather near bees that produce wax."
    d.segments[2].text = "These bees produce wax that may darken."
    claims = {"C1": {"text": "Here, thousands of Cape honey bees gather."}}
    edited = tighten_links(d, claims)
    assert edited.segments[1].text.startswith("Thousands of Cape honey bees")
    assert edited.segments[2].text == "That wax may darken."
    assert d.segments[2].text.startswith("These bees")
    assert tighten_links(edited, claims) == edited
    d.segments[2].claim_ids = ["C2"]
    assert tighten_links(d, {}).segments == d.segments
    claims["C1"]["text"] += " Also thousands of Asian honey bees."
    assert tighten_links(d, claims) == d


def test_edit_return_preview_preserves_different_places_and_timing():
    from storytelling.development import tighten_links

    d = draft()
    a, b = d.segments[1:]
    a.text = "They breed on the coast and then return to the forest."
    b.text = "Adults return to the plains after winter."
    assert tighten_links(d, {}) == d
    b.text = "Adults return to the forest after winter."
    edited = tighten_links(d, {})
    assert edited.segments[1].text == "They breed on the coast."
    assert edited.segments[2] == b
    a.text = "Adults remain in their shelters to rest."
    b.text = "Adults wait in their shelters until the storm ends."
    assert tighten_links(d, {}).segments[2].text == "They wait until the storm ends."


def test_context_retry_keeps_only_observed_current_words(tmp_path):
    from scripts.run_phase4 import RATE, align_master

    segments = [
        dict(
            segment_id=str(i),
            canonical=phrase,
            start_sample=i * RATE,
            speech_samples=RATE * 9 // 10,
            pause_samples=RATE // 10,
        )
        for i, phrase in enumerate(["Ice crushed.", "Next."])
    ]
    calls = []

    def transcribe(pcm, **opts):
        calls.append(opts["initial_prompt"])
        spans = [("Ice", 0, 0.2), ("crush", 0.2, 0.58)]
        if len(pcm) > 16000:
            assert opts["initial_prompt"] is None
            spans = [spans[0], (decoded, 0.2, end), ("Next.", 1.0, 1.4)]
        elif pcm[4000] > 0:
            spans = [("Next.", 0.0, 0.4)]
        words = [SimpleNamespace(word=w, start=a, end=b, probability=0.9) for w, a, b in spans]
        return [SimpleNamespace(words=words)], None

    args = (
        np.repeat([0, 300], RATE),
        segments,
        SimpleNamespace(transcribe=transcribe),
        "Ice",
        tmp_path,
    )
    decoded, end = "crushed", 0.62
    words = align_master(*args)
    assert [w["recognized"] for w in words] == ["Ice", "crushed", "Next."]
    assert words[1]["end_sample"] == round(end * RATE)
    assert not words[1]["vocabulary_prompt_used"] and "following" in words[1]["method"]
    assert calls == [None, "Vocabulary: Ice.", None, None]
    decoded = "crush"
    with pytest.raises(ValueError, match="transcribed as"):
        align_master(*args)
    decoded, end = "crushed", 1.1
    with pytest.raises(ValueError, match="invalid acoustic interval"):
        align_master(*args)


def test_cover_detail_balances_source_label_without_scoring_text(tmp_path):
    from PIL import Image, ImageDraw

    from scripts.run_phase6 import rank_mobile_detail

    candidates = []
    for name, score, y in [("haze", 0.69, 5), ("clear", 0.65, 108)]:
        img = Image.new("RGB", (180, 320), "grey")
        draw = ImageDraw.Draw(img)
        for x in range(0, 180, 8):
            draw.rectangle((x, y, x + 4, y + 66), fill="white")
        img.save(tmp_path / (name + ".png"))
        candidates.append(dict(file=name + ".png", score=score))
    best = rank_mobile_detail(candidates, tmp_path)
    assert best["file"] == "clear.png"
    scores = [c["score"] for c in candidates]
    rank_mobile_detail(candidates, tmp_path)
    assert [c["score"] for c in candidates] == scores


def test_budget_pinned_vocabulary_keeps_completion_and_unknown_usage(monkeypatch):
    from topics import llm

    tok = SimpleNamespace(encode=lambda v, add_special_tokens: SimpleNamespace(ids=v[::4]))
    monkeypatch.setattr(llm, "_oss_tokenizer", lambda: tok)
    prompt = "a" * 6000
    reserve, basis = llm.reserve("openai/gpt-oss-20b", "ask", prompt, {}, 2400)
    assert basis == "oss20b" and 2400 + 1500 + 512 < reserve < 6000
    fallback = llm.reserve("other model", "ask", prompt, {}, 2400)
    assert fallback == (6005 + 2400 + 256, "bytes")
    monkeypatch.setattr(llm, "_oss_tokenizer", lambda: None)
    assert llm.reserve("openai/gpt-oss-20b", "ask", prompt, {}, 2400) == fallback


def test_scope_repair_shares_quotes_preserving_edits_and_exact_ids():
    from storytelling.development import scope_request

    d = draft()
    edits = {k: dict(issue="Narrow", passages=["Verbatim evidence."]) for k in ("C1", "C2")}
    payload = scope_request(
        d, {"C1": dict(text="A"), "C2": dict(text="B")}, {"S2": dict(issue="Qualify")}, edits
    )
    assert payload["quotes"] == {"E1": "Verbatim evidence."}
    assert set(payload["lines"]) == {"C1", "C2", "S2"}
    assert payload["story"]["S1"] == d.segments[0].text
    assert payload["citations"]["S2"] == d.segments[1].claim_ids


def test_spoken_history_keeps_measured_year_and_number_boundaries():
    from scripts.run_phase4 import align, spoken
    from storytelling.grounding import check_quantities, display_numbers, quantities

    text = display_numbers("In nineteen ninety-one, they waited forty-eight hours.")
    assert text == "In 1991, they waited 48 hours."
    assert spoken(text) == "In nineteen ninety one, they waited forty eight hours."
    assert quantities("$250 million") == {250_000_000}
    check_quantities(text, [{"text": "48 hours in 1991"}])
    samples = [(t, n / 5, (n + 1) / 5, 0.96) for n, t in enumerate(spoken(text).split())]
    words = align(text.split(), samples, 0, 96000, "S2")
    assert words[1]["start"] == 0.2 and words[1]["end"] == 0.8
    assert words[4]["start"] == 1.2 and words[4]["end"] == 1.6
    assert len(align(["48"], [("forty-eight", 0, 0.4, 0.93)], 0, 24000, "S")) == 1
    split = [("250", 0, 0.6, 0.95), (",000", 0.6, 1.0, 0.95)]
    assert align(["250,000"], split, 0, 48000, "S")[0]["end_sample"] == 48000
    with pytest.raises(ValueError):
        align(["250"], split, 0, 48000, "S")
    for wrong in ["49", "4.8", "-48", "forty"]:
        with pytest.raises(ValueError):
            align(["48"], [(wrong, 0, 0.3, 0.93)], 0, 20000, "S")
    with pytest.raises(PackageError):
        check_quantities(text, [{"text": "49 hours in 1991"}])


def test_no_incompatible_measurements_or_uncited_dates_in_history():
    from storytelling.grounding import numerical_gap

    def gap(text, passage):
        return numerical_gap(dict(text=text, supporting=[dict(excerpt=passage)]))

    assert gap("It reached 28 miles.", "The cloud reached 28 miles (40 km).")
    assert not gap("It was 9 miles from the base.", "The base was 9 miles (14 km) away.")
    assert gap("On June 15 they left after 48 hours.", "They left after 48 hours.")
    assert not gap("It saved more than 5,000 lives.", "More than 5,000 lives were saved.")


def test_exact_extract_does_not_combine_two_observations_or_change_speaker():
    from storytelling.development import single_passage, source_spill

    first = "In 1989 a rescue team reached the ice shelf."
    other = "In 2010 around one hundred visitors arrived at the base."
    claim = dict(
        text="The rescue team reached the ice shelf in 1989 with 100 visitors.",
        supporting=[dict(url="https://example.org", excerpt=first + " " + other)],
    )
    assert single_passage(claim)["excerpt"] == first
    assert single_passage(dict(claim, contradictory=[other])) is None
    d = draft()
    c = dict(
        text="Salmon transport nutrients inland.",
        supporting=[
            dict(
                excerpt="The nutrients can also wash into estuaries and support invertebrates and waterbirds."
            )
        ],
    )
    d.segments[1].text = "The nutrients provide support for invertebrates and waterbirds."
    assert set(source_spill(d, {"C1": c})) == {"S2"}
    d.segments[1].text = "The fish carry those nutrients inland."
    assert not source_spill(d, {"C1": c})


async def test_search_balances_story_angles_before_truncation():
    from topics.discovery import Discovery

    d = Discovery(None, load())

    def results(**kw):
        return dict(
            query=dict(
                pages=[
                    dict(
                        index=n,
                        title=f"{kw['gsrsearch']} {n}",
                        extract="A detailed event. " * 12,
                        fullurl="https://example.org/",
                    )
                    for n in range(3)
                ]
            )
        )

    d.wiki = AsyncMock(side_effect=results)
    items = await d.leads("History", ["voyage", "excavation"], 6)
    assert [t.title for t in items[:4]] == ["voyage 0", "excavation 0", "voyage 1", "excavation 1"]


async def test_event_photos_use_exact_commons_records_and_file_level_rights():
    from core.config import load_config
    from scrapers.wikimedia import ArticleImages

    cfg = load_config()
    source = ArticleImages(cfg.providers.providers["wikimedia"], cfg.settings, None, "An event")

    def file(name, copyrighted):
        return dict(
            title="File:" + name,
            imageinfo=[
                dict(
                    url="https://upload.wikimedia.org/" + name,
                    mime="image/jpeg",
                    descriptionurl="https://commons.wikimedia.org/wiki/File:" + name,
                    extmetadata={
                        "LicenseShortName": {"value": "Public domain"},
                        "Artist": {"value": "Museum"},
                        "Copyrighted": {"value": copyrighted},
                    },
                )
            ],
        )

    source._get_json = AsyncMock(
        side_effect=[
            {
                "query": {
                    "pages": [
                        dict(images=[{"title": "File:event.jpg"}, {"title": "File:fake.svg"}])
                    ]
                }
            },
            {"query": {"pages": [file("event.jpg", "False"), file("unclear.jpg", "True")]}},
        ]
    )
    results = await source.search("Event", limit=10)
    assert source._get_json.await_args_list[1].args[1]["titles"] == "File:event.jpg"
    assert [m.license_url for m in results] == [
        "https://commons.wikimedia.org/wiki/File:event.jpg#Licensing"
    ]


def test_pcm_and_frame_duration_policy():
    for s in (40, 55.2, 1799 / 30):
        require_duration(s)
    for s in (39.99998, 59.97, 60, 61, float("nan")):
        with pytest.raises(ValueError, match="duration"):
            require_duration(s)
    with pytest.raises(PublicationError, match="duration"):
        authorize(
            dict(PKG, technical=dict(duration=22.5, audio_duration=22.48)),
            dict(CHOICES, channel="UC"),
            "owner",
            "",
            ENV,
        )


def test_story_shape_and_context():
    t = topic()
    assert story_brief(t)["format"] == "behavior"
    basic = narrative_signal(t)
    t.description = "After an expedition returned, researchers discovered why the birds survived."
    assert narrative_signal(t) > basic
    assert story_brief(t)["format"] == "discovery"
    t.category = "History"
    assert story_brief(t)["format"] == "chronology"
    assert story_brief(t)["target_seconds"] >= 50
    t.category = "Mysteries"
    assert story_brief(t)["format"] == "mystery"


def test_weak_proposition_repeated_six_times_needs_more_material():
    line = SimpleNamespace(
        verification_status="Supported",
        text="Rivers carry sediment downstream from mountains to the sea.",
    )
    assert not material([line] * 6)["sufficient"]
    assert material([line] * 6)["usable_words"] == material([line])["usable_words"]


def test_recut_requires_a_material_overreach_even_if_payoff_reuses_one_fact():
    from storytelling.development import exhausted_payoff, relation_edits

    story = draft()
    claims = {"C1": dict(text="The animals return to their forest after breeding.", supporting=[])}
    for segment in story.segments:
        segment.text = "They return to the forest."
    assert not exhausted_payoff(story, claims)
    story.segments[-1].factual = False
    story.segments[-1].text = "They stay hidden until next year."
    assert exhausted_payoff(story, claims)
    assert "S3" in relation_edits(story, claims)
    story.segments[0].text = "The ice crushed their only ship."
    story.segments[1].text = "They lose the ability to sprint."
    claims["C1"]["text"] = "The ice crushed a ship. Leg muscles shift towards endurance."
    assert set(relation_edits(story, claims)) == {"S1", "S2", "S3"}
    claims["C1"]["text"] = "Their sole ship sank. They cannot sprint. They remain until next year."
    assert not exhausted_payoff(story, claims)


async def test_event_recovery_uses_only_archived_passages_and_a_fresh_independent_review(tmp_path):
    from storytelling.content import enrich
    from topics.links import article_body
    from topics.models import ClaimDraft, ResearchDraft, identity
    from topics.research import event_passages, verify

    text = (
        "During the winter of 1915 the vessel drifted in the pack ice. The crew camped on the ice."
    )
    body = text + '\n- 1 2 3 "A discovery that never happened". Archived 2017.'
    assert article_body(body).strip() == text
    doc = source(url="https://en.wikipedia.org/wiki/Example", text=body, reliability_tier=2)
    t = topic("The winter journey")
    t.category = "History"
    cited = dict(url=doc.url, excerpt=text)
    claims = verify(
        ResearchDraft(
            claims=[
                ClaimDraft(
                    text="In 1915 the vessel drifted in the ice.",
                    central=True,
                    risk="quantitative",
                    supporting=[cited],
                )
            ]
        ),
        [doc],
        EvidenceReview(supported_pairs=["0:s:0"], contradicted_pairs=[]),
        "adaptive",
    )
    assert claims[0].verification_status == "Partially supported"
    assert len(event_passages(claims * 2, [doc])) == 1
    assert not event_passages(claims, [doc.model_copy(update={"text": "missing"})])
    archive = tmp_path / "saved.json"
    archive.write_text(
        json.dumps(
            [dict(topic_id=t.topic_id, sources=[doc.model_dump()], claims=[claims[0].model_dump()])]
        )
    )
    package = dict(
        topic=t.model_dump(),
        story_profile=story_brief(t),
        verified_claims=[
            dict(
                claim_id=identity("attempt"),
                text="The expedition set out to cross the ice.",
                supporting=[],
            )
        ],
    )

    async def respond(instruction, payload, schema):
        if schema is EvidenceReview:
            assert len(payload["sources"]) == 1 and len(payload["pairs"]) == 2
            return EvidenceReview(supported_pairs=["0:s:0"], contradicted_pairs=[])
        assert schema is EvidenceDraft and payload["evidence"] == {"E1": text}
        return EvidenceDraft(
            narrative_angle="How did they survive?",
            final_title="Adrift",
            claims=[
                ExtractedClaim(text=line, central=True, risk="ordinary", supporting=["E1"])
                for line in ["The crew camped on the ice.", "The crew escaped in an aircraft."]
            ],
        )

    llm = AsyncMock()
    llm.ask.side_effect = respond
    updated, result = await enrich(package, archive, llm, expand=True)
    assert llm.ask.await_count == 2 and len(updated["verified_claims"]) == 2
    assert [c["text"] for c in result["added"]] == ["The crew camped on the ice."]


def test_event_visual_identity_and_alternate_archival_scans(tmp_path):
    import cv2

    from topics.assets import modern_stand_in, repeat_scans, same_species, species_identity

    identity = species_identity(
        dict(
            category="Nature",
            primary_subject="Island red crab migration",
            description="The Island red crab (Gecarcoidea natalis) moves along the coast.",
        )
    )
    assert identity == ("Island red crab", "Gecarcoidea natalis")
    assert same_species(dict(tags=["red", "crabs", "island"]), identity)
    assert same_species(dict(title="Gecarcoidea natalis 2"), identity)
    assert not same_species(dict(title="Red crab", search_query="Island red crab"), identity)
    assert modern_stand_in(
        dict(provider="pexels", source_page_url="https://pexels.com/video/a-modern-icebreaker-23/")
    )
    assert not modern_stand_in(dict(provider="wikimedia", title="An expedition ship"))
    rng = np.random.default_rng(701)
    scan = rng.integers(0, 255, (400, 540), dtype=np.uint8)
    media = []
    for key, image in (("first", scan), ("different", scan[::-1]), ("trim", scan[15:-14, 16:-19])):
        cv2.imwrite(str(tmp_path / (key + ".jpg")), image)
        media.append(dict(media_type="image", candidate_id=key, artifact_path=key + ".jpg"))
    assert repeat_scans(media, tmp_path) == {"trim"}


def test_split_anecdote_cannot_manufacture_research_depth_or_certainty():
    from storytelling.content import stronger_than_evidence
    from storytelling.integrity import check_meaning

    shared = SimpleNamespace(excerpt="An otter may use a rock to open a shell.")
    facts = [
        SimpleNamespace(
            verification_status="Supported",
            supporting=[shared],
            text=" ".join(f"term{i}{j}" for j in range(15)),
        )
        for i in range(7)
    ]
    depth = material(facts)
    assert depth["source_words"] == len(shared.excerpt.split()) and not depth["sufficient"]
    claims = [{"text": "Some individuals switch tools to reach the kernel."}]
    for line in ("They often switch tools.", "They switch at the exact right moment."):
        with pytest.raises(PackageError):
            check_meaning(line, claims)
    check_meaning("They often switch.", [{"text": "They frequently switch."}])
    assert stronger_than_evidence(
        dict(
            text="The limbs provide stability.",
            supporting=[{"excerpt": "The limbs could contribute to stability."}],
        )
    )
    assert not stronger_than_evidence(
        dict(
            text="The limbs may provide stability.",
            supporting=[{"excerpt": "The limbs could contribute to stability."}],
        )
    )


async def test_targeted_expansion_keeps_verified_setup_and_ignores_invented_reference():
    first = "The crew landed near the harbor after a storm broke the ship's rudder."
    next_steps = [
        "As the storm eased, the captain sent boats ashore to look for a safe anchorage.",
        "The survey found a sheltered cove beyond a narrow channel hidden behind the cliffs.",
        "With the tide rising, sailors secured a rope and towed the damaged vessel through the channel.",
        "Carpenters used timber from the forest to build a replacement rudder on the beach.",
        "The crew sailed home and recorded the entrance to the cove on its charts.",
    ]
    src = source(
        text="\n".join(
            [
                first,
                *next_steps,
                "References",
                "The captain claimed treasure that was never recorded.",
            ]
        ),
        reliability_tier=1,
    )
    t = topic("Storm expedition")
    t.category = "History"
    available = story_passages([src], t)
    assert all("treasure" not in c.excerpt for c in available.values())
    llm = AsyncMock()
    extracts = []

    async def run(instruction, payload, schema):
        if schema is EvidenceReview:
            return EvidenceReview(supported_pairs=list(payload["pairs"]), contradicted_pairs=[])
        assert "order" in payload["development"]
        extracts.append(payload)
        facts = [first] if len(extracts) == 1 else next_steps
        claims = [
            ExtractedClaim(
                text=txt,
                central=True,
                risk="ordinary",
                supporting=[next(k for k, v in payload["evidence"].items() if txt in v)],
            )
            for txt in facts
        ]
        claims.append(
            ExtractedClaim(
                text="A story with no citation.", central=True, risk="ordinary", supporting=["E999"]
            )
        )
        return EvidenceDraft(
            narrative_angle="How did they return?", final_title="The return", claims=claims
        )

    llm.ask.side_effect = run
    with Database(None) as db:
        worker = Researcher(SimpleNamespace(), llm, load(), Store(db))
        worker.store.save(t)
        r = await worker.story_research(
            t, Research(topic_id=t.topic_id, sources=[src], claims=[], accepted=False), [], set()
        )
        assert r.accepted and [c.text for c in r.claims] == [first, *next_steps]
        assert len(extracts) == 2 and extracts[1]["confirmed"] == [first]
        assert llm.ask.await_count == 4


def test_duration_edit_is_local_and_protected():
    before = draft()
    claims = {
        "C1": {"text": "A salamander can regenerate bone."},
        "C2": {"text": "The replacement limb includes new muscle."},
    }
    req = duration_edit(before, claims, 50, 35)
    assert req["unused"] == ["C2"] and req["change_total_words_by"] > 0
    more = Segment(
        segment_id="S2",
        text="The replacement limb includes both bone and muscle as the new limb grows.",
        claim_ids=["C1", "C2"],
        factual=True,
    )
    edits = BeatEdits(segments=[more])
    after = apply_duration_edit(before, edits, req)
    assert after.segments == [before.segments[0], more, before.segments[-1]]
    assert after.segments[1] != before.segments[1]
    smaller = duration_edit(after, claims, 50, 62)
    assert smaller["change_total_words_by"] < 0
    assert apply_duration_edit(after, BeatEdits(segments=[before.segments[1]]), smaller) == before
    for invalid in [dict(segment_id="S1"), dict(segment_id="S3"), dict(claim_ids=["C777"])]:
        with pytest.raises(PackageError):
            apply_duration_edit(before, BeatEdits(segments=[more.model_copy(update=invalid)]), req)
    assert speech_seconds("Rapid precipitation accumulates.") > speech_seconds("Ice can melt.")


def test_measurement_targets_slow_sections_and_checks_changed_event_actor():
    from storytelling.development import anchor_time_clause

    d = draft()
    d.segments[1].text = "People evacuated 48 hours before erupting."
    facts = {"C1": dict(text="Evacuations occurred 48 hours before the eruption.")}
    # No guessing the event or time from the script alone.
    assert anchor_time_clause(d, {"C1": dict(text="A day before the eruption.")}) == d
    assert d.segments[1].text.endswith("before erupting.")
    anchor_time_clause(d, facts)
    assert d.segments[1].text == "People evacuated 48 hours before the eruption."
    d.segments.insert(
        1,
        Segment(
            segment_id="S4",
            text="Scientists prepared hazard maps to show where people faced the greatest risk.",
            claim_ids=["C2"],
            factual=True,
        ),
    )
    facts["C2"] = dict(text="They made a rapid volcanic hazards map.")
    req = duration_edit(d, facts, 53, 64.58)
    assert req["priority"] == ["S4", "S2"]
    assert req["check_singular_in_fact"] == {"S4": ["map"]}
    assert req["target_words"] < req["current_words"]


def test_recut_cannot_inherit_approval_for_changed_passages_or_spoken_lines(monkeypatch):
    from storytelling import pipeline
    from storytelling.content import brief
    from storytelling.integrity import POLICY, seal
    from storytelling.models import WEIGHTS
    from tests.unit.test_storytelling import package

    d = draft()
    content = brief(package())
    old = dict(
        brief=content,
        script=d.model_dump(),
        full_review=dict(
            decisions=[
                dict(
                    assertion_id=k,
                    supported=True,
                    verdict="supported",
                    reason="An exact supported statement.",
                    changed_qualifier=None,
                    corrected_wording=None,
                )
                for k in ("C1", "S1", "S2", "title", "H1", "H2", "H3")
            ],
            scores=dict.fromkeys(WEIGHTS, 0.85),
            issues=[],
        ),
    )
    old["approval"] = dict(policy=POLICY, status="supported", digest=seal(old))
    monkeypatch.setattr(pipeline, "validate_production", lambda p: p)
    d.hooks[-1].text = "Which animals can regenerate?"
    d.segments[1].text = "A new sentence."
    keep = pipeline.unchanged_decisions(old, d, content)
    assert [r.assertion_id for r in keep] == ["C1", "H2"]
    d.hooks = draft().hooks
    body = dict(
        facts={"C1": dict(text="The fact", risk="ordinary", uncertainty=[], evidence=["E1"])},
        quotes={"E1": "Supporting quote"},
    )
    question, preserved = pipeline.scoped_review(old, d, keep, body)
    assert question["assertions"] == [{"id": "S1"}, {"id": "S2"}]
    assert question["sequence"]["S2"][0] == "A new sentence."
    assert question["quotes"] == body["quotes"]
    assert not any(a.assertion_id in ("S1", "S2") for a in preserved)
    d.segments.reverse()
    assert pipeline.scoped_review(old, d, keep, body) is None
    assert pipeline.scoped_review(old, d, [], body) is None
    assert not pipeline.unchanged_decisions(old, d, dict(content, sources=[]))
    old["full_review"]["decisions"][0]["reason"] = "Changed."
    assert not pipeline.unchanged_decisions(old, d, content)


def test_event_roles_and_estimates_survive_timing_edits():
    from storytelling.development import overreach_edits, relation_edits

    d = draft()
    claims = {
        "C1": {"text": "The group drew a risk map."},
        "C2": {"text": "The group distributed an alert system to the officials."},
        "C3": {"text": "Researchers used data to estimate the energy."},
    }
    d.segments[1].text = "The group distributed a risk map to officials."
    d.segments[1].claim_ids = ["C1", "C2"]
    d.segments[2].text = "They measured the energy."
    d.segments[2].claim_ids = ["C3"]
    assert set(relation_edits(d, claims)) == {"S2", "S3"}
    d.segments[1].text = "The group distributed an alert system to officials."
    d.segments[2].text = "They used data to estimate the energy."
    assert not overreach_edits(d, claims)


def test_alignment_retry_can_use_short_geographic_names_without_dictating_transcript():
    from scripts.run_phase4 import alignment_vocabulary

    assert alignment_vocabulary("They left South Georgia and entered the Weddell Sea.") == [
        "South Georgia",
        "Weddell Sea",
    ]
    assert alignment_vocabulary("Weddell Sea.") == []
    assert alignment_vocabulary("They used tiltmeters.") == ["tiltmeters"]


def test_evidence_fallback_undoes_object_swap_even_when_the_verb_is_paraphrased():
    from storytelling.development import relation_edits, restore_predicates

    d = draft()
    d.segments[1].text = "They distributed a risk map to the city."
    d.segments[1].claim_ids = ["C1", "C2"]
    d.segments[2].claim_ids = ["C3"]
    d.segments[2].text = "Scientists used software to measure the heat."
    claims = dict(
        C1=dict(text="The team drew a risk map."),
        C2=dict(text="The team distributed an alert to the city."),
        C3=dict(text="Scientists used software to estimate the heat."),
    )
    attempt = d.model_copy(deep=True)
    attempt.segments[1].text = "They shared the map with the city."
    attempt.segments[2].text = "Scientists estimated how the software worked."
    fixed = restore_predicates(attempt, d, claims)
    assert not relation_edits(fixed, claims)
    assert fixed.segments[1].text == claims["C2"]["text"]
    assert fixed.segments[1].claim_ids == ["C2"]
    assert fixed.segments[2].text == claims["C3"]["text"]
    assert fixed.segments[0] == d.segments[0]


def test_compact_review_does_not_conflate_claims_sharing_a_passage():
    body = dict(
        subject="Voyage",
        selected_hook="H1",
        sources={1: "Journal"},
        source_passages={
            k: dict(source=[1], risk="ordinary", uncertainty=[], verbatim=["Shared exact passage."])
            for k in ["C1", "C2"]
        },
        assertions=[
            dict(id="C1", text="Landing."),
            dict(id="C2", text="Return."),
            dict(id="S1", text="When?", claim_ids=["C2"]),
        ],
    )
    compressed = compact_review(body)
    assert compressed["quotes"] == {"E1": "Shared exact passage."}
    assert compressed["facts"]["C2"]["text"] == "Return."
    assert compressed["assertions"][-1]["claim_ids"] == ["C2"]


def test_unchanged_tts_only_reused_with_matching_voice_cues_and_pcm(tmp_path):
    samples = np.arange(1000, dtype="<i2")
    path = tmp_path / "prior_audio.wav"
    wav(path, samples, 24000)
    settings = {"voice": "af_kore", "speed": 1}
    cue = [dict(text="Say this.", speed=1, pause_ms=160)]
    meta = dict(
        sha256=sha(path),
        synthesis=settings,
        segments=[
            dict(
                start_sample=0,
                speech_samples=2000,
                delivery=cue,
                source_pcm_sha256=hashlib.sha256(samples.tobytes()).hexdigest(),
            )
        ],
    )
    (tmp_path / "prior_audio.json").write_text(json.dumps(meta))
    used = reusable_speech(tmp_path, dict(settings, delivery_digest="different-script"))
    assert np.array_equal(used[digest(cue)], samples)
    assert digest([dict(cue[0], speed=1.1)]) not in used
    assert not reusable_speech(tmp_path, dict(settings, voice="another"))
    wav(path, -samples, 24000)
    assert not reusable_speech(tmp_path, settings)


def test_long_timeline_caption_boundaries_and_shots():
    labels = [f"w{i}" for i in range(130)]
    words = [
        dict(display=label, start=i * 0.4, end=i * 0.4 + 0.35, segment_id="S1")
        for i, label in enumerate(labels)
    ]
    groups = [
        dict(segment_id="S1", start_token=i, end_token=i + 5, tokens=labels[i : i + 5])
        for i in range(0, 130, 5)
    ]
    p = dict(subtitles=groups, scenes=[dict(segment_ids=["S1"])])
    subtitles, scenes = reconcile(
        p, [dict(segment_id="S1", start_sample=0, end_sample=52 * 48000)], words
    )
    a = dict(duration=52, subtitles=subtitles, words=words, scenes=scenes)
    shots = list(beats(a))
    assert shots[0][0] == 0 and shots[-1][1] == 52 * 30 and 14 <= len(shots) <= 22
    assert all(x[1] == y[0] for x, y in itertools.pairwise(shots))
    assert len(intervals(a)) == 130 * 11


def test_restoration_reserves_unknown_attempts_and_prevents_reset():
    client = Groq(None, load(), None)
    client.requests = 2
    client.attempts = [
        dict(provider="gemini", reported_tokens=901, reserved_tokens=0),
        dict(provider="groq", reported_tokens=None, reserved_tokens=1234),
    ]
    client.tokens = 901
    client.reserved_tokens = 2135
    fresh = Groq(None, load(), None)
    fresh.restore_usage(client.metrics())
    assert fresh.metrics() == client.metrics()
    with pytest.raises(ValueError, match="overwrite"):
        fresh.restore_usage(client.metrics())
    with pytest.raises(ValueError, match="inconsistent"):
        Groq(None, load(), None).restore_usage(dict(client.metrics(), requests=1))


async def test_ranked_queue_only_does_next_retrieval_on_demand(tmp_path, monkeypatch):
    from tests.unit.test_storytelling import package
    from tests.unit.test_topics import assessment
    from topics.models import Claim
    from topics.pipeline import Pipeline

    cfg = load().model_copy(update=dict(story_mode=True))
    candidates = [topic("Fox"), topic("Bear"), topic("Wolf")]
    mapping = {
        t.topic_id: assessment().model_copy(
            update={"primary_subject": t.title, "topic_id": t.topic_id}
        )
        for t in candidates
    }
    mocked = AsyncMock(return_value=(mapping, {}))
    monkeypatch.setattr("topics.pipeline.assess", mocked)
    discovery = SimpleNamespace(run=AsyncMock(return_value=candidates), errors=[])
    record = package()

    async def investigate(item):
        return Research(
            topic_id=item.topic_id,
            sources=[source()],
            claims=[Claim.model_validate(record["verified_claims"][0])],
            accepted=True,
        )

    research = SimpleNamespace(run=AsyncMock(side_effect=investigate))
    assets = [
        dict(
            m,
            attribution_text="Creator",
            title="Animal",
            source_page_url="https://example.org/photo",
            creator="Creator",
        )
        for m in record["accepted_media"]
    ]
    media = SimpleNamespace(
        preflight=AsyncMock(return_value=dict(eligible_estimate=5, candidates=[])),
        retrieve=AsyncMock(return_value=assets),
    )
    with Database(None) as db:

        def worker():
            return Pipeline(
                cfg,
                Store(db),
                discovery,
                Groq(None, cfg, db),
                research,
                media,
                tmp_path,
                "research",
            )

        first = worker()
        folder = await first.run(["Animals"])
        assert len(first.selected) == 1 and len(first.queue) == 2
        assert research.run.await_count == media.retrieve.await_count == 1
        second = worker()
        await second.run(["Animals"])
        assert discovery.run.await_count == mocked.await_count == 1
        assert research.run.await_count == media.retrieve.await_count == 2
        assert len(second.queue) == 1
        docs = [json.loads(p.read_text()) for p in (folder / "topic_packages").glob("*.json")]
        assert len({d["topic"]["topic_id"] for d in docs}) == 2 and all(
            d["story_profile"]["minimum_seconds"] == 40 for d in docs
        )


def test_cost_report_never_double_counts_a_cumulative_recovery(tmp_path):
    from scripts.production_report import usage_report

    early = dict(
        provider="gemini", workflow="old", topic_id="bad", reported_tokens=380, reserved_tokens=0
    )
    outage = dict(
        provider="groq", workflow="new", topic_id="good", reported_tokens=None, reserved_tokens=4500
    )
    (tmp_path / "chosen.txt").write_text("good")
    (tmp_path / "research").mkdir()
    (tmp_path / "research/performance.json").write_text(
        json.dumps(dict(groq=dict(attempts=[early])))
    )
    (tmp_path / "phase3/story").mkdir(parents=True)
    (tmp_path / "phase3/story/usage_history.json").write_text(
        json.dumps({"new": dict(attempts=[outage])})
    )
    result = usage_report(tmp_path)
    assert result["total"] == dict(
        requests=2, reported_tokens=380, unknown_reserved=4500, rate_limits=0
    )
    assert result["other_candidates"]["reported_tokens"] == 380
    assert result["subsequent_runs"]["unknown_reserved"] == 4500
    # A recovered assessment for several new leads isn't the last failed topic's cost.
    (tmp_path / "research/performance.json").write_text(
        json.dumps(dict(groq=dict(attempts=[early, dict(early, schema="AssessmentBatch")])))
    )
    result = usage_report(tmp_path)
    assert result["other_candidates"]["reported_tokens"] == 380
    assert result["by_topic"]["shared"]["reported_tokens"] == 380
    assert result["total"]["reported_tokens"] == 760


def test_fallback_after_exhausting_first_assessment_batch(tmp_path):
    from scripts.run_pipeline import more_leads
    from topics.pipeline import pending_leads

    items = [{"topic_id": str(i)} for i in range(8)]
    assessed = {str(i): {} for i in range(6)}
    rejected = items[6:7]
    for name, obj in dict(
        queue=[], discovered_topics=items, assessments=assessed, rejected_topics=rejected
    ).items():
        (tmp_path / f"{name}.json").write_text(json.dumps(obj))
    assert more_leads(tmp_path)
    assert pending_leads(items, assessed, rejected) == [items[-1]]
    (tmp_path / "rejected_topics.json").write_text(json.dumps(items[6:]))
    assert not more_leads(tmp_path)


def test_qualifiers_apply_to_the_current_event_in_a_passage_and_survive_rewording():
    from storytelling.development import lost_scope, pending_edits

    caveat = "It is thought that fish use magnetic fields at sea."
    observation = "Researchers released the fish upstream."
    assert not lost_scope(observation, [caveat + " " + observation])
    assert lost_scope("Fish use magnetic fields at sea.", [caveat])
    assert not lost_scope("Fish may use magnetic fields at sea.", [caveat])
    story = draft()
    story.segments[1].text = "They use magnetic fields."
    story.segments[1].claim_ids = ["C1"]
    story.segments[1].factual = True
    story.segments[-1].text = "They perish shortly afterward."
    story.segments[-1].claim_ids = ["C2"]
    story.segments[-1].factual = True

    def claim(s):
        return dict(text=s, supporting=[dict(excerpt=s)], risk="ordinary")

    claims = {
        "C1": claim("Fish likely use magnetic fields at sea."),
        "C2": claim("Spawning is often followed by death."),
    }
    issues, _ = pending_edits(story, claims)
    assert story.segments[1].segment_id in issues
    assert story.segments[-1].segment_id in issues


def test_long_story_setting_is_bound_to_exact_cited_claims():
    from topics.media import activity_bindings, activity_query

    segments = [
        SimpleNamespace(claim_ids=["C1"], text="The river"),
        SimpleNamespace(claim_ids=["C2"], text="Waves swept across the ocean."),
    ]
    claims = {
        "C1": dict(claim_id="a", text="The river rose."),
        "C2": dict(claim_id="b", text="The open ocean."),
    }
    assert activity_query(claims, segments) is None
    cue = activity_query(claims, segments, locations=True)
    links = activity_bindings(claims, segments, cue)
    assert links[0]["context_only"] == "ocean"
    assert links[0]["activity_claims"] == ["C2"]
    assert not links[0]["claim_mapping"][0]["verified_fact_depiction"]


def test_spoken_story_binds_selected_opening_once_and_checks_all_references():
    from storytelling.development import SpokenStory
    from storytelling.planning import check_draft
    from topics.llm import response_format

    def line(text, key):
        return dict(text=text, claim_ids=[key])

    response = SpokenStory(
        title="Ice at Sea",
        angle="What happened to the crew?",
        hooks=[
            line("Can a ship get stuck?", "C1"),
            line("A ship in the ice.", "C1"),
            line("Where did the crew go?", "C2"),
        ],
        body=[line("The ship stopped in the pack ice.", "C1"), line("The crew went ashore.", "C2")],
    )
    cut = response.draft("chronology")
    assert cut.structure == "story" and cut.selected_hook_id == "H1"
    assert [s.segment_id for s in cut.segments] == ["S1", "S2", "S3"]
    assert cut.segments[0].text == cut.hooks[0].text
    assert cut.segments[0].claim_ids == cut.hooks[0].claim_ids
    assert all(s.factual for s in cut.segments)
    fmt = response_format("openai/gpt-oss-20b", SpokenStory)
    assert fmt["json_schema"]["strict"] and "selected_hook_id" not in str(fmt)
    content = {"claims": {s.claim_ids[0]: dict(text=s.text) for s in cut.segments}}
    check_draft(cut, content)
    cut.segments[2].claim_ids = ["C9"]
    with pytest.raises(PackageError, match="invalid claim reference"):
        check_draft(cut, content)


def test_recover_event_action_requires_independent_review_and_keeps_scope():
    from topics.models import ClaimDraft, ResearchDraft
    from topics.research import event_action, verify

    passage = "The crew of 14 men camped on the ice. The captain and four other members sailed across the bay."
    doc = source("https://example.org/story", text=passage)

    def propose(text):
        return event_action(
            ClaimDraft(
                text=text,
                central=True,
                risk="quantitative",
                supporting=[dict(url=doc.url, excerpt=passage)],
            )
        )

    group = propose("The crew of 14 men camped on the ice.")
    assert group.text == "The crew camped on the ice."
    assert (
        propose("The captain and four other members sailed across the bay.").text
        == "The captain and other members sailed across the bay."
    )
    assert propose("Only a group of 14 men camped on the ice.") is None
    assert propose("The crew of 14 men camped on the ice for 23 days.") is None
    declined = verify(
        ResearchDraft(claims=[group]),
        [doc],
        EvidenceReview(supported_pairs=[], contradicted_pairs=[]),
        "adaptive",
    )
    assert declined[0].verification_status == "Unverified"


def test_reviewer_sees_adjacent_sentence_for_split_qualifier_only_in_article(tmp_path):
    from storytelling.content import complete_passages

    a = "The females remain in burrows and brood their eggs.[4]"
    b = "Guided by the lunar cycle, the females release the eggs."
    url = "https://example.org/article"
    claim = dict(
        text="Females brood until the lunar-timed release of eggs.",
        supporting=[dict(url=url, excerpt=a)],
    )
    pkg = dict(topic=dict(topic_id="abc"), verified_claims=[claim])
    path = tmp_path / "sources.json"
    for body, expected in [
        (a + "\nReferences\n" + b, a),
        (a + " " + b + " More details follow.", a + " " + b),
    ]:
        path.write_text(
            json.dumps([dict(topic_id="abc", sources=[dict(credible=True, url=url, text=body)])])
        )
        complete_passages(pkg, path)
        assert claim["supporting"] == [dict(url=url, excerpt=expected)]


def test_recut_rejects_inferred_emotions_and_opposite_polar_region():
    from storytelling.development import unsupported_limits
    from topics.assets import modern_stand_in

    assert unsupported_limits("They left, brimming with hope.", "They set sail.")
    assert not unsupported_limits("They left, brimming with hope.", "They hoped to arrive early.")
    clip = dict(provider="pexels", source_page_url="https://www.pexels.com/video/arctic-ice/")
    assert modern_stand_in(clip, "Trans-Antarctic crossing")
    assert not modern_stand_in(clip, "Arctic crossing")


def test_padded_cadence_carries_a_spoiler_and_an_invented_actor():
    from storytelling.development import cadence_edits, line_request

    d = draft()
    d.segments = [
        Segment(segment_id=f"S{i}", text=line, claim_ids=["C1"], factual=True)
        for i, line in enumerate(
            ["The crew survived."]
            + ["Wet clothes dried slowly."] * 5
            + ["A vessel returned later.", "The crew survived."],
            1,
        )
    ]
    claims = {"C1": {"text": "Rescuers took the crew home."}}
    for hook in d.hooks:
        hook.claim_ids = ["C1"]
    changes = cadence_edits(d, claims)
    assert {"S1", "S7"} <= changes.keys()
    assert "S8" not in changes
    assert set(line_request(d, claims, changes)["lines"]) == set(changes)
    for i, s in enumerate(d.segments[1:-1]):
        s.text += " fresh" * i
    assert not cadence_edits(d, claims)


def test_archival_ship_loss_constrains_later_rescue_shots():
    from scripts.shots import vessel_loss

    views = {
        "a": {"title": "Fortuna Final Sinking"},
        "b": {"title": "Fortuna under full sail"},
        "c": {"title": "Crew ashore"},
    }
    assert vessel_loss([dict(start=10, display="sank.")], views) == (300, {"a", "b"})
    assert vessel_loss([dict(start=9, display="ashore")], views) == (None, set())


def test_contextual_footage_tracks_spoken_leg_of_journey():
    from topics.assets import location_matches

    clip = dict(context_only="forest", activity_claims=["C1", "C7"])
    assert location_matches(clip, "They return to their forest homes.")
    assert not location_matches(clip, "The females stay along the coast to brood.")
    assert location_matches(
        dict(context_only="ocean", activity_claims=["C1"]), "They arrive at the coast."
    )


def test_migration_direction_timing_and_trigger_are_independent_assertions():
    from storytelling.development import relation_edits

    d = draft()
    c = {
        "C1": dict(
            text="Some birds head toward the ocean and return after breeding. Egg release is lunar-timed.",
            supporting=[],
        )
    }

    def line(i, text):
        return Segment(segment_id=f"S{i}", text=text, claim_ids=["C1"], factual=True)

    d.segments = [
        line(1, "Birds march inland."),
        line(2, "They return immediately after breeding."),
        line(3, "The moon triggers egg release."),
        line(4, "They head toward the ocean."),
    ]
    assert set(relation_edits(d, c)) == {"S1", "S2", "S3"}


def test_failed_timing_expansion_restores_approved_action_without_fiction():
    from storytelling.development import evidence_cut

    before = draft()
    before.segments = [
        Segment(segment_id=f"S{i}", text=t, claim_ids=[k], factual=True)
        for i, (k, t) in enumerate(
            [
                ("C1", "Could they reach the coast?"),
                ("C2", "They traveled by boat."),
                ("C3", "They reached the island."),
            ],
            1,
        )
    ]
    facts = {
        "C1": dict(text="They set out toward the coast."),
        "C2": dict(text="The team sailed north on an open boat."),
        "C3": dict(text="They reached the island."),
    }
    assert evidence_cut(before, before, facts) is None
    extended = before.model_copy(deep=True)
    extended.segments[
        1
    ].text = "They traveled by boat through gale force winds until the hull scraped against gravel beaches."
    revised = evidence_cut(before, extended, facts)
    assert revised.segments[1].text == facts["C2"]["text"]
    assert revised.segments[0] == before.segments[0] and revised.segments[-1] == before.segments[-1]
    assert "gale" in extended.segments[1].text
