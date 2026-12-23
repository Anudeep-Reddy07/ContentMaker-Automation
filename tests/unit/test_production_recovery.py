from types import SimpleNamespace

import pytest

from core.schemas import MediaType
from scrapers.pexels import PexelsProvider
from scrapers.unsplash import register_download
from storytelling.models import Draft
from storytelling.pipeline import faithful_revision


def test_rejected_scope_changes_only_failed_fields():
    draft = Draft.model_validate(
        dict(
            title="Which animals hunt?",
            angle="All birds hunt",
            structure="compact",
            hooks=[
                dict(
                    hook_id=f"H{i}", text="Which animals hunt?", claim_ids=["C1"], style="question"
                )
                for i in range(3)
            ],
            selected_hook_id="H0",
            segments=[
                dict(segment_id="S1", text="Which animals hunt?", factual=True, claim_ids=["C1"]),
                dict(
                    segment_id="S2",
                    text="Birds use the same technique.",
                    factual=True,
                    claim_ids=["C1"],
                ),
            ],
            voice="curious",
        )
    )
    claim = "Some birds of prey may use a similar technique."
    corrected = faithful_revision(draft, {"C1": {"text": claim}}, {"S2", "angle"})
    assert corrected.segments[1].text == corrected.angle == claim
    assert corrected.segments[0] == draft.segments[0]
    assert draft.angle == "All birds hunt"
    assert faithful_revision(draft, {"C1": {"text": claim}}, {"S1"}) is None


async def test_mixed_pexels_page_reserves_footage(monkeypatch):
    provider = object.__new__(PexelsProvider)
    provider.cfg = SimpleNamespace(api_key="fixture", base_url="https://example.org")

    async def page(*args, **kwargs):
        return {"photos": [1, 2], "videos": [3, 4]}

    monkeypatch.setattr(provider, "_get_json", page)
    monkeypatch.setattr(
        provider, "_parse_photo", lambda *_: SimpleNamespace(media_type=MediaType.IMAGE)
    )
    monkeypatch.setattr(
        provider, "_parse_video", lambda *_: SimpleNamespace(media_type=MediaType.VIDEO)
    )
    assert {i.media_type for i in await provider.search("fish", limit=2)} == {
        MediaType.IMAGE,
        MediaType.VIDEO,
    }


async def test_tracking_rejects_offsite_location():
    with pytest.raises(ValueError, match="tracking"):
        await register_download(
            None,
            SimpleNamespace(download_location="https://example.org/photos/a/download"),
            "fixture",
        )


def test_resume_counts_each_shared_client_once(tmp_path):
    import json

    from scripts.run_pipeline import story_spend

    for name, n in (("a", 1), ("b", 3)):
        path = tmp_path / name
        path.mkdir()
        (path / "performance.json").write_text(
            json.dumps(dict(groq=dict(requests=n, tokens=10, charged_or_reserved_tokens=500 * n)))
        )
    assert story_spend(tmp_path) == (3, 1500)
    (path / "performance.json").write_text(
        json.dumps(
            dict(
                billing_run="resume",
                groq=dict(requests=1, tokens=70, charged_or_reserved_tokens=70),
            )
        )
    )
    assert story_spend(tmp_path) == story_spend(tmp_path) == (4, 1570)


def test_visual_search_tiers_use_claim_words():
    from core.pipeline import visual_queries

    terms = visual_queries(
        "river otter", "Some river otter populations use swimming and diving to hunt."
    )
    assert terms == ["river otter", "river otter swimming", "river otter diving"]


def test_missing_review_preserves_rejection_and_requires_evidence_decisions():
    from storytelling.pipeline import missing_reviews
    from topics.package import PackageError

    rows = [dict(id="C1"), dict(id="S1")]
    review = SimpleNamespace(decisions=[SimpleNamespace(assertion_id="S1", supported=False)])
    assert missing_reviews(rows, review) == [rows[0]]
    assert not review.decisions[0].supported
    review.decisions *= 2
    with pytest.raises(PackageError):
        missing_reviews(rows, review)


def test_stock_volume_is_not_subject_support():
    from topics.pipeline import media_signals

    wrong = dict(provider="stock", title="sunset", media_type="video")
    relevant = dict(wrong, title="sea otters feeding")
    assert media_signals("sea otter", dict(candidates=[wrong] * 20)) == (0, 0)
    assert media_signals("sea otter", dict(candidates=[relevant] * 20)) == (0.5, 1)
    assert media_signals(
        "sea otter", dict(candidates=[relevant] * 3 + [dict(relevant, provider="second")] * 3)
    ) == (1, 1)


def test_population_cannot_be_invented_from_general_process():
    from topics.evidence import explicit_population

    general = [SimpleNamespace(excerpt="Exploration usually follows a sequence in social insects.")]
    assert not explicit_population("Ants follow a sequence.", general)
    assert not explicit_population("Ants' exploratory behavior follows a sequence.", general)
    assert not explicit_population("Some dinoflagellates produce light.", general)
    assert explicit_population(
        "Mosses produce spores.", [SimpleNamespace(excerpt="Moss produces spores.")]
    )


def test_footage_preference_requires_temporal_coverage_and_subject_score():
    from storytelling.pipeline import prefer_matching_motion

    shot = SimpleNamespace(segment_id="S1", media_id="M1")
    draft = SimpleNamespace(segments=[SimpleNamespace(segment_id="S1", text="Otters swim.")])
    still = dict(media_type="image", subject_score=0.8, final_score=0.86)
    clip = dict(
        media_type="video",
        title="Otters swim",
        duration=8,
        subject_score=0.7,
        final_score=0.85,
        subject_status="verified",
        frame_evidence=[1, 2, 3],
    )
    for score, frames, expected in [(0.7, 3, "M1"), (0.9, 1, "M1"), (0.9, 3, "M2")]:
        clip.update(subject_score=score, frame_evidence=list(range(frames)))
        prefer_matching_motion(
            SimpleNamespace(scenes=[shot]),
            draft,
            {"M1": still, "M2": clip},
            SimpleNamespace(words_per_minute=155),
        )
        assert shot.media_id == expected
