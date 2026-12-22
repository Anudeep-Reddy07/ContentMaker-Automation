from types import SimpleNamespace

import pytest

from core.pipeline import reserve_footage
from core.schemas import MediaType
from scripts.run_phase4 import RATE, align
from storytelling.grounding import check_quantities
from storytelling.integrity import check_meaning
from topics.package import PackageError


def match(display, heard, confidence=0.95):
    return align(
        display.split(),
        [(w, i / 5, (i + 1) / 5, confidence) for i, w in enumerate(heard.split())],
        0,
        3 * RATE,
        "S1",
    )


def test_measured_forms_keep_real_boundaries():
    result = match("Don't count 100", "do not count one hundred")
    assert [w["end"] for w in result] == [0.4, 0.6, 1]
    for bad in ["do count one hundred", "do not count two hundred", "do not count hundred"]:
        with pytest.raises(ValueError):
            match("Don't count 100", bad)


def test_parallel_taxonomic_spellings_require_context():
    words = match("Pyrrophyta or Pyrrhophyta", "Pyrrhophyta or Pyrrhophyta")
    assert words[0]["warnings"]
    with pytest.raises(ValueError):
        match("Pyrrophyta", "Pyrrhophyta")
    with pytest.raises(ValueError):
        match("Pyrrophyta or Pyrrhophyta", "Pyrrhophyta or Pyrrhophyta", 0.01)


def test_minor_overlaps_only():
    rows = [("Take", 0, 0.4, 1), ("care", 0.39, 0.6, 1)]
    assert align(["Take", "care"], rows, 0, RATE, "S")[1]["start"] == 0.4
    with pytest.raises(ValueError):
        align(["Take", "care"], [rows[0], ("care", 0.25, 0.6, 1)], 0, RATE, "S")


def test_reserve_only_distinct_footage():
    def item(i, n):
        return SimpleNamespace(
            candidate_id=i,
            media_type=MediaType.VIDEO if n else MediaType.IMAGE,
            frames=[SimpleNamespace(is_duplicate_of=None)] * n,
        )

    pool = [item(1, 0), item(2, 0), item(3, 1), item(4, 4)]
    assert [m.candidate_id for m in reserve_footage(pool, 2)] == [1, 4, 2, 3]


def test_paraphrase_and_numerical_equivalence():
    claims = [dict(text="Some species can grow to approximately 100 centimeters.")]
    check_meaning("Some species can reach about one hundred centimeters.", claims)
    check_quantities("about one hundred centimeters", claims)
    with pytest.raises(PackageError):
        check_meaning("All species reach exactly 100 centimeters.", claims)


def test_weak_alias_requires_strong_context():
    text = "The division was historically called Pyrrophyta or Pyrrhophyta"
    rows = [(w, i / 5, (i + 1) / 5, 0.92) for i, w in enumerate(text.split())]
    rows[5] = ("Pyrrhophyta", 1, 1.2, 0.12)
    assert align(text.split(), rows, 0, 2 * RATE, "S2")[5]["warnings"]
    rows[4] = ("never", 0.8, 1, 0.99)
    with pytest.raises(ValueError):
        align(text.split(), rows, 0, 2 * RATE, "S2")


def test_contiguous_subject_run_does_not_stitch_separate_shots():
    from core.config import load_config
    from core.pipeline import continuous_window
    from core.schemas import FrameAnalysis
    from vision.ranker import Ranker

    ranker = Ranker(load_config().scoring)
    samples = [
        FrameAnalysis(timestamp_s=i, semantic_score=v, subject_score=v, quality_score=0.9)
        for i, v in enumerate([0.1, 0.9, 0.9, 0.9, 0.1])
    ]
    assert continuous_window(samples, ranker, False) == samples[1:4]
    samples[2].semantic_score = 0.2
    assert not continuous_window(samples, ranker, False)


def test_tentative_help_does_not_establish_causation():
    from topics.evidence import explicit_causal_support

    claim = SimpleNamespace(
        text="This may enable survival.",
        supporting=[SimpleNamespace(excerpt="It may help survival.")],
    )
    assert explicit_causal_support(claim)
    claim.text = "This causes survival."
    assert not explicit_causal_support(claim)


def test_retrieval_disclaimer_is_not_an_approved_proposition():
    from topics.evidence import missing_evidence

    assert missing_evidence("No evidence provided regarding a mechanism.")
    assert not missing_evidence("A new instrument provided evidence of movement.")


def test_constrained_story_generation_does_not_omit_required_fields():
    from storytelling.integrity import MeaningReview
    from storytelling.models import WEIGHTS, Draft, VisualPlan
    from topics.llm import response_format

    for schema in (Draft, VisualPlan, MeaningReview):
        fmt = response_format("openai/gpt-oss-20b", schema)
        data = fmt["json_schema"]["schema"]
        assert set(data["required"]) >= set(schema.model_json_schema()["required"])
        assert data["additionalProperties"] is False
    assert set(data["properties"]["scores"]["required"]) == set(WEIGHTS)


def test_setting_must_occur_in_claim_and_metadata():
    from core.pipeline import setting_for

    clip = SimpleNamespace(title="Coastal forests", source_page_url=None)
    assert setting_for("Life in the forest", clip) == "forest"
    assert setting_for("Deforestation", clip) is None
    assert setting_for("A river", clip) is None


def test_resume_no_selection_preserves_research_budget(tmp_path, monkeypatch):
    from scripts import run_pipeline

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CATEGORY", "nature")
    monkeypatch.setenv("CONTENTMAKER_REVIEW_DRAFT", "1")
    ledger = tmp_path / "outputs/research/performance.json"
    ledger.parent.mkdir(parents=True)
    ledger.write_text('{"research_attempted":6}')
    monkeypatch.setattr(
        run_pipeline.subprocess, "run", lambda *a, **kw: pytest.fail("unexpected regeneration")
    )
    with pytest.raises(SystemExit, match="NO_SELECTION"):
        run_pipeline.main()
    assert ledger.read_text() == '{"research_attempted":6}'


def test_bind_opening_without_rewriting_the_story():
    from storytelling.models import Hook, Segment
    from storytelling.pipeline import bind_opening

    selected = Hook(hook_id="H1", text="Which matters more?", style="question", claim_ids=["C1"])
    first = Segment(segment_id="S1", text="Picture a summer.", claim_ids=[], factual=False)
    last = Segment(segment_id="S2", text="Both may matter.", claim_ids=["C1"], factual=True)
    draft = SimpleNamespace(hooks=[selected], selected_hook_id="H1", segments=[first, last])
    bind_opening(draft, {})
    assert first.text == "Picture a summer."
    bind_opening(draft, {"C1": {}})
    assert first.text == selected.text and first.claim_ids == ["C1"] and first.factual
    assert last.text == "Both may matter."
    draft.segments.extend([last, last])
    bind_opening(draft, {"C1": {"text": "Duration may matter as much as intensity."}})
    assert len(draft.segments) == 2
    assert draft.segments[1].text == "Duration may matter as much as intensity."
