"""Exercise the actual caption rasterizer, transition and sealed shot boundaries."""

import json

import pytest
from PIL import Image

from scripts.captions import bold_face, caption
from scripts.run_phase5 import check_shots, transition
from scripts.run_phase6 import metadata
from scripts.run_pipeline import story_spend


def test_active_word_bounds_grow_then_settle():
    words = ["What", "matters", "more?"]
    g = dict(tokens=words, emphasis_indices=[1], max_lines=2)

    def paint(n):
        canvas = Image.new("RGB", (1080, 1920), "#777777")
        box = caption(canvas, g, 1, n, bold_face())
        assert canvas.crop(box).getcolors(100000)
        return box[2] - box[0]

    assert paint(1) > paint(7)
    with pytest.raises(ValueError, match="safe area"):
        caption(Image.new("RGB", (540, 960)), g, 0, 0, bold_face(), y_fraction=0.98)


def test_transitions_keep_duration_and_clear_previous_frame():
    before = Image.new("RGB", (180, 320), "blue")
    after = Image.new("RGB", before.size, "yellow")
    for kind in ("crossfade", "directional", "zoom"):
        shot = dict(transition=kind, transition_frames=5)
        assert transition(before, after, shot, 2).getbbox() == (0, 0, 180, 320)
        assert transition(before, after, shot, 4).tobytes() == after.tobytes()
    with pytest.raises(ValueError):
        transition(before, after, dict(transition="pan", transition_frames=15), 0)


def test_trim_and_frame_continuity():
    audio = dict(media={"M1": dict(media_type="video", clip_window=[2, 3])})
    shot = dict(
        kind="video",
        media_id="M1",
        start_frame=0,
        end_frame=90,
        duration=3,
        local_start=2,
        layout="cover",
    )
    check_shots([shot], audio, 90)
    for change in [dict(local_start=2.1), dict(start_frame=1), dict(layout="inset")]:
        with pytest.raises(ValueError):
            check_shots([shot | change], audio, 90)


def test_music_attribution_and_operating_ledger(tmp_path):
    from tests.unit.test_phase6 import fixture

    original = metadata(fixture(), {}, media_credits=True)
    scored = metadata(
        fixture(), {}, media_credits=True, soundtrack={"credit": "Music — Test score"}
    )
    assert scored["description"].count("Music — Test score") == 1
    assert original["sources"] == scored["sources"]
    directory = tmp_path / "run"
    directory.mkdir()
    record = dict(
        requests=2,
        tokens=110,
        charged_or_reserved_tokens=230,
        by_provider={"groq": {"reported": 110}},
    )
    (directory / "performance.json").write_text(json.dumps(dict(groq=record, billing_run="1")))
    assert story_spend(tmp_path) == (2, 230)
    assert json.loads((tmp_path / "usage_history.json").read_text())["1"] == record


def test_unmetered_outage_preserves_prior_charges_and_cannot_repeat_transfer(tmp_path):
    from scripts.run_pipeline import HISTORICAL_TOKENS, OPTIONAL_TOKENS, resume_outage

    ledger = tmp_path / "usage_history.json"
    recovery = tmp_path / "av_revision.json"
    original = {
        "priority": dict(
            requests=1,
            tokens=0,
            charged_or_reserved_tokens=7990,
            attempts=[dict(provider="gemini", status=503, reported_tokens=None)],
        )
    }
    ledger.write_text(json.dumps(original))
    plan = dict(token_limit=35000, corrective_audit=dict(max_requests=3, additional_tokens=0))
    for _ in range(2):
        assert resume_outage(tmp_path, plan, recovery)
        assert (
            plan["token_limit"]
            + plan["corrective_audit"]["additional_tokens"]
            + 2 * OPTIONAL_TOKENS
            == HISTORICAL_TOKENS
        )
        assert json.loads(ledger.read_text()) == original
        assert json.loads(recovery.read_text()) == plan
    original["priority"]["attempts"][0]["status"] = 429
    ledger.write_text(json.dumps(original))
    assert not resume_outage(tmp_path, plan, recovery)
