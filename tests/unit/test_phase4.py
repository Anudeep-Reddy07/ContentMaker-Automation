import pytest

from scripts.run_phase4 import RATE, align, spoken, stamp
from topics.llm import response_format
from topics.models import EvidenceReview


def test_closed_schema_and_model_compatibility():
    assert response_format("openai/gpt-oss-20b", EvidenceReview)["type"] == "json_schema"
    assert response_format("other", EvidenceReview) == {"type": "json_object"}


def test_proper_name_and_letter():
    assert spoken("Saturn’s E ring.") == "Saturn's ee ring."
    aligned = align(
        ["Enceladus", "E"], [("Enceladus", 0, 0.45, 0.9), ("ee", 0.45, 0.6, 0.9)], RATE, RATE, "S1"
    )
    assert aligned[-1]["end_sample"] == 76800
    assert stamp(aligned[0]["start"]) == "00:00:01,000"


@pytest.mark.parametrize(
    "recognized",
    [
        [],
        [("Mars", 0, 0.4, 0.9)],
        [("Moon", -0.2, 0.4, 0.9)],
        [("Moon", 0, 2, 0.9)],
        [("Moon", 0, 0.1, 0.9), ("Moon", 0.1, 0.2, 0.9)],
    ],
)
def test_alignment_fails_closed(recognized):
    with pytest.raises(ValueError):
        align(["Moon"], recognized, 0, RATE, "S1")


def test_split_possessive_keeps_measured_outer_boundaries():
    w = align(["Saturn’s"], [("Saturn", 0, 0.4, 0.9), ("'s", 0.4, 0.5, 0.8)], 0, RATE, "S1")
    assert w[0]["end_sample"] == RATE // 2


def test_corrupt_or_wrong_rate_master_rejected(tmp_path):
    import wave

    from scripts.run_phase4 import readwav

    path = tmp_path / "bad.wav"
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", ""))
        f.writeframes(bytes(100))
    with pytest.raises(ValueError, match="format"):
        readwav(path)


def test_collapsed_word_requires_matching_measured_redecode_at_real_pause():
    from types import SimpleNamespace
    from unittest.mock import Mock

    import numpy as np

    from scripts.run_phase4 import realign_after_pause

    labels = [("Look,", 0, 0.2, 0.9), ("carefully", 0.85, 0.85, 0.9), ("now.", 0.85, 1.2, 0.9)]
    audio = np.full(19200, 0.1, dtype=np.float32)
    asr = Mock()
    assert realign_after_pause(audio, labels, asr) is labels
    asr.transcribe.assert_not_called()
    audio[3200:6400] = 0
    decode = [
        SimpleNamespace(word="Carefully", start=0.04, end=0.5, probability=0.87),
        SimpleNamespace(word="now", start=0.5, end=0.78, probability=0.93),
    ]
    asr.transcribe.return_value = ([SimpleNamespace(words=decode)], None)
    repaired = realign_after_pause(audio, labels, asr)
    assert repaired[0] == labels[0]
    assert repaired[1][1] == pytest.approx(0.4) and repaired[1][2] == pytest.approx(0.86)
    assert len(align(["Look", "carefully", "now"], repaired, 0, 2 * RATE, "S1")) == 3
    decode[0].word = "carelessly"
    assert realign_after_pause(audio, labels, asr) is labels
    with pytest.raises(ValueError, match="invalid acoustic"):
        align(["Look", "carefully", "now"], labels, 0, 2 * RATE, "S1")
