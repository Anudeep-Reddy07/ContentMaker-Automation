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
