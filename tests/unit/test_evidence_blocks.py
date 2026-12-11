import pytest

from topics.evidence import EvidenceDraft, evidence_blocks, materialize
from topics.llm import Deferred


def test_verbatim_evidence_ids():
    text = "Axolotls can regenerate their limbs after injury."
    blocks = evidence_blocks([{"url": "https://example.org/article", "text": text}])
    draft = EvidenceDraft(
        narrative_angle="Regeneration",
        final_title="Axolotl limbs",
        claims=[dict(text=text, central=True, risk="ordinary", supporting=["E1"])],
    )
    result = materialize(draft, blocks)
    assert result.claims[0].supporting[0].excerpt == text
    draft.claims[0].supporting = ["E999"]
    with pytest.raises(Deferred):
        materialize(draft, blocks)
