import pytest

from storytelling.integrity import MeaningDecision, check_meaning
from topics.package import PackageError


@pytest.mark.parametrize(
    "claim,line",
    [
        ("Birds of prey use a similar technique.", "Birds use a similar technique."),
        ("Animals use a similar technique.", "Animals use the same technique."),
        ("It may cause warming.", "It causes warming."),
        ("Some plants flower.", "All plants flower."),
        ("They usually migrate.", "They always migrate."),
        ("Approximately twenty arrive.", "Exactly twenty arrive."),
        ("Rain is associated with cooling.", "Cooling is caused by rain."),
        ("Evidence suggests movement.", "Scientists proved movement."),
    ],
)
def test_changed_proposition(claim, line):
    with pytest.raises(PackageError):
        check_meaning(line, [{"text": claim}])


def test_qualified_paraphrase():
    check_meaning(
        "Raptors may use a comparable technique.",
        [{"text": "Birds of prey may use a similar technique."}],
    )
    check_meaning("Some birds migrate.", [{"text": "All birds migrate."}])


def test_uncertain_cannot_approve():
    with pytest.raises(ValueError):
        MeaningDecision(
            assertion_id="S1",
            supported=True,
            verdict="uncertain",
            reason="Scope unclear",
            changed_qualifier=None,
            corrected_wording=None,
        )


def test_reordered_restatement():
    from storytelling.integrity import repeated_proposition
    from storytelling.models import Segment

    a = Segment(
        segment_id="S1", text="In spring the birds migrate.", claim_ids=["C1"], factual=True
    )
    b = a.model_copy(update={"text": "The birds migrate in spring."})
    assert repeated_proposition(a, b)
    assert not repeated_proposition(a, b.model_copy(update={"text": "They return in autumn."}))


def test_digest_binds_claims_script_and_policy(monkeypatch):
    from copy import deepcopy

    from storytelling import integrity

    package = {
        "narration": "Example",
        "brief": {"claims": {"C1": {"text": "Some animals migrate"}}},
    }
    prior = integrity.seal(package)
    for field in ("narration", "brief"):
        changed = deepcopy(package)
        changed[field] = "changed"
        assert integrity.seal(changed) != prior
    monkeypatch.setattr(integrity, "POLICY", "future")
    assert integrity.seal(package) != prior
