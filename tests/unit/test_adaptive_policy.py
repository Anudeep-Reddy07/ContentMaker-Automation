from tests.unit.test_topics import source
from topics.policy import decide


def test_ordinary_single_authority():
    s = source().model_copy(update={"reliability_tier": 1})
    assert decide("Axolotls regenerate limbs.", "ordinary", [s], 1, "adaptive")[1]
    assert not decide("Axolotls regenerate limbs.", "ordinary", [s], 1, "strict")[1]


def test_no_sources_and_extraordinary_fail():
    assert not decide("Axolotls regenerate limbs.", "ordinary", [], 0, "adaptive")[1]
    s = source().model_copy(update={"reliability_tier": 1})
    assert not decide("Alien life exists there.", "ordinary", [s], 1, "adaptive")[1]
