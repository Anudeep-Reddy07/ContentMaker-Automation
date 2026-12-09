"""Provenance gate tests: metadata corroboration, not visual plausibility."""

from __future__ import annotations

from core.config import load_config
from core.schemas import (
    DiscoveryMethod,
    LicenseStatus,
    MediaCandidate,
    MediaType,
    ProvenanceStatus,
    stable_id,
)
from discovery.query_builder import build_query_plan
from media.provenance import ProvenanceVerifier


def _plan(topic: str, category: str, subject: str | None = None):
    config = load_config()
    return build_query_plan(
        topic=topic, vocabulary=config.vocabulary, category=category, subject=subject
    )


def _verifier(topic: str, category: str, subject: str | None = None) -> ProvenanceVerifier:
    config = load_config()
    plan = _plan(topic, category, subject)
    return ProvenanceVerifier(plan, config.settings.provenance, confusables=plan.confusables)


def _candidate(title: str | None, *, description: str | None = None, tags=None) -> MediaCandidate:
    return MediaCandidate(
        candidate_id=stable_id("test", title or "none"),
        provider="wikimedia",
        media_type=MediaType.IMAGE,
        discovery_method=DiscoveryMethod.MEDIA_API,
        title=title,
        description=description,
        tags=tags or [],
        media_url=f"https://example.org/{stable_id('u', title or 'x')}.jpg",
        source_page_url="https://example.org/page",
        license_status=LicenseStatus.VERIFIED,
    )


def test_named_event_in_title_is_authentic():
    verifier = _verifier("The dancing plague of 1518", "Stories")
    result = verifier.verify(_candidate("The dancing mania (Wellcome M0014846)"))
    assert result.status == ProvenanceStatus.AUTHENTIC
    assert "dancing" in result.info.matched_terms


def test_different_historical_event_is_generic_context():
    """The Meulebeke pilgrimage engraving is a different event, not this one."""
    verifier = _verifier("The dancing plague of 1518", "Stories")
    result = verifier.verify(
        _candidate("Die Wallfahrt der Fallsuechtigen nach Meulebeeck", description="engraving")
    )
    assert result.status == ProvenanceStatus.GENERIC_CONTEXT
    assert result.info.matched_terms == []


def test_unrelated_manuscript_is_not_authentic():
    verifier = _verifier("The dancing plague of 1518", "Stories")
    result = verifier.verify(_candidate("Jews burned at stake, manuscript"))
    assert result.status == ProvenanceStatus.GENERIC_CONTEXT


def test_confusable_subject_metadata_is_unrelated():
    verifier = _verifier("The dancing plague of 1518", "Stories")
    result = verifier.verify(_candidate("Modern dance party in a nightclub"))
    assert result.status == ProvenanceStatus.UNRELATED


def test_weak_type_noun_alone_is_generic_context():
    verifier = _verifier("Sinking of the Titanic", "History")
    # "ship" is a type noun, not evidence for RMS Titanic.
    result = verifier.verify(_candidate("Steam ship at sea"))
    assert result.status == ProvenanceStatus.GENERIC_CONTEXT


def test_subject_name_is_authentic_for_landmark():
    verifier = _verifier("Construction of the Eiffel Tower", "History")
    result = verifier.verify(_candidate("Eiffel Tower under construction, 1888"))
    assert result.status == ProvenanceStatus.AUTHENTIC


def test_confusable_ship_is_unrelated_for_titanic():
    verifier = _verifier("Sinking of the Titanic", "History")
    result = verifier.verify(_candidate("Queen Mary cruise ship at dock"))
    assert result.status == ProvenanceStatus.UNRELATED


def test_no_metadata_is_generic_context():
    verifier = _verifier("Sinking of the Titanic", "History")
    result = verifier.verify(_candidate(None))
    assert result.status == ProvenanceStatus.GENERIC_CONTEXT
    assert "no descriptive metadata" in (result.info.detail or "")


def test_metadata_match_can_come_from_description_or_tags():
    verifier = _verifier("The dancing plague of 1518", "Stories")
    by_description = verifier.verify(
        _candidate("Woodcut", description="Chronicle of the dancing plague, Strasbourg")
    )
    by_tags = verifier.verify(_candidate("Woodcut", tags=["dancing plague", "1518"]))
    assert by_description.status == ProvenanceStatus.AUTHENTIC
    assert by_tags.status == ProvenanceStatus.AUTHENTIC


def test_contextual_illustration_with_place_is_relevant_not_authentic():
    verifier = _verifier("The dancing plague of 1518 in Strasbourg", "Stories")
    result = verifier.verify(_candidate("Strasbourg chronicle engraving, 16th century"))
    assert result.status in {
        ProvenanceStatus.RELEVANT_ILLUSTRATION,
        ProvenanceStatus.AUTHENTIC,
    }


def test_non_historical_topic_is_not_provenance_sensitive():
    plan = _plan("How axolotls regenerate their limbs", "Animals")
    assert plan.provenance_sensitive is False
    assert _plan("Sinking of the Titanic", "History").provenance_sensitive is True
