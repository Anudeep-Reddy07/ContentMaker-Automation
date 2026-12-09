"""Deterministic query generation tests."""

from __future__ import annotations

import pytest

from core.config import load_config
from discovery.query_builder import build_query_plan, heuristic_subject, with_article


@pytest.fixture(scope="module")
def vocabulary():
    return load_config().vocabulary


def test_subject_queries_come_first(vocabulary):
    plan = build_query_plan(
        topic="How axolotls regenerate their limbs",
        vocabulary=vocabulary,
        category="Animals",
    )
    assert plan.subject == "axolotl"
    assert plan.canonical_name == "Ambystoma mexicanum"
    assert plan.identity_sensitive is True
    assert plan.queries[0].kind == "subject"
    assert plan.queries[0].text == "axolotl"
    assert plan.queries[0].priority == 0
    # Precise subject query precedes contextual ones.
    assert plan.query_texts.index("axolotl") < plan.query_texts.index("axolotl aquarium")


def test_queries_are_deduplicated(vocabulary):
    plan = build_query_plan(topic="Saturn", vocabulary=vocabulary, category="Space")
    lowered = [q.lower() for q in plan.query_texts]
    assert len(lowered) == len(set(lowered))


def test_negative_prompts_include_confusables(vocabulary):
    plan = build_query_plan(topic="Cheetah versus leopard", vocabulary=vocabulary)
    negatives = " ".join(plan.negative_prompts).lower()
    assert "leopard" in negatives
    assert "watermark" in negatives


def test_category_negatives_applied(vocabulary):
    plan = build_query_plan(topic="Bioluminescent waves", vocabulary=vocabulary, category="Science")
    assert any("diagram" in n for n in plan.negative_prompts)


def test_excluded_subjects_are_negatives(vocabulary):
    plan = build_query_plan(
        topic="Saturn's hexagonal storm",
        vocabulary=vocabulary,
        category="Space",
        excluded=["Saturn V rocket"],
    )
    assert "Saturn V rocket" in plan.excluded_subjects
    assert any(n.lower() == "saturn v rocket" for n in plan.negative_prompts)


def test_scene_and_context_become_queries(vocabulary):
    plan = build_query_plan(
        topic="Socotra dragon blood trees",
        vocabulary=vocabulary,
        category="Geography",
        context="desert highlands",
        scene="dragon blood tree canopy at sunrise",
        max_queries=20,
    )
    assert "dragon blood tree canopy at sunrise" in plan.query_texts
    assert any("desert highlands" in q for q in plan.query_texts)


def test_max_queries_is_respected(vocabulary):
    plan = build_query_plan(topic="Apollo 11 Moon landing", vocabulary=vocabulary, max_queries=3)
    assert len(plan.queries) == 3


def test_ambiguous_short_topic_is_reported(vocabulary):
    plan = build_query_plan(topic="Jaguar", vocabulary=vocabulary)
    assert plan.ambiguity is not None
    assert "ambiguous" in plan.ambiguity.lower()


def test_category_resolves_ambiguity(vocabulary):
    plan = build_query_plan(topic="Jaguar", vocabulary=vocabulary, category="Animals")
    assert plan.ambiguity is None
    assert plan.identity_sensitive is True


def test_identity_not_sensitive_for_generic_category(vocabulary):
    plan = build_query_plan(topic="Abstract colorful liquid textures", vocabulary=vocabulary)
    assert plan.subject is not None


def test_heuristic_subject_extraction():
    assert heuristic_subject("How axolotls regenerate their limbs") == "axolotl"
    assert heuristic_subject("Ferrofluid in a magnetic field").lower() == "ferrofluid"
    assert heuristic_subject("Sinking of the Titanic").lower() == "titanic"
    assert heuristic_subject("") is None


def test_refinements_exist_and_differ(vocabulary):
    plan = build_query_plan(topic="Mantis shrimp", vocabulary=vocabulary)
    assert plan.refinements
    primary = set(plan.query_texts)
    refined = {q.text for q in plan.refinements[0]}
    assert refined - primary


def test_article_helper():
    assert with_article("axolotl") == "an axolotl"
    assert with_article("tiger salamander") == "a tiger salamander"


def test_unknown_subject_argument_overrides_vocabulary(vocabulary):
    plan = build_query_plan(topic="Deep sea creatures", vocabulary=vocabulary, subject="anglerfish")
    assert plan.subject == "anglerfish"
    assert plan.queries[0].text == "anglerfish"
