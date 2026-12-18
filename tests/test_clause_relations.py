"""Tests for the clause-relations metric."""

import math

import pytest

from stylebench.metrics.syntactic_complexity.clause_relations import ClauseRelationsMetric


def score(text, **options):
    return ClauseRelationsMetric(**options).score(text)


def test_simple_sentence_is_all_main():
    values = score("The children ate the cookies.")
    assert values["subordination_ratio"] == 0.0
    assert values["coordination_ratio"] == 0.0
    assert values["n_clauses"] == 1


def test_clausal_coordination():
    values = score("She sang and danced.")
    assert values["n_clauses"] == 2
    assert values["n_coordinated_clauses"] == 1
    assert values["coordination_ratio"] == pytest.approx(0.5)
    assert values["subordination_ratio"] == 0.0


def test_phrase_coordination_is_not_a_clause():
    values = score("He bought bread and butter.")
    assert values["n_clauses"] == 1
    assert values["n_coordinated_clauses"] == 0


def test_complement_clause_is_subordinate():
    values = score("He said that she left.")
    assert values["n_subordinate_clauses"] == 1
    assert values["subordination_ratio"] == pytest.approx(0.5)
    assert values["coordination_ratio"] == 0.0


def test_relative_clause_is_subordinate():
    values = score("The book that I bought was expensive.")
    # "bought" (relcl) is subordinate; the copula "was" is the main clause.
    assert values["n_subordinate_clauses"] == 1
    assert values["n_clauses"] == 2
    assert values["subordination_ratio"] == pytest.approx(0.5)


def test_infinitive_and_participial_clauses_are_subordinate():
    values = score("She wants to leave. Walking home, he saw her.")
    # wants + leave (xcomp), saw (main) + Walking (advcl).
    assert values["n_clauses"] == 4
    assert values["n_subordinate_clauses"] == 2
    assert values["subordination_ratio"] == pytest.approx(0.5)


def test_reduced_passive_relative_is_subordinate():
    values = score("The vase, broken by the cat, was glue.")
    # broken (acl, subordinate) + was (copula, main).
    assert values["n_clauses"] == 2
    assert values["n_subordinate_clauses"] == 1


def test_auxiliary_chains_count_once():
    values = score("The recipe has been eaten.")
    assert values["n_clauses"] == 1


def test_empty_text_yields_nan():
    for text in ("", "...", "!!! ???"):
        values = score(text)
        assert math.isnan(values["subordination_ratio"])
        assert math.isnan(values["coordination_ratio"])
        assert values["n_clauses"] == 0
