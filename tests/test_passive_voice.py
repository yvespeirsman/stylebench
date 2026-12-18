"""Tests for the passive-voice metric."""

import math

import pytest

from stylebench.metrics.syntactic_complexity.passive_voice import PassiveVoiceMetric


def score(text, **options):
    return PassiveVoiceMetric(**options).score(text)


def test_active_sentence_has_zero_passives():
    values = score("The children ate the cookies.")
    assert values["passive_clause_rate"] == 0.0
    assert values["n_clauses"] == 1
    assert values["n_passive_clauses"] == 0


def test_simple_passive():
    values = score("The cookies were eaten by the children.")
    assert values["passive_clause_rate"] == 1.0
    assert values["n_passive_clauses"] == 1


def test_mixed_text_gives_proportion():
    values = score("The children ate the cookies. The cookies were eaten by the children.")
    assert values["passive_clause_rate"] == pytest.approx(0.5)
    assert values["n_clauses"] == 2


def test_progressive_and_get_passives():
    values = score("The cookies were being eaten. It got broken.")
    assert values["n_clauses"] == 2
    assert values["n_passive_clauses"] == 2
    assert values["passive_clause_rate"] == 1.0


def test_copula_counts_as_non_passive_clause():
    values = score("The soup is hot.")
    assert values["n_clauses"] == 1
    assert values["n_passive_clauses"] == 0


def test_auxiliary_chains_count_once():
    # "has been eaten" is one passive predicate, not three clauses.
    values = score("The recipe has been eaten.")
    assert values["n_clauses"] == 1
    assert values["n_passive_clauses"] == 1


def test_interrogative_passive():
    values = score("Was it eaten?")
    assert values["n_clauses"] == 1
    assert values["n_passive_clauses"] == 1


def test_empty_text_yields_nan():
    for text in ("", "...", "!!! ???"):
        values = score(text)
        assert math.isnan(values["passive_clause_rate"])
        assert values["n_clauses"] == 0
        assert values["n_tokens"] == 0
