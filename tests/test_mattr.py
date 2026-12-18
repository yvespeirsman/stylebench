"""Tests for the MATTR metric."""

import math

import pytest

from stylebench.metrics.lexical_richness.mattr import MattrMetric


def score(text, **options):
    return MattrMetric(**options).score(text)


def test_hand_computed_mattr():
    # Windows of 3 over "a b a c": [a b a] -> 2/3, [b a c] -> 3/3.
    # MATTR = ((2/3) + (3/3)) / 2 = 5/6.
    values = score("a b a c", window_size=3)
    assert values["mattr"] == pytest.approx(5 / 6)


def test_text_shorter_than_window_uses_plain_ttr():
    # "a b a": 2 distinct of 3 words -> plain TTR = 2/3.
    values = score("a b a", window_size=50)
    assert values["mattr"] == 2 / 3


def test_repetitive_text_scores_low_diverse_text_scores_high():
    repetitive = ("the cat sat on the mat " * 20)
    diverse = " ".join(f"word{i}" for i in range(200))
    assert score(repetitive)["mattr"] < 0.3
    assert score(diverse)["mattr"] == 1.0  # every window is all-distinct


def test_window_size_changes_result():
    # [a a b] with window 2: [a a] -> 0.5, [a b] -> 1.0 -> 0.75.
    # The whole text with window 50 gives plain TTR 2/3.
    text = "a a b"
    assert score(text, window_size=2)["mattr"] == 0.75
    assert score(text, window_size=50)["mattr"] == 2 / 3


def test_punctuation_and_case_are_ignored():
    # Tokens: the cat the cat -> 2 distinct of 4.
    values = score("The cat, the cat!", window_size=50)
    assert values["mattr"] == 0.5
    assert values["n_tokens"] == 4


def test_spacy_splits_contractions_and_hyphens():
    # spaCy: don't -> "do" + "n't"; well-known -> "well" + "-" (punct) + "known".
    # Non-punct tokens: do, n't, do, n't, well, known -> 6 tokens, 4 types.
    values = score("don't don't well-known", window_size=50)
    assert values["n_tokens"] == 6
    assert values["mattr"] == 4 / 6


def test_empty_text_yields_nan_and_zero_tokens():
    for text in ("", "... !!!", "   "):
        values = score(text)
        assert math.isnan(values["mattr"])
        assert values["n_tokens"] == 0
