"""Tests for the mean-word-length metric."""

import math

import pytest

from stylebench.metrics.lexical_richness.mean_word_length import MeanWordLengthMetric


def score(text, **options):
    return MeanWordLengthMetric(**options).score(text)


def test_simple_average():
    values = score("cat dog bird")
    assert values["mean_word_length"] == pytest.approx((3 + 3 + 4) / 3)
    assert values["n_tokens"] == 3


def test_punctuation_is_excluded():
    # "cat" and "dog" only; commas and exclamation marks add no characters.
    values = score("cat, dog!")
    assert values["mean_word_length"] == 3.0
    assert values["n_tokens"] == 2


def test_contractions_and_hyphens_count_as_single_words():
    # "don't" = 5 characters, "well-known" = 10 characters.
    values = score("don't well-known")
    assert values["mean_word_length"] == pytest.approx(7.5)
    assert values["n_tokens"] == 2


def test_unique_averages_over_types():
    token_values = score("cat cat elephant")
    unique_values = score("cat cat elephant", unique=True)
    assert token_values["mean_word_length"] == pytest.approx((3 + 3 + 8) / 3)
    assert unique_values["mean_word_length"] == pytest.approx((3 + 8) / 2)
    assert unique_values["n_words_scored"] == 2


def test_empty_text_yields_nan_and_zero_tokens():
    for text in ("", "...", "!!! ???"):
        values = score(text)
        assert math.isnan(values["mean_word_length"])
        assert values["n_tokens"] == 0
