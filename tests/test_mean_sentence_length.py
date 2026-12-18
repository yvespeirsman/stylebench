"""Tests for the mean-sentence-length metric."""

import math

import pytest

from stylebench.metrics.syntactic_complexity.mean_sentence_length import MeanSentenceLengthMetric


def score(text, **options):
    return MeanSentenceLengthMetric(**options).score(text)


def test_simple_two_sentences():
    # Words: the cat sat the dog ran away -> 7 words in 2 sentences.
    values = score("The cat sat. The dog ran away.")
    assert values["mean_sentence_length"] == pytest.approx(3.5)
    assert values["n_sentences"] == 2
    assert values["n_tokens"] == 7


def test_questions_and_exclamations_end_sentences():
    values = score("Who is there? Go away!")
    assert values["n_sentences"] == 2
    assert values["mean_sentence_length"] == pytest.approx(2.5)


def test_abbreviations_do_not_end_sentences():
    # "Mrs." must not split the first sentence.
    # Words: Mrs Ellery spoke Then she left -> 6 words in 2 sentences.
    values = score("Mrs. Ellery spoke. Then she left.")
    assert values["n_sentences"] == 2
    assert values["mean_sentence_length"] == pytest.approx(3.0)


def test_punctuation_only_fragments_are_excluded():
    # The standalone ellipsis is not counted as a sentence.
    values = score("The cat sat. ... The dog ran.")
    assert values["n_sentences"] == 2
    assert values["mean_sentence_length"] == pytest.approx(3.0)


def test_empty_text_yields_nan():
    for text in ("", "...", "!!! ???"):
        values = score(text)
        assert math.isnan(values["mean_sentence_length"])
        assert values["n_sentences"] == 0
        assert values["n_tokens"] == 0


def test_language_option_is_accepted():
    values = score("The cat sat. The dog ran away.", language="en")
    assert values["n_sentences"] == 2
