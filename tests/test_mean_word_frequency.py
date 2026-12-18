"""Tests for the mean-word-frequency metric."""

from stylebench.metrics.lexical_richness.mean_word_frequency import MeanWordFrequencyMetric


def score(text, **options):
    return MeanWordFrequencyMetric(**options).score(text)


def test_simple_text_zipf_mean():
    # "the" has zipf ~7; "cat" has zipf ~4.5.
    values = score("the the cat")
    assert 6.0 < values["mean_zipf_frequency"] < 7.0
    assert values["n_tokens"] == 3
    assert values["n_words_scored"] == 3
    assert values["oov_rate"] == 0.0


def test_unique_averages_over_types():
    token_values = score("cat cat dog")
    unique_values = score("cat cat dog", unique=True)
    assert token_values["n_words_scored"] == 3
    assert unique_values["n_words_scored"] == 2
    # Without the repeated "cat", the unique mean sits higher (dog is rarer).
    assert unique_values["mean_zipf_frequency"] > token_values["mean_zipf_frequency"]


def test_unknown_words_count_as_zero():
    values = score("cat skjdfhskjdhf")
    assert values["oov_rate"] == 0.5
    # The invented word contributes a zipf of 0.
    assert values["mean_zipf_frequency"] < score("cat")["mean_zipf_frequency"]


def test_contractions_and_hyphens_are_single_words():
    values = score("Don't panic — it's well-known.")
    assert values["n_tokens"] == 4
    assert values["oov_rate"] == 0.0


def test_empty_and_punctuation_only_text():
    for text in ("", "...", "!!! ???"):
        values = score(text)
        assert values["n_tokens"] == 0
        assert values["mean_zipf_frequency"] == 0.0
        assert values["mean_frequency"] == 0.0


def test_mean_frequency_is_probability_scale():
    # Raw frequency of "the" is around 2-6 percent; a text of only "the"
    # must have a mean raw frequency in that ballpark.
    values = score("the the the")
    assert 0.01 < values["mean_frequency"] < 0.10
