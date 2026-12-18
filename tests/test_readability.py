"""Tests for the readability metric."""

import math

from stylebench.metrics.readability.flesch_reading_ease import ReadabilityMetric


def score(text, **options):
    return ReadabilityMetric(**options).score(text)


EASY = "The cat sat on the mat. The dog sat on the log. The sun is up."
HARD = (
    "Notwithstanding the incomprehensible circumlocutions propagated by "
    "bureaucratic administrators, antediluvian institutional formalities "
    "obfuscated extraordinarily protracted deliberations."
)


def test_easy_text_scores_high():
    assert score(EASY)["flesch_reading_ease"] > 80.0


def test_hard_text_scores_low():
    assert score(HARD)["flesch_reading_ease"] < 20.0


def test_easy_text_beats_hard_text():
    values = score(EASY + " " + HARD)
    assert values["flesch_reading_ease"] < score(EASY)["flesch_reading_ease"]
    assert values["flesch_reading_ease"] > score(HARD)["flesch_reading_ease"]


def test_wordless_text_yields_nan_and_zero_tokens():
    for text in ("", "...", "!!! ???"):
        values = score(text)
        assert math.isnan(values["flesch_reading_ease"])
        assert values["n_tokens"] == 0


def test_token_count_matches_shared_tokenizer():
    # don't, it's, well-known each count as one word.
    values = score("Don't panic — it's well-known.")
    assert values["n_tokens"] == 4


def test_language_option_is_accepted():
    values = score(EASY, language="en")
    assert values["flesch_reading_ease"] > 80.0
