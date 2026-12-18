"""Readability statistics, computed with the textstat package."""

import math

import textstat

from stylebench.metrics.base import Metric
from stylebench.tokenization import words

# Bench language codes use the two-letter form; textstat/pyphen use locale
# codes. Anything else is passed through unchanged.
_LOCALES = {"en": "en_US"}


# The textstat scores this metric reports, in report order.
_SCORES = (
    ("flesch_reading_ease", textstat.flesch_reading_ease),
    ("gunning_fog", textstat.gunning_fog),
    ("smog_index", textstat.smog_index),
    ("automated_readability_index", textstat.automated_readability_index),
)


class ReadabilityMetric(Metric):
    """Readability statistics for a text.

    Computes scores from the textstat package. Currently reports:

    - `flesch_reading_ease`: the Flesch Reading Ease score. Higher is
      easier to read: roughly 90-100 for very easy prose, 60-70 for plain
      English, 30 or below for academic writing. Formula:
      206.835 - 1.015 * (words/sentence) - 84.6 * (syllables/word).
      Sentences can be shorter or longer, so values below 0 and above
      100 occur in practice.
    - `gunning_fog`: the Gunning Fog index, the U.S. school grade level
      needed to read the text. Formula: 0.4 * ((words/sentence) +
      100 * (share of words with 3+ syllables)).
    - `smog_index`: the SMOG index, the U.S. school grade level needed
      to read the text, estimated from polysyllable counts:
      1.043 * sqrt(30 * (3+ syllable words/sentences)) + 3.1291.
    - `automated_readability_index`: the Automated Readability Index,
      the U.S. school grade level estimated from characters per word and
      words per sentence. Can be negative for very easy texts.
    """

    name = "readability"
    description = (
        "Readability statistics (textstat): flesch_reading_ease, gunning_fog, "
        "smog_index, automated_readability_index."
    )

    def __init__(self, language: str = "en"):
        super().__init__(language=language)
        self.language = language
        textstat.set_lang(_LOCALES.get(language, language))

    def score(self, text: str) -> dict[str, float]:
        # Token count comes from the shared stylebench tokenizer so tables
        # stay comparable across metrics; the readability formulas
        # themselves use textstat's internal word/sentence/syllable counting.
        tokens = words(text)
        values = {name: math.nan for name, _ in _SCORES}
        values["n_tokens"] = len(tokens)
        if not tokens:
            return values
        for name, fn in _SCORES:
            try:
                values[name] = float(fn(text))
            except (ZeroDivisionError, ValueError):
                # Degenerate input; leave the NaN so it is excluded from aggregates.
                pass
        return values
