"""Readability statistics, computed with the textstat package."""

import math

import textstat

from stylebench.metrics.base import Metric
from stylebench.tokenization import words

# Bench language codes use the two-letter form; textstat/pyphen use locale
# codes. Anything else is passed through unchanged.
_LOCALES = {"en": "en_US"}


class ReadabilityMetric(Metric):
    """Readability statistics for a text.

    Computes scores from the textstat package. Currently reports:

    - `flesch_reading_ease`: the Flesch Reading Ease score. Higher is
      easier to read: roughly 90-100 for very easy prose, 60-70 for plain
      English, 30 or below for academic writing. Formula:
      206.835 - 1.015 * (words/sentence) - 84.6 * (syllables/word).
      Sentences can be shorter or longer, so values below 0 and above
      100 occur in practice.
    """

    name = "readability"
    description = "Readability statistics (textstat): flesch_reading_ease."

    def __init__(self, language: str = "en"):
        super().__init__(language=language)
        self.language = language
        textstat.set_lang(_LOCALES.get(language, language))

    def score(self, text: str) -> dict[str, float]:
        # Token count comes from the shared stylebench tokenizer so tables
        # stay comparable across metrics; the Flesch formula itself uses
        # textstat's internal word/sentence/syllable counting.
        tokens = words(text)
        values = {
            "flesch_reading_ease": math.nan,
            "n_tokens": len(tokens),
        }
        if not tokens:
            return values
        try:
            values["flesch_reading_ease"] = float(textstat.flesch_reading_ease(text))
        except (ZeroDivisionError, ValueError):
            # Degenerate input; leave the NaN so it is excluded from aggregates.
            pass
        return values
