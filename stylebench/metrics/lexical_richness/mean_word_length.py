"""Lexical richness: mean word length."""

import math
from statistics import fmean

from stylebench.metrics.base import Metric
from stylebench.tokenization import words


class MeanWordLengthMetric(Metric):
    """Mean word length: the average number of characters per word.

    Words are tokenized with the shared stylebench tokenizer and
    lower-cased: contractions and hyphenated compounds count as single
    words (e.g. "don't", "well-known"), and punctuation is excluded.
    Longer words usually signal rarer, more formal vocabulary, so the
    mean tracks lexical sophistication from a different angle than the
    word-frequency metrics.

    Reports `mean_word_length`, the average character count per word.
    """

    name = "mean-word-length"
    description = "Mean word length: average number of characters per word."

    def __init__(self, unique: bool = False):
        super().__init__(unique=unique)
        # unique=False: average over every word occurrence (tokens).
        # unique=True: average over the distinct words used (types).
        self.unique = unique

    def score(self, text: str) -> dict[str, float]:
        tokens = words(text)
        scored = sorted(set(tokens)) if self.unique else tokens

        if scored:
            mean_length = fmean(len(w) for w in scored)
        else:
            mean_length = math.nan

        return {
            "mean_word_length": mean_length,
            "n_words_scored": len(scored),
            "n_tokens": len(tokens),
        }
