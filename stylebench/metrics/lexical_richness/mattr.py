"""Lexical richness: moving-average type-token ratio (MATTR)."""

import math
from statistics import fmean

import spacy

from stylebench.metrics.base import Metric


class MattrMetric(Metric):
    """Moving-average type-token ratio (MATTR), a lexical richness measure.

    Covington & McFall (2010). A window of `window_size` words slides over
    the text one word at a time; the type-token ratio (distinct words /
    total words) is computed inside each window and averaged over all
    windows. Unlike plain TTR, MATTR is stable across text lengths, so it
    can be compared across texts of different sizes.

    Words are tokenized with spaCy, lower-cased, and punctuation and
    whitespace tokens are excluded (so hyphenated compounds count as their
    parts and clitics like n't and 's count as separate items). Texts
    shorter than the window are scored with the plain type-token ratio
    over all their words.
    """

    name = "mattr"
    description = (
        "Moving-average type-token ratio (MATTR), lexical richness "
        "(spaCy tokenization)."
    )

    def __init__(self, window_size: int = 100, language: str = "en"):
        super().__init__(window_size=window_size, language=language)
        self.window_size = window_size
        # Tokenizer-only pipeline: no statistical model is needed for
        # tokenization, and this avoids a model download.
        self._nlp = spacy.blank(language)

    def score(self, text: str) -> dict[str, float]:
        tokens = [t.lower_ for t in self._nlp(text) if not (t.is_punct or t.is_space)]
        n = len(tokens)
        if n == 0:
            return {"mattr": math.nan, "n_tokens": 0}

        window = self.window_size
        if n <= window:
            mattr = len(set(tokens)) / n
        else:
            mattr = fmean(
                len(set(tokens[i : i + window])) / window
                for i in range(n - window + 1)
            )

        return {"mattr": mattr, "n_tokens": n}
