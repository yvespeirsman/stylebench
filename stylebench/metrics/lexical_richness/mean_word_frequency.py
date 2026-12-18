"""Mean word frequency, computed with the wordfreq package."""

from statistics import fmean

from wordfreq import word_frequency, zipf_frequency

from stylebench.metrics.base import Metric
from stylebench.tokenization import words


class MeanWordFrequencyMetric(Metric):
    """Mean frequency of the words used in a text.

    Scores every word of a text against wordfreq's frequency list for the
    language and reports:

    - `mean_frequency`: the mean raw frequency (probability that a randomly
      drawn word from the language is this word) of the words used.
    - `mean_zipf_frequency`: the same average on the Zipf scale
      (log10 of occurrences per billion words). More common words score
      higher; each +1 on the scale means 10x more frequent. This is the
      more readable and more robust of the two, and is the value to
      compare across models.
    - `oov_rate`: the share of scored words that are not in wordfreq's
      list ("out of vocabulary"); their frequencies count as zero.
    """

    name = "mean-word-frequency"
    description = (
        "Mean frequency of the words used in a text (wordfreq): "
        "mean_frequency, mean_zipf_frequency, oov_rate."
    )

    def __init__(self, language: str = "en", unique: bool = False):
        super().__init__(language=language, unique=unique)
        self.language = language
        # unique=False: average over every word occurrence (tokens).
        # unique=True: average over the distinct words used (types).
        self.unique = unique

    def score(self, text: str) -> dict[str, float]:
        tokens = words(text)
        scored = sorted(set(tokens)) if self.unique else tokens

        if scored:
            freqs = [word_frequency(w, self.language) for w in scored]
            zipfs = [zipf_frequency(w, self.language) for w in scored]
            mean_frequency = fmean(freqs)
            mean_zipf = fmean(zipfs)
            oov_rate = sum(1 for z in zipfs if z == 0.0) / len(scored)
        else:
            mean_frequency = mean_zipf = oov_rate = 0.0

        return {
            "mean_frequency": mean_frequency,
            "mean_zipf_frequency": mean_zipf,
            "oov_rate": oov_rate,
            "n_words_scored": len(scored),
            "n_tokens": len(tokens),
        }
