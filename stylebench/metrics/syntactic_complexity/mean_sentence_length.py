"""Syntactic complexity: mean sentence length."""

import math

from stylebench.metrics.base import Metric
from stylebench.metrics.syntactic_complexity._pipeline import load_pipeline


def wordful_sentences(doc):
    """Sentences that contain at least one word token.

    Punctuation-only fragments (e.g. a standalone dash or ellipsis) are
    not real sentences and would deflate the mean, so they are excluded.
    """
    return [
        sent for sent in doc.sents
        if any(not (t.is_punct or t.is_space) for t in sent)
    ]


class MeanSentenceLengthMetric(Metric):
    """Mean sentence length: the average number of words per sentence.

    Sentences are segmented with spaCy's statistical parser
    (`<language>_core_web_sm`), which handles abbreviations and dialogue
    attribution far better than rule-based splitters (e.g. it keeps
    "Mrs. Ellery spoke." as one sentence). Words are the same tokens the
    other metrics use: lower-cased, punctuation and whitespace excluded.

    Reports:

    - `mean_sentence_length`: word tokens divided by sentences that
      contain at least one word.
    - `n_sentences`: the number of counted sentences.
    """

    name = "mean-sentence-length"
    description = "Mean sentence length in words (spaCy sentence segmentation)."

    def __init__(self, language: str = "en"):
        super().__init__(language=language)
        self.language = language
        self._nlp = self._load_pipeline(language)

    @staticmethod
    def _load_pipeline(language: str):
        # Only sentence boundaries and punctuation flags are needed, so
        # the tagger and other statistical components are excluded.
        return load_pipeline(language, exclude=["ner", "tagger", "attribute_ruler", "lemmatizer"])

    def score(self, text: str) -> dict[str, float]:
        doc = self._nlp(text)
        n_tokens = sum(1 for t in doc if not (t.is_punct or t.is_space))
        sentences = wordful_sentences(doc)
        return {
            "mean_sentence_length": n_tokens / len(sentences) if sentences else math.nan,
            "n_sentences": len(sentences),
            "n_tokens": n_tokens,
        }
