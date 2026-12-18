"""Syntactic complexity: proportion of clauses in the passive voice."""

import math

from stylebench.metrics.base import Metric
from stylebench.metrics.syntactic_complexity._clauses import is_predicate, iter_predicates
from stylebench.metrics.syntactic_complexity._pipeline import load_pipeline

# A verbal predicate that carries one of these child labels is passive.
_PASSIVE_LABELS = {"auxpass", "nsubjpass"}


def is_passive(token) -> bool:
    return any(child.dep_ in _PASSIVE_LABELS for child in token.children)


class PassiveVoiceMetric(Metric):
    """Proportion of clauses written in the passive voice.

    Uses spaCy's dependency parse: a clause is counted once per verbal
    predicate (main verbs, participles, and standalone copulas; auxiliary
    verbs are excluded), and a predicate is passive when it has a
    `auxpass`/`nsubjpass` child ("The cookies were eaten", "It got
    broken", "Mrs. Ellery was known for her shortbread").

    Known approximations, applied consistently to all texts:

    - Verb chains ("has been eaten") count as one predicate.
    - Reduced relative clauses ("the vase, broken by the cat") count as
      clauses, passive when an agent or passive auxiliary is present.
    - Ambiguous participles without a passive auxiliary ("the broken
      vase") count as non-passive.

    Reports:

    - `passive_clause_rate`: passive predicates / all predicates.
    - `n_clauses`: number of predicates.
    - `n_passive_clauses`: number of passive predicates.
    """

    name = "passive-voice"
    description = "Proportion of clauses in the passive voice (spaCy dependency parse)."

    def __init__(self, language: str = "en"):
        super().__init__(language=language)
        self.language = language
        # POS tags come from the tagger + attribute ruler, so those stay
        # in the pipeline (unlike the sentence-length metric, which only
        # needs the parser).
        self._nlp = load_pipeline(language, exclude=["ner", "lemmatizer"])

    def score(self, text: str) -> dict[str, float]:
        doc = self._nlp(text)
        n_clauses = 0
        n_passive = 0
        for token in iter_predicates(doc):
            n_clauses += 1
            if is_passive(token):
                n_passive += 1
        n_tokens = sum(1 for t in doc if not (t.is_punct or t.is_space))
        return {
            "passive_clause_rate": n_passive / n_clauses if n_clauses else math.nan,
            "n_clauses": n_clauses,
            "n_passive_clauses": n_passive,
            "n_tokens": n_tokens,
        }
