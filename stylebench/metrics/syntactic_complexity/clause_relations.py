"""Syntactic complexity: subordination and coordination ratios."""

import math

from stylebench.metrics.base import Metric
from stylebench.metrics.syntactic_complexity._clauses import classify_clause, iter_predicates
from stylebench.metrics.syntactic_complexity._pipeline import load_pipeline


class ClauseRelationsMetric(Metric):
    """Subordination and coordination ratios over the clauses of a text.

    Both ratios share the clause inventory of the passive-voice metric
    (one clause per verbal predicate) and the same denominator, so they
    read as one breakdown of how clauses are attached:

    - Subordinate: predicates attached as dependent clauses — adverbial
      (advcl, "Walking home, he saw her"), complement (ccomp "He said
      that she left", xcomp "She wants to leave"), relative (relcl/acl,
      "the man who saw us", "the vase, broken by the cat"), and clausal
      subjects (csubj).
    - Coordinated: predicates attached by clausal coordination
      ("She sang and danced"). Noun/phrase coordination ("bread and
      butter") is not a clause and does not count.

    Reports:

    - `subordination_ratio`: subordinate clauses / all clauses.
    - `coordination_ratio`: coordinated clauses / all clauses.
    - `n_clauses`, `n_subordinate_clauses`, `n_coordinated_clauses`: counts.
    """

    name = "clause-relations"
    description = (
        "Subordination and coordination ratios over verbal clauses "
        "(spaCy dependency parse)."
    )

    def __init__(self, language: str = "en"):
        super().__init__(language=language)
        self.language = language
        self._nlp = load_pipeline(language, exclude=["ner", "lemmatizer"])

    def score(self, text: str) -> dict[str, float]:
        doc = self._nlp(text)
        counts = {"main": 0, "subordinate": 0, "coordinated": 0, "other": 0}
        for token in iter_predicates(doc):
            counts[classify_clause(token)] += 1
        n_clauses = sum(counts.values())

        if n_clauses:
            subordination = counts["subordinate"] / n_clauses
            coordination = counts["coordinated"] / n_clauses
        else:
            subordination = coordination = math.nan

        return {
            "subordination_ratio": subordination,
            "coordination_ratio": coordination,
            "n_clauses": n_clauses,
            "n_subordinate_clauses": counts["subordinate"],
            "n_coordinated_clauses": counts["coordinated"],
            "n_tokens": sum(1 for t in doc if not (t.is_punct or t.is_space)),
        }
