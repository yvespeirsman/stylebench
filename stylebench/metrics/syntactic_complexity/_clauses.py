"""Shared clause detection for the syntactic-complexity metrics.

A *clause* is approximated as one verbal predicate: main verbs,
participles, and standalone copulas. Auxiliary verbs do not count as
clauses, so verb chains ("has been eaten") are one clause. This unit is
shared by the passive-voice and clause-relations metrics so their rates
always refer to the same clause inventory.
"""

# Dependency labels that make a verb an auxiliary rather than a predicate.
AUXILIARY_LABELS = {"aux", "auxpass"}
# Clause-level labels under which a lone auxiliary acts as the predicate
# (e.g. the copula in "The soup is hot", or "and so is mine").
STANDALONE_AUX_LABELS = {"ROOT", "conj"}
# Dependency labels of predicates attached as dependent clauses.
SUBORDINATE_LABELS = {"advcl", "ccomp", "xcomp", "relcl", "acl", "csubj", "csubjpass"}


def is_predicate(token) -> bool:
    """Whether this token heads a clause under the predicate definition."""
    if token.pos_ == "VERB":
        return token.dep_ not in AUXILIARY_LABELS
    if token.pos_ == "AUX":
        return token.dep_ in STANDALONE_AUX_LABELS
    return False


def iter_predicates(doc):
    """Yield the clause-head tokens of `doc` in text order."""
    return (token for token in doc if is_predicate(token))


def classify_clause(token) -> str:
    """Classify a predicate by its attachment: main/subordinate/coordinated/other.

    Coordination here is clausal ("She sang and danced"): noun/phrase
    coordination ("bread and butter") is not a predicate and never counts.
    Conjoined subordinate clauses count as coordinated (their own label
    is conj), and parataxis ("I came, I saw" without a connective) falls
    under "other".
    """
    if token.dep_ == "ROOT":
        return "main"
    if token.dep_ in SUBORDINATE_LABELS:
        return "subordinate"
    if token.dep_ == "conj":
        return "coordinated"
    return "other"
