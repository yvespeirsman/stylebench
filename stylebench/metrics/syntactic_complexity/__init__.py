"""Syntactic complexity metrics.

This directory is a metric suite: `--metric syntactic-complexity` runs
every metric registered in its `METRICS` in one combined report.
"""

from stylebench.metrics.syntactic_complexity.clause_relations import ClauseRelationsMetric
from stylebench.metrics.syntactic_complexity.mean_sentence_length import MeanSentenceLengthMetric
from stylebench.metrics.syntactic_complexity.passive_voice import PassiveVoiceMetric

METRICS: dict[str, type] = {
    MeanSentenceLengthMetric.name: MeanSentenceLengthMetric,
    PassiveVoiceMetric.name: PassiveVoiceMetric,
    ClauseRelationsMetric.name: ClauseRelationsMetric,
}
