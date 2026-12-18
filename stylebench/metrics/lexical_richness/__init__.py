"""Lexical richness metrics.

This directory is a metric suite: `--metric lexical-richness` runs every
metric registered in its `METRICS` in one combined report.
"""

from stylebench.metrics.lexical_richness.mean_word_frequency import MeanWordFrequencyMetric
from stylebench.metrics.lexical_richness.mean_word_length import MeanWordLengthMetric
from stylebench.metrics.lexical_richness.mattr import MattrMetric

METRICS: dict[str, type] = {
    MeanWordFrequencyMetric.name: MeanWordFrequencyMetric,
    MeanWordLengthMetric.name: MeanWordLengthMetric,
    MattrMetric.name: MattrMetric,
}
