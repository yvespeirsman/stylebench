"""Readability metrics.

This directory is a metric suite: `--metric readability` runs every metric
registered in its `METRICS` in one combined report.
"""

from stylebench.metrics.readability.flesch_reading_ease import ReadabilityMetric

METRICS: dict[str, type] = {
    ReadabilityMetric.name: ReadabilityMetric,
}
