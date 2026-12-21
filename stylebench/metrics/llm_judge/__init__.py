"""LLM-judged metrics.

This directory is a metric suite: `--metric llm-judge` runs every metric
registered in its `METRICS` in one combined report. Unlike the other
suites, these metrics call an LLM through OpenRouter instead of
computing values locally, so they need OPENROUTER_API_KEY and make one
API call per document.
"""

from stylebench.metrics.llm_judge.moralizing import MoralizingMetric

METRICS: dict[str, type] = {
    MoralizingMetric.name: MoralizingMetric,
}
