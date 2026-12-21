"""The stylebench metric registry.

Metrics live in category directories (`lexical_richness/`, `readability/`).
Each category's `__init__.py` registers its metric classes in its own
`METRICS` dict; this module merges them into the flat `METRICS` registry
used to instantiate single metrics, and derives `SUITES` from the category
names. A suite name (directory name with `_` replaced by `-`) runs all of
the category's metrics in one combined report.

To add a metric: subclass `Metric` in a module inside a category directory
(create the directory if it is new), then register the class in that
category's `METRICS`.
"""

from stylebench.metrics.base import Metric
from stylebench.metrics.lexical_richness import METRICS as _LEXICAL_RICHNESS
from stylebench.metrics.llm_judge import METRICS as _LLM_JUDGE
from stylebench.metrics.readability import METRICS as _READABILITY
from stylebench.metrics.syntactic_complexity import METRICS as _SYNTACTIC_COMPLEXITY

_METRIC_CATEGORIES: dict[str, dict[str, type[Metric]]] = {
    "lexical_richness": _LEXICAL_RICHNESS,
    "llm_judge": _LLM_JUDGE,
    "readability": _READABILITY,
    "syntactic_complexity": _SYNTACTIC_COMPLEXITY,
}

#: All registered metric classes, keyed by metric name.
METRICS: dict[str, type[Metric]] = {}

#: Category suites, keyed by suite name (e.g. "lexical-richness").
SUITES: dict[str, list[type[Metric]]] = {}

for _category, _category_metrics in _METRIC_CATEGORIES.items():
    METRICS.update(_category_metrics)
    SUITES[_category.replace("_", "-")] = list(_category_metrics.values())


def list_metrics() -> list[str]:
    """Return the registered metric names."""
    return sorted(METRICS)


def list_suites() -> list[str]:
    """Return the registered metric suite names."""
    return sorted(SUITES)


def get_metric(name: str, **options) -> Metric:
    """Instantiate a registered metric by name."""
    try:
        cls = METRICS[name]
    except KeyError:
        raise KeyError(
            f"Unknown metric {name!r}. Available metrics: {', '.join(list_metrics())}. "
            f"Available suites: {', '.join(list_suites())}."
        ) from None
    return cls(**options)
