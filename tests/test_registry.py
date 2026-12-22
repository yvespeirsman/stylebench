"""Tests for the metric registry and suites."""

from stylebench.metrics import METRICS, SUITES, get_metric, list_metrics, list_suites
from stylebench.metrics.lexical_richness import MeanWordFrequencyMetric, MattrMetric


def test_lexical_richness_suite_combines_its_metrics():
    suite_names = [cls.name for cls in SUITES["lexical-richness"]]
    assert "mean-word-frequency" in suite_names
    assert "mattr" in suite_names


def test_every_registered_metric_is_listed():
    assert set(list_metrics()) == set(METRICS)


def test_suites_are_listed():
    assert "lexical-richness" in list_suites()
    assert "readability" in list_suites()
    assert "llm-judge" in list_suites()


def test_llm_judge_suite_combines_its_metrics():
    suite_names = [cls.name for cls in SUITES["llm-judge"]]
    assert "moralizing" in suite_names
    assert "show-vs-tell" in suite_names


def test_get_metric_resolves_names():
    assert isinstance(get_metric("mattr"), MattrMetric)
    assert isinstance(get_metric("mean-word-frequency"), MeanWordFrequencyMetric)


def test_unknown_metric_error_mentions_alternatives():
    try:
        get_metric("no-such-metric")
    except KeyError as exc:
        message = str(exc)
        assert "Available metrics" in message
        assert "Available suites" in message
    else:
        raise AssertionError("expected KeyError")
