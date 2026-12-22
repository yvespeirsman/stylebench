"""Tests for the LLM-judged metrics.

The OpenRouter API is stubbed, so these tests make no network calls and
cost nothing. Every metric runs the same base-class plumbing with its
own rubric, so the shared behavior is tested once per metric class.
"""

import json
import math

import pytest

import stylebench.metrics.llm_judge.base as llm_judge
from stylebench.metrics.llm_judge.base import LLMJudgeMetric, parse_verdict
from stylebench.metrics.llm_judge.moralizing import MoralizingMetric
from stylebench.metrics.llm_judge.show_vs_tell import ShowVsTellMetric

STORY = "The ant worked all summer while the grasshopper played. Winter came."
VERDICT = '{"reason": "The ending spells it out directly.", "score": 5}'
METRIC_CLASSES = [MoralizingMetric, ShowVsTellMetric]
# A phrase each rubric is guaranteed to contain, so a request can be
# traced back to the metric that sent it.
RUBRIC_MARKERS = {
    MoralizingMetric: "how moralizing it is",
    ShowVsTellMetric: "show versus tell",
}


class FakeResponse:
    def __init__(self, payload, status_code=200):
        self.payload = payload
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self.payload


def responses_payload(text):
    """OpenRouter Responses API shape."""
    return {
        "output": [
            {"type": "message", "content": [{"type": "output_text", "text": text}]}
        ]
    }


def chat_payload(text):
    """Chat-completions fallback shape."""
    return {"choices": [{"message": {"content": text}}]}


def patch_judge(monkeypatch, reply=VERDICT, payload=None, status_code=200):
    """Stub the OpenRouter call; returns the list of request payloads seen."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(llm_judge.time, "sleep", lambda seconds: None)
    requests_seen = []

    def fake_post(url, headers=None, data=None, timeout=None):
        requests_seen.append(
            {"url": url, "headers": headers, "body": json.loads(data), "timeout": timeout}
        )
        if status_code >= 400:
            return FakeResponse({}, status_code)
        return FakeResponse((payload or responses_payload)(reply))

    monkeypatch.setattr(llm_judge.requests, "post", fake_post)
    return requests_seen


@pytest.mark.parametrize("metric_cls", METRIC_CLASSES, ids=["moralizing", "show-vs-tell"])
class TestLLMJudgePlumbing:
    """The shared judge behavior, verified for every registered judge metric."""

    def test_scores_the_judge_verdict(self, metric_cls, monkeypatch):
        patch_judge(monkeypatch)
        values = metric_cls().score(STORY)
        assert values[metric_cls.value_name] == 5.0
        assert values["n_tokens"] == 11  # words(), punctuation excluded

    def test_request_targets_openrouter_with_rubric_and_story(
        self, metric_cls, monkeypatch
    ):
        requests_seen = patch_judge(monkeypatch)
        metric_cls().score(STORY)
        assert len(requests_seen) == 1
        request = requests_seen[0]
        assert request["url"] == llm_judge.OPENROUTER_URL
        assert request["headers"]["Authorization"] == "Bearer test-key"
        assert STORY in request["body"]["input"]
        assert RUBRIC_MARKERS[metric_cls] in request["body"]["input"]
        assert request["body"]["model"] == llm_judge.DEFAULT_JUDGE_MODEL

    def test_default_judge_model_is_glm_flash_latest(self, metric_cls, monkeypatch):
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
        assert metric_cls().judge_model == "~z-ai/glm-flash-latest"

    def test_judge_model_env_override(self, metric_cls, monkeypatch):
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
        monkeypatch.setenv("STYLEBENCH_JUDGE_MODEL", "z-ai/glm-5.3-flash")
        assert metric_cls().judge_model == "z-ai/glm-5.3-flash"

    def test_judge_model_option_beats_env(self, metric_cls, monkeypatch):
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
        monkeypatch.setenv("STYLEBENCH_JUDGE_MODEL", "z-ai/glm-5.3-flash")
        assert metric_cls(judge_model="other/model").judge_model == "other/model"

    def test_missing_api_key_fails_fast(self, metric_cls, monkeypatch):
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
            metric_cls()

    @pytest.mark.parametrize(
        "payload_fn",
        [responses_payload, chat_payload],
        ids=["responses-api", "chat-completions"],
    )
    def test_both_api_response_shapes_are_supported(
        self, metric_cls, monkeypatch, payload_fn
    ):
        patch_judge(monkeypatch, payload=payload_fn)
        assert metric_cls().score(STORY)[metric_cls.value_name] == 5.0

    @pytest.mark.parametrize(
        "reply",
        [
            VERDICT,
            f"```json\n{VERDICT}\n```",
            f"Sure! Here is my verdict.\n{VERDICT}\nHope that helps.",
            '{"score": 5}',
        ],
    )
    def test_reply_variants_are_parsed(self, metric_cls, monkeypatch, reply):
        patch_judge(monkeypatch, reply=reply)
        assert metric_cls().score(STORY)[metric_cls.value_name] == 5.0

    def test_wordless_text_scores_nan_without_api_call(self, metric_cls, monkeypatch):
        requests_seen = patch_judge(monkeypatch)
        for text in ("", "...", "!!! ???"):
            values = metric_cls().score(text)
            assert math.isnan(values[metric_cls.value_name])
            assert values["n_tokens"] == 0
        assert requests_seen == []

    def test_bad_verdicts_are_retried(self, metric_cls, monkeypatch):
        replies = iter(['{"score": 6}', "no json here", VERDICT])
        requests_seen = patch_judge(
            monkeypatch, reply=None, payload=lambda _reply: responses_payload(next(replies))
        )
        values = metric_cls(retries=3).score(STORY)
        assert values[metric_cls.value_name] == 5.0
        assert len(requests_seen) == 3

    def test_exhausted_retries_raise(self, metric_cls, monkeypatch):
        patch_judge(monkeypatch, reply='{"score": 9}')
        with pytest.raises(RuntimeError, match="Judge failed after 1 attempts"):
            metric_cls(retries=1).score(STORY)

    def test_http_error_is_retried_then_raises(self, metric_cls, monkeypatch):
        patch_judge(monkeypatch, status_code=500)
        with pytest.raises(RuntimeError, match="Judge failed after 2 attempts"):
            metric_cls(retries=2).score(STORY)


def test_metrics_subclass_the_shared_base():
    assert issubclass(MoralizingMetric, LLMJudgeMetric)
    assert issubclass(ShowVsTellMetric, LLMJudgeMetric)


@pytest.mark.parametrize(
    "reply, expected",
    [
        ('{"reason": "x", "score": 1}', 1),
        ('{"score": 5}', 5),
        ('{"score": "3"}', 3),
        ('{"score": 4.0}', 4),
        ('```json\n{"score": 2}\n```', 2),
    ],
)
def test_parse_verdict_accepts_valid_scores(reply, expected):
    assert parse_verdict(reply)[0] == expected


@pytest.mark.parametrize(
    "reply",
    ['{"score": 0}', '{"score": 6}', '{"score": 3.5}', '{"score": "high"}', "{}", "[]", ""],
)
def test_parse_verdict_rejects_invalid_scores(reply):
    with pytest.raises(ValueError):
        parse_verdict(reply)
