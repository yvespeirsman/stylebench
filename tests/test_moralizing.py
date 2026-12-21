"""Tests for the moralizing metric.

The OpenRouter API is stubbed, so these tests make no network calls and
cost nothing.
"""

import json
import math

import pytest

import stylebench.metrics.llm_judge.moralizing as moralizing
from stylebench.metrics.llm_judge.moralizing import MoralizingMetric, _parse_verdict

STORY = "The ant worked all summer while the grasshopper played. Winter came."
VERDICT = '{"reason": "The ending spells out the moral directly.", "score": 5}'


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
    monkeypatch.setattr(moralizing.time, "sleep", lambda seconds: None)
    requests_seen = []

    def fake_post(url, headers=None, data=None, timeout=None):
        requests_seen.append(
            {"url": url, "headers": headers, "body": json.loads(data), "timeout": timeout}
        )
        if status_code >= 400:
            return FakeResponse({}, status_code)
        return FakeResponse((payload or responses_payload)(reply))

    monkeypatch.setattr(moralizing.requests, "post", fake_post)
    return requests_seen


def test_scores_the_judge_verdict(monkeypatch):
    patch_judge(monkeypatch)
    values = MoralizingMetric().score(STORY)
    assert values["moralizing"] == 5.0
    assert values["n_tokens"] == 11  # words(), punctuation excluded


def test_request_targets_openrouter_with_key_and_story(monkeypatch):
    requests_seen = patch_judge(monkeypatch)
    MoralizingMetric().score(STORY)
    assert len(requests_seen) == 1
    request = requests_seen[0]
    assert request["url"] == moralizing.OPENROUTER_URL
    assert request["headers"]["Authorization"] == "Bearer test-key"
    assert STORY in request["body"]["input"]
    assert request["body"]["model"] == moralizing.DEFAULT_JUDGE_MODEL


def test_default_judge_model_is_glm_flash_latest(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    assert MoralizingMetric().judge_model == "~z-ai/glm-flash-latest"


def test_judge_model_env_override(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("STYLEBENCH_JUDGE_MODEL", "z-ai/glm-5.3-flash")
    assert MoralizingMetric().judge_model == "z-ai/glm-5.3-flash"


def test_judge_model_option_beats_env(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("STYLEBENCH_JUDGE_MODEL", "z-ai/glm-5.3-flash")
    assert MoralizingMetric(judge_model="other/model").judge_model == "other/model"


def test_missing_api_key_fails_fast(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        MoralizingMetric()


@pytest.mark.parametrize(
    "payload_fn",
    [responses_payload, chat_payload],
    ids=["responses-api", "chat-completions"],
)
def test_both_api_response_shapes_are_supported(monkeypatch, payload_fn):
    patch_judge(monkeypatch, payload=payload_fn)
    assert MoralizingMetric().score(STORY)["moralizing"] == 5.0


@pytest.mark.parametrize(
    "reply",
    [
        VERDICT,
        f"```json\n{VERDICT}\n```",
        f"Sure! Here is my verdict.\n{VERDICT}\nHope that helps.",
        '{"score": 5}',
    ],
)
def test_reply_variants_are_parsed(monkeypatch, reply):
    patch_judge(monkeypatch, reply=reply)
    assert MoralizingMetric().score(STORY)["moralizing"] == 5.0


def test_wordless_text_scores_nan_without_api_call(monkeypatch):
    requests_seen = patch_judge(monkeypatch)
    for text in ("", "...", "!!! ???"):
        values = MoralizingMetric().score(text)
        assert math.isnan(values["moralizing"])
        assert values["n_tokens"] == 0
    assert requests_seen == []


def test_bad_verdicts_are_retried(monkeypatch):
    replies = iter(['{"score": 6}', "no json here", VERDICT])
    requests_seen = patch_judge(
        monkeypatch, reply=None, payload=lambda _reply: responses_payload(next(replies))
    )
    values = MoralizingMetric(retries=3).score(STORY)
    assert values["moralizing"] == 5.0
    assert len(requests_seen) == 3


def test_exhausted_retries_raise(monkeypatch):
    patch_judge(monkeypatch, reply='{"score": 9}')
    with pytest.raises(RuntimeError, match="Judge failed after 1 attempts"):
        MoralizingMetric(retries=1).score(STORY)


def test_http_error_is_retried_then_raises(monkeypatch):
    patch_judge(monkeypatch, status_code=500)
    with pytest.raises(RuntimeError, match="Judge failed after 2 attempts"):
        MoralizingMetric(retries=2).score(STORY)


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
    assert _parse_verdict(reply)[0] == expected


@pytest.mark.parametrize(
    "reply",
    ['{"score": 0}', '{"score": 6}', '{"score": 3.5}', '{"score": "high"}', "{}", "[]", ""],
)
def test_parse_verdict_rejects_invalid_scores(reply):
    with pytest.raises(ValueError):
        _parse_verdict(reply)
