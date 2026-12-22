"""Shared plumbing for the LLM-judged metrics.

Every judge metric sends one document to an OpenRouter judge model with
a fixed rubric and expects a strict JSON verdict back:
{"reason": ..., "score": <1-5>}. The judge sees only the document text,
never the prompt the text was written from. Subclasses provide the
rubric prompt and the metric name; this module handles the API call,
retries, and verdict parsing.
"""

import json
import math
import os
import time
from typing import ClassVar

import requests

from stylebench.metrics.base import Metric
from stylebench.tokenization import words

OPENROUTER_URL = "https://openrouter.ai/api/v1/responses"

# The GLM Flash "latest" alias on OpenRouter, which always resolves to
# the newest model in the GLM Flash family.
DEFAULT_JUDGE_MODEL = "~z-ai/glm-flash-latest"


def parse_verdict(reply: str) -> tuple[int, str]:
    """Extract {"reason", "score"} from a judge's reply.

    Tolerates markdown code fences and surrounding prose; raises
    ValueError when no whole-number score from 1 to 5 can be recovered.
    """
    try:
        data = json.loads(reply.strip())
    except json.JSONDecodeError:
        start, end = reply.find("{"), reply.rfind("}")
        if start == -1 or end <= start:
            raise ValueError(f"No JSON object in judge reply: {reply[:200]!r}") from None
        try:
            data = json.loads(reply[start : end + 1])
        except json.JSONDecodeError as exc:
            raise ValueError(f"Unparseable JSON in judge reply: {reply[:200]!r}") from exc
    if not isinstance(data, dict) or "score" not in data:
        raise ValueError(f"Judge reply has no score: {reply[:200]!r}")
    score = data["score"]
    if isinstance(score, str) and score.strip().isdigit():
        score = int(score.strip())
    # bool is an int subclass; reject it explicitly.
    if (
        isinstance(score, bool)
        or not isinstance(score, (int, float))
        or int(score) != score
        or not 1 <= score <= 5
    ):
        raise ValueError(f"Judge score is not a whole number from 1 to 5: {score!r}")
    return int(score), str(data.get("reason", ""))


def extract_reply(response_json: dict) -> str:
    """Extract the judge's text from an OpenRouter API payload.

    Mirrors extract_text() in scripts/fetch_writingprompts.py: the
    Responses API shape first, a chat-completions fallback second.
    """
    for item in response_json.get("output", []):
        if item.get("type") == "message":
            for part in item.get("content", []):
                if part.get("type") == "output_text":
                    return part.get("text", "").strip()
            # Fallback: content may be a list of plain text dicts.
            for part in item.get("content", []):
                if "text" in part:
                    return part["text"].strip()
    for choice in response_json.get("choices", []):
        message = choice.get("message", {})
        if "content" in message:
            return message["content"].strip()
    raise RuntimeError(f"Could not extract text from response: {response_json}")


class LLMJudgeMetric(Metric):
    """Base class for metrics scored by an LLM judge on a scale from 1 to 5.

    An LLM judge (default: GLM Flash Latest via OpenRouter) reads the
    document with the subclass's fixed rubric and returns one
    whole-number score. The score is reported under the metric's
    `value_name`, alongside `n_tokens` (the shared stylebench tokenizer).

    Documents with no words get a NaN score, which is excluded from the
    aggregate statistics and costs no API call. Documents the judge
    fails to rate after `retries` attempts raise a RuntimeError.

    Requires the OPENROUTER_API_KEY environment variable (checked when
    the metric is constructed). The judge model can be overridden with
    the STYLEBENCH_JUDGE_MODEL environment variable or the `judge_model`
    option (--judge-model on the command line).
    """

    #: The rubric prompt, prepended to the document text.
    _prompt: ClassVar[str]

    #: The name the judge's score is reported under in the results.
    #: Value names are snake_case even when the metric name is
    #: hyphenated (metric "show-vs-tell", value "show_vs_tell").
    value_name: ClassVar[str]

    def __init__(
        self,
        judge_model: str | None = None,
        retries: int = 3,
        timeout: int = 120,
    ):
        model = judge_model or os.environ.get("STYLEBENCH_JUDGE_MODEL") or DEFAULT_JUDGE_MODEL
        super().__init__(judge_model=model, retries=retries, timeout=timeout)
        self.judge_model = model
        self.retries = retries
        self.timeout = timeout
        self._n_scored = 0
        self.api_key = os.environ.get("OPENROUTER_API_KEY")
        if not self.api_key:
            raise RuntimeError(
                f"The {self.name} metric needs an OpenRouter API key for its "
                "judge model: set OPENROUTER_API_KEY."
            )

    def score(self, text: str) -> dict[str, float]:
        values = {self.value_name: math.nan, "n_tokens": len(words(text))}
        if not values["n_tokens"]:
            return values
        reply = self._judge(text)
        score, _ = parse_verdict(reply)
        values[self.value_name] = float(score)
        self._n_scored += 1
        print(f"  judged {self._n_scored} text(s); last score {score}/5")
        return values

    def _judge(self, text: str) -> str:
        """Ask the judge model for a verdict, retrying transient failures.

        A failed transport call, an unparseable reply, and an
        out-of-range score all count as failures and are retried.
        """
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.judge_model,
            "input": self._prompt + text,
            "temperature": 0,
        }
        last_error = None
        for attempt in range(self.retries):
            try:
                response = requests.post(
                    OPENROUTER_URL,
                    headers=headers,
                    data=json.dumps(payload),
                    timeout=self.timeout,
                )
                response.raise_for_status()
                reply = extract_reply(response.json())
                parse_verdict(reply)  # Raises ValueError on a bad verdict.
                return reply
            except Exception as exc:
                last_error = exc
                wait = 2**attempt
                print(
                    f"  Judge call failed (attempt {attempt + 1}/{self.retries}): "
                    f"{exc}. Retrying in {wait}s..."
                )
                time.sleep(wait)
        raise RuntimeError(f"Judge failed after {self.retries} attempts: {last_error}")
