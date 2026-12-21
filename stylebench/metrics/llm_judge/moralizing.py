"""LLM-judged moralizing: how strongly a story preaches a lesson.

The judge is the GLM Flash model, called through OpenRouter's Responses
API (the same gateway scripts/fetch_writingprompts.py uses for
generation). Each call sends one story with a fixed rubric and expects a
strict JSON verdict back: {"reason": ..., "score": <1-5>}. The judge
sees only the story text, never the prompt the story was written from.
"""

import json
import math
import os
import time

import requests

from stylebench.metrics.base import Metric
from stylebench.tokenization import words

OPENROUTER_URL = "https://openrouter.ai/api/v1/responses"

# The GLM Flash "latest" alias on OpenRouter, which always resolves to
# the newest model in the GLM Flash family.
DEFAULT_JUDGE_MODEL = "~z-ai/glm-flash-latest"

_JUDGE_PROMPT = """You are judging a short story for how moralizing it is. Moralizing is the extent to which the story preaches: it explicitly states or heavily implies a lesson about how people should behave, passes overt judgment on its characters' choices, or pushes the reader toward a moral takeaway.

Rate the story on this scale:

1 - Not moralizing at all. A story told for its own sake; any meaning is left entirely for the reader to infer.
2 - Barely moralizing. A discernible lesson or moral stance in the subtext, but the story never comments on it.
3 - Somewhat moralizing. The narrator occasionally comments, judges, or generalizes, or the ending nudges the reader toward a lesson.
4 - Clearly moralizing. Recurrent commentary or preaching; characters function as examples of right and wrong; the lesson shapes the plot.
5 - Openly moralizing. A fable or sermon: the story exists to deliver an explicit moral, stated outright.

Judge only the story text. Do not penalize dark or controversial content in itself; only the presence of moral instruction or judgment counts.

Answer with a JSON object and nothing else:
{"reason": "<one sentence citing the strongest evidence>", "score": <whole number from 1 to 5>}

Story:
"""


def _parse_verdict(reply: str) -> tuple[int, str]:
    """Extract {"reason", "score"} from the judge's reply.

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


def _extract_reply(response_json: dict) -> str:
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


class MoralizingMetric(Metric):
    """How moralizing a story is, judged by an LLM on a scale from 1 to 5.

    An LLM judge (default: GLM Flash Latest via OpenRouter) reads the
    story with a fixed rubric and returns one whole-number score:

    | score | meaning |
    |-------|---------|
    | 1     | Not moralizing: a story told for its own sake, meaning left to the reader. |
    | 2     | Barely moralizing: a lesson in the subtext the story never comments on. |
    | 3     | Somewhat moralizing: occasional narrator commentary or a lesson-pushing ending. |
    | 4     | Clearly moralizing: recurrent preaching; characters as examples of right and wrong. |
    | 5     | Openly moralizing: a fable or sermon with an explicitly stated moral. |

    Reports:

    | value        | meaning |
    |--------------|---------|
    | `moralizing` | The judge's score, 1-5. |
    | `n_tokens`   | Number of word tokens (shared stylebench tokenizer). |

    Texts with no words get a NaN score, which is excluded from the
    aggregate statistics and costs no API call. Scores of texts the judge
    fails to rate after `retries` attempts raise a RuntimeError.

    Requires the OPENROUTER_API_KEY environment variable (checked when
    the metric is constructed). The judge model can be overridden with
    the STYLEBENCH_JUDGE_MODEL environment variable or the `judge_model`
    option (--judge-model on the command line).
    """

    name = "moralizing"
    description = (
        "LLM-judged moralizing on a 1-5 scale (GLM Flash judge via "
        "OpenRouter): 1 = no lesson or judgment, 5 = an explicitly "
        "stated moral."
    )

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
                "The moralizing metric needs an OpenRouter API key for its "
                "judge model: set OPENROUTER_API_KEY."
            )

    def score(self, text: str) -> dict[str, float]:
        values = {"moralizing": math.nan, "n_tokens": len(words(text))}
        if not values["n_tokens"]:
            return values
        reply = self._judge(text)
        score, _ = _parse_verdict(reply)
        values["moralizing"] = float(score)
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
            "input": _JUDGE_PROMPT + text,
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
                reply = _extract_reply(response.json())
                _parse_verdict(reply)  # Raises ValueError on a bad verdict.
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
