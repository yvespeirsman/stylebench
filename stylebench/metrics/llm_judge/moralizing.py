"""LLM-judged moralizing: how strongly a story preaches a lesson.

The judge is the GLM Flash model, called through OpenRouter's Responses
API (the same gateway scripts/fetch_writingprompts.py uses for
generation). See `stylebench.metrics.llm_judge.base` for the shared
call, retry, and verdict-parsing machinery.
"""

from stylebench.metrics.llm_judge.base import LLMJudgeMetric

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


class MoralizingMetric(LLMJudgeMetric):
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

    See `LLMJudgeMetric` for the shared judge behavior: the API key
    requirement, NaN for wordless texts, retries, and judge model
    overrides.
    """

    name = "moralizing"
    value_name = "moralizing"
    description = (
        "LLM-judged moralizing on a 1-5 scale (GLM Flash judge via "
        "OpenRouter): 1 = no lesson or judgment, 5 = an explicitly "
        "stated moral."
    )
    _prompt = _JUDGE_PROMPT
