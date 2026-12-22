"""LLM-judged show versus tell: how much a story dramatizes.

The judge is the GLM Flash model, called through OpenRouter's Responses
API (the same gateway scripts/fetch_writingprompts.py uses for
generation). See `stylebench.metrics.llm_judge.base` for the shared
call, retry, and verdict-parsing machinery.
"""

from stylebench.metrics.llm_judge.base import LLMJudgeMetric

_JUDGE_PROMPT = """You are judging a short story for show versus tell. Showing is the extent to which the story dramatizes its events and feelings through concrete scenes, actions, dialogue, and sensory detail, leaving the reader to infer what is happening and how the characters feel. Telling is the opposite: the narrator summarizes events and announces feelings or meanings outright ("she was devastated", "it was the happiest day of his life").

Rate the story on this scale, from fully shown to fully told:

1 - Pure showing. Vivid scenes and sensory detail throughout; the reader infers everything; no emotion or meaning is ever announced.
2 - Mostly showing. The story unfolds in concrete scenes; feelings emerge through action and dialogue, with only occasional summary.
3 - Balanced. The story alternates between dramatized scenes and narrated summary.
4 - Mostly telling. A few brief moments of scene or dialogue, but the story mainly reports events and names emotions.
5 - Pure telling. The narrator reports and summarizes; feelings and meanings are stated outright; little or nothing is dramatized in scene.

Judge only the story text. Judge the story's overall balance rather than single sentences: a brief summary line that orients the reader is normal and does not by itself lower the score.

Answer with a JSON object and nothing else:
{"reason": "<one sentence citing the strongest evidence>", "score": <whole number from 1 to 5>}

Story:

"""


class ShowVsTellMetric(LLMJudgeMetric):
    """Where a story sits on the show-versus-tell spectrum, judged from 1 to 5.

    An LLM judge (default: GLM Flash Latest via OpenRouter) reads the
    story with a fixed rubric and returns one whole-number score:

    | score | meaning |
    |-------|---------|
    | 1     | Pure showing: vivid scenes and sensory detail; the reader infers everything. |
    | 2     | Mostly showing: the story unfolds in scenes; feelings emerge through action and dialogue. |
    | 3     | Balanced: dramatized scenes alternate with narrated summary. |
    | 4     | Mostly telling: a few brief scenes, but events mostly reported and emotions named. |
    | 5     | Pure telling: the narrator reports and summarizes; feelings and meanings are stated outright. |

    Reports:

    | value          | meaning |
    |----------------|---------|
    | `show_vs_tell` | The judge's score, 1-5. |
    | `n_tokens`     | Number of word tokens (shared stylebench tokenizer). |

    See `LLMJudgeMetric` for the shared judge behavior: the API key
    requirement, NaN for wordless texts, retries, and judge model
    overrides.
    """

    name = "show-vs-tell"
    value_name = "show_vs_tell"
    description = (
        "LLM-judged show versus tell on a 1-5 scale (GLM Flash judge via "
        "OpenRouter): 1 = fully shown in scene, dialogue, and detail, "
        "5 = summarized and announced."
    )
    _prompt = _JUDGE_PROMPT
