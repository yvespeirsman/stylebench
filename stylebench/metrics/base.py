"""The Metric interface for stylebench.

A metric turns a single piece of writing into one or more named numeric
values. The runner (`stylebench.cli`) aggregates these values across all
documents of a group and reports mean, median, and standard deviation.
"""

from abc import ABC, abstractmethod
from typing import ClassVar


class Metric(ABC):
    """Base class for style metrics.

    Subclasses set `name` and `description` and implement `score()`.
    """

    #: Unique identifier used on the command line, e.g. "mean-word-frequency".
    name: ClassVar[str]

    #: One-line description shown by `--list-metrics` and in reports.
    description: ClassVar[str]

    def __init__(self, **options):
        self.options = options

    @abstractmethod
    def score(self, text: str) -> dict[str, float]:
        """Return the metric's values for a single document.

        Keys are value names (snake_case); values are numbers. The runner
        aggregates every key across documents, so include any bookkeeping
        numbers (e.g. token counts) you want reported too.
        """
