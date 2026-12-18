#!/usr/bin/env python3
"""Compare word frequencies between human-written and LLM-generated stories.

Deprecated wrapper, kept for the original workflow: this is the *pooled*
comparison of every model's generated stories against all unique human
stories. Prefer the bench command, which also supports per-model and
model-vs-model contrasts:

    .venv/bin/python -m stylebench keywords --models mistral-5-flash
    .venv/bin/python -m stylebench keywords --models gpt-6-luna,mistral-5-flash --against gpt-6-luna

Human stories are deduplicated by story id here (the original script
counted the copies in each model directory separately).
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from stylebench import keywords

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pooled human-vs-LLM keyword contrast (see module docstring)."
    )
    parser.add_argument(
        "--data-root", type=Path, default=ROOT / "writingprompts",
        help="Split-corpus root (default: ../writingprompts).",
    )
    parser.add_argument("--output", type=Path, help="Optional JSON file for the results.")
    parser.add_argument("--top-k", type=int, default=30)
    parser.add_argument("--min-count", type=int, default=5)
    parser.add_argument("--lemmatize", action="store_true")
    parser.add_argument("--strip-stopwords", action="store_true")
    parser.add_argument("--case-sensitive", action="store_true")
    args = parser.parse_args()

    results = keywords.run_keywords(SimpleNamespace(**vars(args), models=None, against="human",
                                                     pooled=True, smoothing=0.1, skip_prompt=True))
    keywords.print_report(results)

    if args.output:
        args.output.write_text(
            json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"\nWrote detailed results to: {args.output}")


if __name__ == "__main__":
    main()
