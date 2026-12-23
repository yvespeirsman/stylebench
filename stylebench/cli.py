"""Command-line runner for stylebench.

Runs one metric -- or a whole metric suite (e.g. `--metric lexical-richness`)
-- over every model's generated stories and the human originals, aggregates
the metrics' values per group, prints a table, and can append the full
per-document results to a JSONL file (one line per document, written and
flushed as soon as each document is scored). All models draw on the same
human-written stories, so the human originals are pooled into ONE baseline
group.
"""

import argparse
import inspect
import json
import math
import statistics
from pathlib import Path

from stylebench import __version__, keywords
from stylebench.corpus import Story, load_corpora
from stylebench.metrics import METRICS, SUITES, get_metric, list_metrics, list_suites
from stylebench.metrics.base import Metric
from stylebench.results import ResultsWriter

# Column labels for values the table shows more compactly than their
# full JSON names.
_COLUMN_NAMES = {
    "mean_frequency": "mean_freq",
    "mean_zipf_frequency": "mean_zipf",
    "oov_rate": "oov%",
    "mean_word_length": "word_len",
    "flesch_reading_ease": "flesch",
    "gunning_fog": "fog",
    "smog_index": "smog",
    "automated_readability_index": "ari",
    "mattr": "mattr",
    "mean_sentence_length": "sent_len",
    "passive_clause_rate": "passive%",
    "subordination_ratio": "subord%",
    "coordination_ratio": "coord%",
    "n_sentences": "sentences",
    "n_clauses": "clauses",
    "n_passive_clauses": "passive",
    "n_subordinate_clauses": "subord",
    "n_coordinated_clauses": "coord",
    "n_words_scored": "words",
    "n_tokens": "tokens",
}

# The order a metric's values appear in the table.
_COLUMN_ORDER = [
    "mean_word_length",
    "mean_frequency",
    "mean_zipf_frequency",
    "oov_rate",
    "flesch_reading_ease",
    "gunning_fog",
    "smog_index",
    "automated_readability_index",
    "moralizing",
    "show_vs_tell",
    "mattr",
    "mean_sentence_length",
    "passive_clause_rate",
    "subordination_ratio",
    "coordination_ratio",
    "n_sentences",
    "n_clauses",
    "n_passive_clauses",
    "n_subordinate_clauses",
    "n_coordinated_clauses",
    "n_words_scored",
    "n_tokens",
]


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="stylebench",
        description="Compare the writing style of LLMs with style metrics.",
    )
    parser.add_argument("--version", action="version", version=f"stylebench {__version__}")
    parser.add_argument(
        "command",
        nargs="?",
        default="metrics",
        choices=("metrics", "keywords"),
        help="metrics: run style metrics (default). keywords: pairwise "
        "keyword contrasts between models and humans or two models.",
    )
    parser.add_argument(
        "--list-metrics",
        action="store_true",
        help="List the registered metrics and metric suites and exit.",
    )
    parser.add_argument(
        "--metric",
        default="mean-word-frequency",
        metavar="NAME",
        help="Metric name, or a suite name to run several metrics in one "
        "report (default: mean-word-frequency).",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "writingprompts",
        help="Directory with one subdirectory per model (default: writingprompts/).",
    )
    parser.add_argument(
        "--models",
        default=None,
        metavar="A,B",
        help="Comma-separated model directory names to measure (default: all).",
    )
    parser.add_argument(
        "--texts",
        choices=("generated", "human", "both"),
        default="both",
        help="Which texts to score: the models' generated stories, the human "
        "originals, or both (default: both).",
    )
    parser.add_argument(
        "--language",
        default="en",
        metavar="CODE",
        help="Language code for frequency lists (default: en).",
    )
    parser.add_argument(
        "--unique",
        action="store_true",
        help="Average over the distinct words used (types) instead of every "
        "word occurrence (tokens).",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=100,
        metavar="N",
        help="Window size for moving-window metrics such as mattr "
        "(default: 100).",
    )
    parser.add_argument(
        "--judge-model",
        default=None,
        metavar="MODEL",
        help="OpenRouter model for the LLM-judged metrics such as "
        "moralizing and show-vs-tell (default: STYLEBENCH_JUDGE_MODEL "
        "env var or the GLM Flash Latest alias ~z-ai/glm-flash-latest).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional JSON file for the full per-document results.",
    )
    # --- keywords command options ---
    parser.add_argument(
        "--against",
        default="human",
        metavar="PARTNER",
        help="keywords: contrast partner, 'human' (default: each model vs its "
        "own human baseline) or a model name (other models vs that model).",
    )
    parser.add_argument(
        "--pooled",
        action="store_true",
        help="keywords: one contrast of all generated stories vs all unique "
        "human stories, instead of per-model contrasts.",
    )
    parser.add_argument(
        "--all-pairs",
        action="store_true",
        help="keywords: every model vs. its human baseline plus every model "
        "pair (the data the report's keyword explorer needs).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=30,
        help="keywords: characteristic words to show per side (default: 30).",
    )
    parser.add_argument(
        "--min-count",
        type=int,
        default=5,
        help="keywords: minimum combined occurrences for a word to rank (default: 5).",
    )
    parser.add_argument(
        "--smoothing",
        type=float,
        default=0.1,
        help="keywords: add-k smoothing of the log-odds (default: 0.1).",
    )
    parser.add_argument(
        "--lemmatize",
        action="store_true",
        help="keywords: lemmatize words before counting (nltk).",
    )
    parser.add_argument(
        "--strip-stopwords",
        action="store_true",
        help="keywords: remove closed-class words before counting.",
    )
    parser.add_argument(
        "--case-sensitive",
        action="store_true",
        help="keywords: preserve word casing when counting.",
    )
    parser.add_argument(
        "--include-prompt",
        dest="skip_prompt",
        action="store_false",
        help="keywords: include the prompt text in the counts (default: excluded).",
    )
    return parser.parse_args(argv)


def resolve_metrics(name: str) -> list[type[Metric]]:
    """Resolve a metric or suite name to its metric classes."""
    if name in SUITES:
        return list(SUITES[name])
    if name in METRICS:
        return [METRICS[name]]
    raise SystemExit(
        f"Unknown metric {name!r}. Available metrics: {', '.join(list_metrics())}. "
        f"Available suites: {', '.join(list_suites())}."
    )


def metric_options(cls: type[Metric], args: argparse.Namespace) -> dict:
    """Build one metric's options from the CLI flags it accepts.

    Metrics choose which options they support by declaring the
    corresponding keyword parameters on __init__ (e.g. `language`,
    `unique`, `window_size`, `judge_model`).
    """
    candidates = {
        "language": args.language,
        "unique": args.unique,
        "window_size": args.window_size,
        "judge_model": args.judge_model,
    }
    accepted = inspect.signature(cls.__init__).parameters
    return {k: v for k, v in candidates.items() if k in accepted}


def _aggregate(values: list[float]) -> dict:
    """Mean/median/stdev of one value across documents.

    Non-finite values (e.g. NaN from texts too degenerate to score) are
    excluded from the aggregates.
    """
    sample = [v for v in values if math.isfinite(v)]
    if not sample:
        return {"mean": math.nan, "median": math.nan, "stdev": None}
    return {
        "mean": statistics.fmean(sample),
        "median": statistics.median(sample),
        "stdev": statistics.stdev(sample) if len(sample) > 1 else None,
    }


def score_group(
    metrics: list[Metric],
    model: str,
    stories,
    text_attr: str,
    writer: ResultsWriter | None = None,
) -> dict:
    """Score every document of a group with every metric and aggregate.

    Per-document values are nested per metric; each metric's values are
    aggregated across documents. With a writer, documents already in the
    results file are reused instead of rescored, and every newly scored
    document is appended to the file (and flushed) immediately.
    """
    text_source = "generated" if text_attr == "model_text" else "human"
    documents = []
    for story in stories:
        if writer is not None and writer.has(model, text_source, story.story_id):
            documents.append(writer.stored_document(model, text_source, story.story_id))
            continue
        text = getattr(story, text_attr)
        values = {metric.name: metric.score(text) for metric in metrics}
        record = {"story_id": story.story_id, "path": str(story.path), "values": values}
        documents.append(record)
        if writer is not None:
            writer.append_document(model, text_source, record)

    aggregate: dict[str, dict] = {}
    if documents:
        for metric_name in documents[0]["values"]:
            aggregate[metric_name] = {}
            value_keys = documents[0]["values"][metric_name].keys()
            for key in value_keys:
                sample = [d["values"][metric_name][key] for d in documents]
                aggregate[metric_name][key] = _aggregate(sample)

    return {
        "group": model,
        "model": model,
        "text_source": text_source,
        "n_documents": len(documents),
        "aggregate": aggregate,
        "documents": documents,
    }


def run(args: argparse.Namespace) -> dict:
    metric_classes = resolve_metrics(args.metric)
    metrics = [cls(**metric_options(cls, args)) for cls in metric_classes]
    corpora = load_corpora(args.data_root, args.models.split(",") if args.models else None)
    if not corpora:
        raise SystemExit(f"No model directories with stories found under {args.data_root}")

    writer = None
    if args.output:
        writer = ResultsWriter(args.output, metrics, str(args.data_root))
        if writer.existing:
            print(
                f"Resuming: {len(writer.existing)} document(s) already in "
                f"{args.output}; scoring only the rest."
            )

    def scored(model: str, stories, text_attr: str) -> dict:
        group = score_group(metrics, model, stories, text_attr, writer)
        if writer is not None:
            writer.append_group(group)
        return group

    try:
        groups = []
        if args.texts in ("both", "human"):
            # One pooled human baseline: all models draw on the same shared
            # stories/ files, so their human texts are deduplicated by story_id
            # and scored once, instead of once per model.
            pooled: dict[str, Story] = {}
            for corpus in corpora:
                for story in corpus.stories:
                    pooled.setdefault(story.story_id, story)
            groups.append(scored("human", list(pooled.values()), "human_text"))
        if args.texts in ("both", "generated"):
            for corpus in corpora:
                groups.append(scored(corpus.model, corpus.stories, "model_text"))
    finally:
        if writer is not None:
            writer.close()

    return {
        "metrics": [
            {"name": m.name, "description": m.description, "options": m.options}
            for m in metrics
        ],
        "data_root": str(args.data_root),
        "groups": groups,
    }


def format_value(key: str, value: float) -> str:
    """Format one aggregate value for the table."""
    if "zipf" in key:
        return f"{value:.2f}"
    if key == "mean_word_length":
        return f"{value:.2f}"
    if key == "mattr":
        return f"{value:.3f}"
    if key == "mean_sentence_length":
        return f"{value:.1f}"
    if key in ("moralizing", "show_vs_tell"):
        return f"{value:.2f}"
    if key.endswith("_ease") or key in (
        "gunning_fog",
        "smog_index",
        "automated_readability_index",
    ):
        return f"{value:.1f}"
    if key.endswith(("_rate", "_ratio")):
        return f"{value * 100:.1f}%"
    if key.endswith("_frequency"):
        return f"{value:.2e}"
    if key.startswith("n_"):
        return f"{value:,.0f}"
    return f"{value:g}"


def format_value_with_sd(key: str, agg: dict) -> str:
    """Format mean ± standard deviation, or just mean if sd is undefined."""
    formatted = format_value(key, agg["mean"])
    if agg["stdev"] is None:
        return formatted
    return f"{formatted} ± {format_value(key, agg['stdev'])}"


def report_columns(results: dict) -> list[tuple[str, str]]:
    """Return the (metric_name, value_key) pairs shown in the table.

    Only values the metrics actually produce are shown, in each metric's
    _COLUMN_ORDER. Column display names must be unique, so bookkeeping
    values that several metrics produce (e.g. n_tokens) appear once.
    """
    seen: set[str] = set()
    columns: list[tuple[str, str]] = []
    for metric in results["metrics"]:
        produced = set()
        for group in results["groups"]:
            produced.update(group["aggregate"].get(metric["name"], {}))
        ordered = [k for k in _COLUMN_ORDER if k in produced]
        ordered += sorted(k for k in produced if k not in _COLUMN_ORDER)
        for key in ordered:
            display = _COLUMN_NAMES.get(key, key)
            if display in seen:
                continue
            seen.add(display)
            columns.append((metric["name"], key))
    return columns


def print_report(results: dict) -> None:
    print("Metrics: " + ", ".join(m["name"] for m in results["metrics"]))
    for metric in results["metrics"]:
        print(f"  {metric['name']}: {metric['description']}")
        if metric["options"]:
            print(f"  Options ({metric['name']}): {metric['options']}")
    print()

    columns = report_columns(results)

    model_width = max(len(g["model"]) for g in results["groups"]) + 2
    header = f"{'model':<{model_width}} {'texts':<10} {'docs':>6}"
    for _, key in columns:
        header += f" {_COLUMN_NAMES.get(key, key):>18}"
    print(header)

    for group in results["groups"]:
        row = f"{group['model']:<{model_width}} {group['text_source']:<10} {group['n_documents']:>6}"
        for metric_name, key in columns:
            agg = group["aggregate"][metric_name][key]
            row += f" {format_value_with_sd(key, agg):>18}"
        print(row)
    print("(mean ± stdev over documents)")


def main(argv=None) -> None:
    args = parse_args(argv)

    if args.command == "keywords":
        results = keywords.run_keywords(args)
        keywords.print_report(results)
        if args.output:
            args.output.write_text(
                json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            print(f"\nWrote keyword contrasts to: {args.output}")
        return

    if args.list_metrics:
        print("Registered metrics:")
        for name in list_metrics():
            print(f"  {name}")
        print("\nRegistered suites (run with --metric <suite>):")
        for name in list_suites():
            print(f"  {name}")
        return

    results = run(args)
    print_report(results)

    if args.output:
        print(f"\nResults appended to: {args.output}")
