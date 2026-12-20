#!/usr/bin/env python3
"""Generate an HTML report with visualizations of all stylebench metrics.

Reads the per-document result files produced by `python -m stylebench
--output ...`, merges them per story, and writes a self-contained HTML page
(inline SVG charts; the only JavaScript is the interactive keyword-picker,
no external assets) to `stylebench_report.html`.

The human baselines of all models are pooled into one human reference
group (unique story ids); each model appears with its generated stories.
"""

import html
import json
import math
import statistics
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

RESULT_FILES = [
    ROOT / "results_lexical_richness.json",
    ROOT / "results_readability.json",
    ROOT / "results_syntactic_complexity.json",
]
KEYWORDS_RESULTS = ROOT / "results_keywords.json"
OUTPUT = ROOT / "stylebench_report.html"

# One human reference group pools every model's human baseline (deduplicated
# by story_id); each model keeps its own generated group.
HUMAN_LABEL = "human"
HUMAN_COLOR = "#64748b"
MODEL_COLORS = {
    "claude-haiku-5.5": "#d97706",
    "claude-sonnet-5.5": "#7c3aed",
    "gpt-6-luna": "#0f766e",
    "mistral-5-flash": "#2563eb",
    "mistral-5-nano": "#dc2626",
    "deepseek-v4.1-flash-1214": "#059669",
}
FALLBACK_COLORS = ["#7c3aed", "#dc2626", "#2563eb", "#059669"]

# Where each merged per-document value lives in the results files:
# short key -> (metric name in the results JSON, value name).
VALUE_SOURCES = {
    "meanfreq": ("mean-word-frequency", "mean_frequency"),
    "oov": ("mean-word-frequency", "oov_rate"),
    "zipf": ("mean-word-frequency", "mean_zipf_frequency"),
    "wlen": ("mean-word-length", "mean_word_length"),
    "mattr": ("mattr", "mattr"),
    "flesch": ("readability", "flesch_reading_ease"),
    "fog": ("readability", "gunning_fog"),
    "smog": ("readability", "smog_index"),
    "ari": ("readability", "automated_readability_index"),
    "sentlen": ("mean-sentence-length", "mean_sentence_length"),
    "passive": ("passive-voice", "passive_clause_rate"),
    "subord": ("clause-relations", "subordination_ratio"),
    "coord": ("clause-relations", "coordination_ratio"),
}

# The metrics shown in the report. `key` is the short key used in the
# merged per-document data; value comes from the named metric's result.
METRICS = [
    {
        "key": "zipf",
        "label": "Mean Zipf word frequency",
        "json_metric": "mean-word-frequency",
        "value": "mean_zipf_frequency",
        "desc": "log10 of occurrences per billion words — higher = more common words",
        "fmt": "{:.2f}",
        "table_header": "mean_zipf",
    },
    {
        "key": "wlen",
        "label": "Mean word length",
        "json_metric": "mean-word-length",
        "value": "mean_word_length",
        "desc": "average characters per word — higher = longer, often rarer words",
        "fmt": "{:.2f}",
        "table_header": "word_len",
    },
    {
        "key": "mattr",
        "label": "MATTR (lexical richness)",
        "json_metric": "mattr",
        "value": "mattr",
        "desc": "moving-average type-token ratio, window 100 — higher = more varied vocabulary",
        "fmt": "{:.3f}",
        "table_header": "mattr",
    },
    {
        "key": "flesch",
        "label": "Flesch Reading Ease",
        "json_metric": "readability",
        "value": "flesch_reading_ease",
        "desc": "higher = easier to read (plain English ≈ 60–70)",
        "fmt": "{:.1f}",
        "table_header": "flesch",
    },
    {
        "key": "fog",
        "label": "Gunning Fog index",
        "json_metric": "readability",
        "value": "gunning_fog",
        "desc": "U.S. grade level needed to read the text — higher = harder",
        "fmt": "{:.1f}",
        "table_header": "fog",
    },
    {
        "key": "smog",
        "label": "SMOG index",
        "json_metric": "readability",
        "value": "smog_index",
        "desc": "U.S. grade level from polysyllable counts — higher = harder",
        "fmt": "{:.1f}",
        "table_header": "smog",
    },
    {
        "key": "ari",
        "label": "Automated Readability Index",
        "json_metric": "readability",
        "value": "automated_readability_index",
        "desc": "U.S. grade level from characters/word and words/sentence — higher = harder",
        "fmt": "{:.1f}",
        "table_header": "ari",
    },
    {
        "key": "sentlen",
        "label": "Mean sentence length",
        "json_metric": "mean-sentence-length",
        "value": "mean_sentence_length",
        "desc": "words per sentence (spaCy segmentation) — higher = longer, more complex sentences",
        "fmt": "{:.1f}",
        "table_header": "sent_len",
    },
    {
        "key": "passive",
        "label": "Passive voice",
        "json_metric": "passive-voice",
        "value": "passive_clause_rate",
        "desc": "share of verbal predicates in the passive voice (dependency parse)",
        "fmt": "{:.1%}",
        "table_header": "passive",
    },
    {
        "key": "subord",
        "label": "Subordination ratio",
        "json_metric": "clause-relations",
        "value": "subordination_ratio",
        "desc": "subordinate clauses / all clauses (dependency parse)",
        "fmt": "{:.1%}",
        "table_header": "subord",
    },
    {
        "key": "coord",
        "label": "Coordination ratio",
        "json_metric": "clause-relations",
        "value": "coordination_ratio",
        "desc": "clausally coordinated clauses / all clauses (dependency parse)",
        "fmt": "{:.1%}",
        "table_header": "coord",
    },
]

TABLE_ONLY = [
    {
        "label": "mean_freq (raw)",
        "json_metric": "mean-word-frequency",
        "value": "mean_frequency",
        "fmt": lambda v: f"{v:.2e}",
    },
    {
        "label": "oov%",
        "json_metric": "mean-word-frequency",
        "value": "oov_rate",
        "fmt": lambda v: f"{v * 100:.1f}%",
    },
]


def stats(values):
    """Mean/median/stdev over finite values (mirrors the runner's aggregation)."""
    sample = [v for v in values if math.isfinite(v)]
    if not sample:
        return {"mean": math.nan, "median": math.nan, "stdev": None}
    return {
        "mean": statistics.fmean(sample),
        "median": statistics.median(sample),
        "stdev": statistics.stdev(sample) if len(sample) > 1 else None,
    }


def build_aggregate(docs):
    """Aggregate the merged per-document values into the results-JSON shape."""
    aggregate = {}
    for key, (json_metric, value_name) in VALUE_SOURCES.items():
        aggregate.setdefault(json_metric, {})[value_name] = stats(
            [d[key] for d in docs]
        )
    return aggregate


def load_groups():
    """Merge the result files into report groups.

    Every model's human baseline is pooled into ONE human reference group:
    the union of the human rows, deduplicated by story_id (the same story
    appears in several models' baselines). Each model keeps its own
    generated group. All aggregates are recomputed from the merged
    per-document values.
    """
    # (model, text_source) -> story_id -> {short_key: value}
    merged: dict[tuple, dict[str, dict]] = {}
    for path in RESULT_FILES:
        results = json.loads(path.read_text(encoding="utf-8"))
        for group in results["groups"]:
            per_story = merged.setdefault((group["model"], group["text_source"]), {})
            for doc in group["documents"]:
                entry = per_story.setdefault(doc["story_id"], {})
                for short, (json_metric, value_name) in VALUE_SOURCES.items():
                    block = doc["values"].get(json_metric)
                    if block is not None and value_name in block:
                        entry.setdefault(short, block[value_name])

    def make_docs(per_story):
        return [
            {"story_id": sid, **{k: math.nan for k in VALUE_SOURCES}, **per_story[sid]}
            for sid in sorted(per_story)
        ]

    def make_group(model, text_source, label, color, docs):
        return {
            "model": model,
            "text_source": text_source,
            "label": label,
            "color": color,
            "docs": docs,
            "aggregate": build_aggregate(docs),
        }

    groups = []

    # One pooled human reference: the union of every model's human baseline.
    human_story_ids: dict[str, None] = {}
    for (model, text_source), per_story in merged.items():
        if text_source == "human":
            for sid in per_story:
                human_story_ids.setdefault(sid)
    if human_story_ids:
        pooled = {}
        for (model, text_source), per_story in merged.items():
            if text_source != "human":
                continue
            for sid in human_story_ids:
                if sid in per_story:
                    pooled.setdefault(sid, per_story[sid])
        docs = [
            {"story_id": sid, **{k: math.nan for k in VALUE_SOURCES}, **pooled[sid]}
            for sid in sorted(pooled)
        ]
        groups.append(
            make_group("human", "human", HUMAN_LABEL, HUMAN_COLOR, docs)
        )

    fallback = iter(FALLBACK_COLORS)
    for (model, text_source), per_story in merged.items():
        if text_source != "generated":
            continue
        docs = make_docs(per_story)
        color = MODEL_COLORS.get(model) or next(fallback)
        groups.append(make_group(model, text_source, model, color, docs))
    return groups


def values(groups, metric):
    """All finite per-document values of one metric, pooled."""
    out = []
    for group in groups:
        out.extend(d[metric["key"]] for d in group["docs"] if math.isfinite(d[metric["key"]]))
    return out


def fmt_metric(metric, value):
    return metric["fmt"].format(value) if isinstance(metric["fmt"], str) else metric["fmt"](value)


def fmt_with_sd(metric, agg):
    if not math.isfinite(agg["mean"]):
        return "—"
    mean = fmt_metric(metric, agg["mean"])
    sd = agg["stdev"]
    if sd is None:
        return mean
    return f"{mean} ± {fmt_metric(metric, sd)}"


def nice_ticks(lo, hi, target=5):
    """Round tick positions covering [lo, hi]."""
    span = hi - lo
    if span <= 0:
        return [lo]
    raw = span / target
    magnitude = 10 ** math.floor(math.log10(raw))
    step = magnitude
    for multiplier in (1, 2, 2.5, 5, 10):
        if span / (multiplier * magnitude) <= target:
            step = multiplier * magnitude
            break
    ticks = []
    tick = math.floor(lo / step) * step
    while tick <= hi + step * 1e-6:
        ticks.append(round(tick, 10))
        tick += step
    return ticks


def data_range(groups, metric, pad=0.06):
    vals = values(groups, metric)
    lo, hi = min(vals), max(vals)
    margin = (hi - lo) * pad or 1.0
    return lo - margin, hi + margin


# --------------------------------------------------------------------------
# SVG builders (inline, static; tooltips via <title>)
# --------------------------------------------------------------------------

_SVG_TEXT = 'font-family="system-ui, sans-serif"'


def point_range_chart(groups, metric, width=470, label_w=168):
    """Horizontal mean ± sd chart, one row per group."""
    # Groups without a value for this metric (e.g. a new model not yet run
    # through every metric) get no row.
    rows = []
    for group in groups:
        agg = group["aggregate"][metric["json_metric"]][metric["value"]]
        if math.isfinite(agg["mean"]):
            rows.append((group, agg))
    if not rows:
        return ""

    left, right, top, row_h = label_w, 26, 8, 36
    plot_w = width - left - right
    height = top + row_h * len(rows) + 30
    lo, hi = data_range(groups, metric, pad=0.10)

    def x(v):
        return left + (v - lo) / (hi - lo) * plot_w

    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="{width}" role="img" '
        f'aria-label="{html.escape(metric["label"])} group means">'
    ]
    for tick in nice_ticks(lo, hi):
        tx = round(x(tick), 1)
        parts.append(
            f'<line x1="{tx}" y1="{top}" x2="{tx}" y2="{height - 24}" '
            f'stroke="#e2e8f0" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{tx}" y="{height - 8}" text-anchor="middle" '
            f'{_SVG_TEXT} font-size="10.5" fill="#94a3b8">{fmt_metric(metric, tick)}</text>'
        )

    for i, (group, agg) in enumerate(rows):
        cy = round(top + row_h * i + row_h / 2, 1)
        mean, sd = agg["mean"], agg["stdev"] or 0.0
        xm, xlo, xhi = round(x(mean), 1), round(x(mean - sd), 1), round(x(mean + sd), 1)
        color = group["color"]
        parts.append(
            f'<text x="{left - 10}" y="{cy + 4}" text-anchor="end" {_SVG_TEXT} '
            f'font-size="11.5" fill="#334155">{html.escape(group["label"])}</text>'
        )
        parts.append(
            f'<line x1="{xlo}" y1="{cy}" x2="{xhi}" y2="{cy}" stroke="{color}" '
            f'stroke-width="2.5" stroke-linecap="round" opacity="0.55">'
            f'<title>{html.escape(group["label"])}: sd</title></line>'
        )
        parts.append(
            f'<circle cx="{xm}" cy="{cy}" r="5.5" fill="{color}">'
            f'<title>{html.escape(group["label"])}: mean {fmt_metric(metric, mean)}</title>'
            f'</circle>'
        )
    parts.append("</svg>")
    return "".join(parts)


def histogram_chart(groups, metric, width=560, bins=28):
    """Overlaid per-document distributions (density step areas)."""
    left, right, top, bottom = 46, 14, 10, 30
    plot_w, plot_h = width - left - right, 170
    height = top + plot_h + bottom
    lo, hi = data_range(groups, metric, pad=0.04)
    bin_w = (hi - lo) / bins

    def x(v):
        return left + (v - lo) / (hi - lo) * plot_w

    def y(density):
        return top + plot_h * (1 - density / ymax)

    # Densities per group; groups without values are skipped.
    hists = {}
    max_density = 0.0
    for group in groups:
        vals = [d[metric["key"]] for d in group["docs"] if math.isfinite(d[metric["key"]])]
        if not vals:
            continue
        counts = [0] * bins
        for v in vals:
            idx = min(int((v - lo) / bin_w), bins - 1)
            counts[idx] += 1
        densities = [c / (len(vals) * bin_w) for c in counts]
        hists[group["label"]] = (densities, group["color"], len(vals))
        max_density = max(max_density, max(densities, default=0.0))
    ymax = max_density or 1.0

    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="{width}" role="img" '
        f'aria-label="{html.escape(metric["label"])} distributions">'
    ]
    for tick in nice_ticks(lo, hi):
        tx = round(x(tick), 1)
        parts.append(
            f'<line x1="{tx}" y1="{top}" x2="{tx}" y2="{top + plot_h}" stroke="#e2e8f0"/>'
        )
        parts.append(
            f'<text x="{tx}" y="{height - 10}" text-anchor="middle" {_SVG_TEXT} '
            f'font-size="10.5" fill="#94a3b8">{fmt_metric(metric, tick)}</text>'
        )

    for label, (densities, color, _) in hists.items():
        points = [f"{round(x(lo), 1)},{round(y(0), 1)}"]
        for i, density in enumerate(densities):
            x0, x1 = x(lo + i * bin_w), x(lo + (i + 1) * bin_w)
            points.append(f"{round(x0, 1)},{round(y(density), 1)}")
            points.append(f"{round(x1, 1)},{round(y(density), 1)}")
        points.append(f"{round(x(hi), 1)},{round(y(0), 1)}")
        d_attr = "M" + " L".join(points) + " Z"
        parts.append(
            f'<path d="{d_attr}" data-group="{html.escape(label)}" '
            f'fill="{color}" fill-opacity="0.14" '
            f'stroke="{color}" stroke-width="1.8" opacity="0.9">'
            f'<title>{html.escape(label)}</title></path>'
        )
    parts.append("</svg>")
    return "".join(parts)


# --------------------------------------------------------------------------
# HTML assembly
# --------------------------------------------------------------------------

_CSS = """
:root { --ink:#1e293b; --muted:#64748b; --line:#e2e8f0; }
* { box-sizing: border-box; }
body { margin:0; font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
       color:var(--ink); background:#f1f5f9; line-height:1.5; }
.wrap { max-width: 1180px; margin:0 auto; padding: 24px 16px 48px; }
h1 { margin:0 0 4px; font-size:26px; letter-spacing:-0.02em; }
.sub { color:var(--muted); margin:0 0 12px; font-size:14.5px; }
.facts { color:var(--muted); font-size:13px; margin:0 0 12px; }
.legend { display:flex; flex-wrap:wrap; gap:6px 18px; font-size:13px; margin:0 0 6px; }
.legend span.sw { display:inline-block; width:12px; height:12px; border-radius:3px;
                  margin-right:6px; vertical-align:-1px; }
.card { background:#fff; border:1px solid var(--line); border-radius:12px;
        padding:18px 20px 14px; margin:18px 0; box-shadow:0 1px 2px rgba(15,23,42,.05); }
.card h2 { margin:0 0 10px; font-size:18px; }
.card .note { color:var(--muted); font-size:12.5px; margin:2px 0 10px; }
.metric { margin-top:14px; }
.metric h3 { margin:8px 0 2px; font-size:15px; }
.metric p.desc { margin:0 0 10px; color:var(--muted); font-size:13px; }
.charts { display:flex; flex-wrap:wrap; gap:26px; align-items:flex-start; }
.fig { flex:1 1 380px; min-width:330px; }
.fig .fig-title { font-size:12px; color:var(--muted); margin:0 0 6px; }
svg { display:block; max-width:100%; height:auto; }
svg text { font-family: system-ui, sans-serif; }
table { border-collapse:collapse; width:100%; font-size:13.5px; }
th, td { padding:7px 10px; text-align:right; border-bottom:1px solid var(--line);
         white-space:nowrap; }
th:first-child, td:first-child { text-align:left; }
thead th { color:var(--muted); font-weight:600; font-size:12.5px;
           border-bottom:2px solid var(--line); }
tbody tr.human td { background:#f8fafc; }
tbody td:first-child { font-weight:600; }
footer { color:var(--muted); font-size:12.5px; margin-top:26px; }
footer code { background:#e2e8f0; padding:1px 5px; border-radius:4px; }
.kw-picker { display:flex; flex-wrap:wrap; align-items:center; gap:10px;
             margin:4px 0 6px; font-size:13.5px; }
.kw-picker select { font:inherit; padding:4px 8px; border:1px solid var(--line);
                    border-radius:6px; background:#fff; color:var(--ink); }
.kw-meta { color:var(--muted); font-size:12.5px; }
.kw-cols { display:flex; flex-wrap:wrap; gap:26px; align-items:flex-start; }
.kw-cols > div { flex:1 1 380px; min-width:330px; }
.kw-list { list-style:none; margin:0; padding:0; font-size:13px; }
.kw-list li { position:relative; padding:3px 8px; display:flex;
              justify-content:space-between; align-items:baseline; }
.kw-list li:hover { background:#f1f5f9; }
.kw-bar { position:absolute; left:0; top:2px; bottom:2px; border-radius:4px;
          opacity:0.18; }
.kw-word { position:relative; font-family:ui-monospace, SFMono-Regular, Menlo, monospace; }
.kw-count { position:relative; color:var(--muted); font-size:12px; }
"""


def legend_html(groups):
    items = [
        f'<span><span class="sw" style="background:{group["color"]}"></span>'
        f'{html.escape(group["label"])} ({len(group["docs"])})</span>'
        for group in groups
    ]
    return f'<div class="legend">{"".join(items)}</div>'


def summary_table(groups):
    header_cells = '<th>model</th><th>texts</th><th>docs</th>'
    for metric in METRICS:
        header_cells += f'<th>{html.escape(metric["table_header"])}</th>'
    for extra in TABLE_ONLY:
        header_cells += f'<th>{html.escape(extra["label"])}</th>'

    rows = []
    for group in groups:
        klass = ' class="human"' if group["text_source"] == "human" else ""
        cells = (
            f'<td>{html.escape(group["model"])}</td>'
            f'<td>{group["text_source"]}</td>'
            f'<td>{len(group["docs"])}</td>'
        )
        for metric in METRICS:
            agg = group["aggregate"][metric["json_metric"]][metric["value"]]
            cells += f'<td>{fmt_with_sd(metric, agg)}</td>'
        for extra in TABLE_ONLY:
            agg = group["aggregate"][extra["json_metric"]][extra["value"]]
            cells += f'<td>{fmt_with_sd(extra, agg)}</td>'
        rows.append(f'<tr{klass}>{cells}</tr>')

    return (
        '<table><thead><tr>' + header_cells + '</tr></thead><tbody>'
        + "".join(rows) + '</tbody></table>'
    )


def metric_sections(groups):
    sections = []
    for metric in METRICS:
        mean_fig = point_range_chart(groups, metric)
        hist_fig = histogram_chart(groups, metric)
        sections.append(
            f'<div class="metric"><h3>{html.escape(metric["label"])}</h3>'
            f'<p class="desc">{html.escape(metric["desc"])}</p>'
            f'<div class="charts">'
            f'<div class="fig"><p class="fig-title">Group means ± sd (per-document values)</p>'
            f'{mean_fig}</div>'
            f'<div class="fig"><p class="fig-title">Distribution of per-document values</p>'
            f'{hist_fig}</div>'
            f'</div></div>'
        )
    return "".join(sections)


_HTML_HEAD = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>stylebench — LLM writing style report</title>
<style>""" + _CSS + """</style>
</head>
<body>
<div class="wrap">
<header>
<h1>stylebench</h1>
<p class="sub">Comparing the writing style of LLMs with quantitative style metrics.</p>
"""

_HTML_MIDDLE = """<section class="card">
<h2>Summary</h2>
<p class="note">Aggregates over documents (mean ± stdev). The human row is one
reference group: all unique human stories, pooled across the models'
baselines (deduplicated by story id).</p>
"""

_HTML_AFTER_TABLE = """</section>
<section class="card">
<h2>Metrics</h2>
"""

_HTML_FOOT = """
<footer>
<p>Generated {generated}. Data: per-document results from
<code>results_lexical_richness.json</code>, <code>results_readability.json</code>,
and <code>results_syntactic_complexity.json</code>{kw_extra}.</p>
<p>Regenerate with:</p>
<p><code>.venv/bin/python -m stylebench --metric lexical-richness --output results_lexical_richness.json</code><br>
<code>.venv/bin/python -m stylebench --metric readability --output results_readability.json</code><br>
<code>.venv/bin/python -m stylebench --metric syntactic-complexity --output results_syntactic_complexity.json</code><br>
<code>.venv/bin/python -m stylebench keywords --all-pairs --output results_keywords.json</code><br>
<code>.venv/bin/python scripts/generate_report.py</code></p>
</footer>
</div>
</body>
</html>
"""


def load_keywords():
    if not KEYWORDS_RESULTS.exists():
        return None
    return json.loads(KEYWORDS_RESULTS.read_text(encoding="utf-8"))


def _compact_row(entry: dict) -> dict:
    return {
        "w": entry["word"],
        "ca": entry["count_a"],
        "cb": entry["count_b"],
        "fa": round(entry["freq_a"], 6),
        "fb": round(entry["freq_b"], 6),
        "lo": round(entry["log_odds"], 3),
    }


_KW_JS = """
(function () {
  var dataEl = document.getElementById("kw-data");
  if (!dataEl) return;
  var data = JSON.parse(dataEl.textContent);
  var selA = document.getElementById("kw-a");
  var selB = document.getElementById("kw-b");
  var meta = document.getElementById("kw-meta");
  var titleA = document.getElementById("kw-title-a");
  var titleB = document.getElementById("kw-title-b");
  var listA = document.getElementById("kw-list-a");
  var listB = document.getElementById("kw-list-b");

  var byName = {};
  data.groups.forEach(function (g) {
    byName[g.name] = g;
    selA.add(new Option(g.name, g.name));
    selB.add(new Option(g.name, g.name));
  });
  if (data.groups.length > 1) {
    selA.value = data.groups[1].name;
    selB.value = data.groups[0].name;
  }

  function findContrast(a, b) {
    for (var i = 0; i < data.contrasts.length; i++) {
      var c = data.contrasts[i];
      if (c.a === a && c.b === b) return { c: c, swapped: false };
      if (c.a === b && c.b === a) return { c: c, swapped: true };
    }
    return null;
  }

  function fill(list, rows, freqKey, countKey, color) {
    list.textContent = "";
    var max = 1e-12;
    rows.forEach(function (r) { if (r[freqKey] > max) max = r[freqKey]; });
    rows.forEach(function (r) {
      var li = document.createElement("li");
      var bar = document.createElement("span");
      bar.className = "kw-bar";
      bar.style.width = (100 * r[freqKey] / max).toFixed(1) + "%";
      bar.style.background = color;
      var word = document.createElement("span");
      word.className = "kw-word";
      word.textContent = r.w;
      var count = document.createElement("span");
      count.className = "kw-count";
      count.textContent = r[countKey] + "\\u00d7";
      li.title = "log-odds " + r.lo.toFixed(2) + " \\u00b7 " +
        (100 * r.fa).toFixed(2) + "% vs " + (100 * r.fb).toFixed(2) + "% of tokens";
      li.appendChild(bar);
      li.appendChild(word);
      li.appendChild(count);
      list.appendChild(li);
    });
  }

  function render() {
    var hit = findContrast(selA.value, selB.value);
    if (!hit) {
      meta.textContent = "No contrast computed for this pair.";
      listA.textContent = "";
      listB.textContent = "";
      return;
    }
    var c = hit.c;
    var swapped = hit.swapped;
    var rowsA = swapped ? c.rows_b : c.rows_a;
    var rowsB = swapped ? c.rows_a : c.rows_b;
    var freqA = swapped ? "fb" : "fa";
    var countA = swapped ? "cb" : "ca";
    var freqB = swapped ? "fa" : "fb";
    var countB = swapped ? "ca" : "cb";
    titleA.textContent = "Words characteristic of " + selA.value +
      " (" + (swapped ? c.n_b : c.n_a) + " texts)";
    titleB.textContent = "Words characteristic of " + selB.value +
      " (" + (swapped ? c.n_a : c.n_b) + " texts)";
    fill(listA, rowsA, freqA, countA, byName[selA.value].color);
    fill(listB, rowsB, freqB, countB, byName[selB.value].color);
    meta.textContent = c.n_a + " texts vs " + c.n_b + " texts";
  }

  var prevA = selA.value;
  var prevB = selB.value;
  selA.addEventListener("change", function () {
    if (selA.value === selB.value) selB.value = prevA;
    prevA = selA.value;
    prevB = selB.value;
    render();
  });
  selB.addEventListener("change", function () {
    if (selB.value === selA.value) selA.value = prevB;
    prevA = selA.value;
    prevB = selB.value;
    render();
  });
  render();
})();
"""


def keywords_card(kw_results: dict, groups: list[dict]) -> str:
    """The interactive keyword explorer: pick a pair, see its contrasts."""
    payload = {
        "groups": [{"name": g["label"], "color": g["color"]} for g in groups],
        "contrasts": [
            {
                "a": c["group_a"],
                "b": c["group_b"],
                "n_a": c["n_texts_a"],
                "n_b": c["n_texts_b"],
                "rows_a": [_compact_row(r) for r in c["characteristic_a"]],
                "rows_b": [_compact_row(r) for r in c["characteristic_b"]],
            }
            for c in kw_results["contrasts"]
        ],
    }
    embedded = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    return (
        "</section>\n"
        '<section class="card" id="keywords-card">\n'
        "<h2>Keywords</h2>\n"
        '<p class="note">Words most characteristic of each side of a pairwise '
        "contrast, ranked by log-odds (add-0.1 smoothing, at least 5 combined "
        "occurrences, prompts excluded). Pick a pair — \u201chuman\u201d is the "
        "model's own baseline (same prompts).</p>\n"
        '<div class="kw-picker">\n'
        '<label>A <select id="kw-a"></select></label>\n'
        "<span>vs</span>\n"
        '<label>B <select id="kw-b"></select></label>\n'
        '<span class="kw-meta" id="kw-meta"></span>\n'
        "</div>\n"
        '<div class="kw-cols">\n'
        '<div><p class="fig-title" id="kw-title-a"></p>'
        '<ol class="kw-list" id="kw-list-a"></ol></div>\n'
        '<div><p class="fig-title" id="kw-title-b"></p>'
        '<ol class="kw-list" id="kw-list-b"></ol></div>\n'
        "</div>\n"
        f'<script type="application/json" id="kw-data">{embedded}</script>\n'
        "<script>" + _KW_JS + "</script>\n"
        "</section>"
    )


def main():
    groups = load_groups()
    n_docs = sum(len(g["docs"]) for g in groups)
    facts = (
        f'Corpus: <code>writingprompts/</code> — {n_docs:,} texts · '
        f'one human reference (unique stories) vs. model-generated stories · '
        f'metrics: {", ".join(m["label"] for m in METRICS)}.'
    )

    kw_results = load_keywords()
    kw_extra = ", keyword contrasts from <code>results_keywords.json</code>" if kw_results else ""
    body = metric_sections(groups)
    if kw_results:
        body += keywords_card(kw_results, groups)
    else:
        body += "</section>"

    page = (
        _HTML_HEAD
        + facts
        + legend_html(groups)
        + _HTML_MIDDLE
        + summary_table(groups)
        + _HTML_AFTER_TABLE
        + body
        + _HTML_FOOT.format(
            generated=datetime.now().strftime("%Y-%m-%d %H:%M"),
            kw_extra=kw_extra,
        )
    )
    OUTPUT.write_text(page, encoding="utf-8")
    print(f"Wrote {OUTPUT} ({OUTPUT.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
