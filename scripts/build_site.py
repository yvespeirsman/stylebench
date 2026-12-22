#!/usr/bin/env python3
"""Build the stylebench website (eqbench/arena-style leaderboard).

Reads the per-document results files plus the all-pairs keyword contrasts
and writes a self-contained single-page app to `site/index.html`: a sidebar
with the genre (currently "stories") and tabs for the overview (a radar
profile of all metrics against the human reference), vocabulary, syntax,
readability, and keywords. Charts are inline SVG; the only JavaScript is
tab switching, the radar's group toggles, and the interactive keyword
pair picker.

Reuses the data merging and chart code from scripts/generate_report.py.
"""

import html
import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_report as report  # noqa: E402
import judge_report  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "site" / "index.html"

esc = html.escape
fmt_metric = report.fmt_metric
fmt_with_sd = report.fmt_with_sd

# Site metric configs: how each metric card is presented in the leaderboard.
# sort: "desc" ranks the highest scores first (all cards), "asc" the lowest.
# "higher_is" says what higher values mean ("simpler" marks metrics whose
# higher values mean simpler text — everything else reads as harder/more
# complex); the Overview radar flips a metric when that points against its
# spoke's outward direction.
SITE_METRICS = {
    "zipf": {
        "key": "zipf",
        "json_metric": "mean-word-frequency", "value": "mean_zipf_frequency",
        "label": "Mean word frequency",
        "desc": "How common the words are. Lower means rarer, fancier vocabulary.",
        "fmt": "{:.2f}", "sort": "desc", "higher_is": "simpler",
    },
    "wlen": {
        "key": "wlen",
        "json_metric": "mean-word-length", "value": "mean_word_length",
        "label": "Mean word length",
        "desc": "Average word length. Longer words often feel more formal.",
        "fmt": "{:.2f}", "sort": "desc",
    },
    "mattr": {
        "key": "mattr",
        "json_metric": "mattr", "value": "mattr",
        "label": "Lexical diversity (MATTR)",
        "desc": "How varied the vocabulary is, from 0 to 1.",
        "fmt": "{:.3f}", "sort": "desc",
    },
    "sentlen": {
        "key": "sentlen",
        "json_metric": "mean-sentence-length", "value": "mean_sentence_length",
        "label": "Mean sentence length",
        "desc": "Average words per sentence.",
        "fmt": "{:.1f}", "sort": "desc",
    },
    "passive": {
        "key": "passive",
        "json_metric": "passive-voice", "value": "passive_clause_rate",
        "label": "Passive voice",
        "desc": "How often the passive voice is used.",
        "fmt": "{:.1%}", "sort": "desc",
    },
    "subord": {
        "key": "subord",
        "json_metric": "clause-relations", "value": "subordination_ratio",
        "label": "Subordination ratio",
        "desc": "How often sentences contain nested clauses.",
        "fmt": "{:.1%}", "sort": "desc",
    },
    "coord": {
        "key": "coord",
        "json_metric": "clause-relations", "value": "coordination_ratio",
        "label": "Coordination ratio",
        "desc": "How often clauses are joined with 'and'.",
        "fmt": "{:.1%}", "sort": "desc",
    },
    "flesch": {
        "key": "flesch",
        "json_metric": "readability", "value": "flesch_reading_ease",
        "label": "Flesch Reading Ease",
        "desc": "How easy the text is to read. Plain English scores about 60 to 70.",
        "fmt": "{:.1f}", "sort": "desc", "higher_is": "simpler",
    },
    "fog": {
        "key": "fog",
        "json_metric": "readability", "value": "gunning_fog",
        "label": "Gunning Fog index",
        "desc": "The US school grade needed to read the text.",
        "fmt": "{:.1f}", "sort": "desc",
    },
    "smog": {
        "key": "smog",
        "json_metric": "readability", "value": "smog_index",
        "label": "SMOG index",
        "desc": "The school grade needed to read the text, judged from long words.",
        "fmt": "{:.1f}", "sort": "desc",
    },
    "ari": {
        "key": "ari",
        "json_metric": "readability", "value": "automated_readability_index",
        "label": "Automated Readability Index",
        "desc": "The school grade needed to read the text, judged from word and sentence length.",
        "fmt": "{:.1f}", "sort": "desc",
    },
}

TABS = [
    ("overview", "Overview", None),
    ("vocabulary", "Vocabulary", ["zipf", "wlen", "mattr"]),
    ("syntax", "Syntax", ["sentlen", "passive", "subord", "coord"]),
    ("readability", "Readability", ["flesch", "fog", "smog", "ari"]),
]

# Overview radar: one axis per tab, standardized against the human
# reference (z-scores over the human per-story values). Each family states
# its outward direction: further out = more difficult vocabulary and more
# complex syntax, but MORE readable text. A metric is flipped when its
# "higher" direction points against the spoke's outward direction, so
# frequency counts as rarity, Flesch ease counts outwards on readability,
# and the Fog/SMOG/ARI grade levels are inverted there.
RADAR_FAMILIES = [
    ("Vocabulary difficulty", ["zipf", "wlen", "mattr"], "harder"),
    ("Syntactic complexity", ["sentlen", "passive", "subord", "coord"], "harder"),
    ("Readability", ["flesch", "fog", "smog", "ari"], "simpler"),
]
_RADAR_CLIP = 2.0  # standard deviations mapped to the chart's edge
# Tooltip component labels; signs follow the spoke's direction, not the
# raw metric.
_RADAR_SHORT = {
    "zipf": "rarity", "wlen": "len", "mattr": "MATTR",
    "sentlen": "sent", "passive": "pass", "subord": "sub",
    "coord": "coord", "flesch": "Flesch", "fog": "Fog", "smog": "SMOG",
    "ari": "ARI",
}
# How to phrase each spoke's direction in tooltips (positive side first).
_RADAR_DIRECTIONS = {
    "Vocabulary difficulty": ("more difficult", "easier"),
    "Syntactic complexity": ("more complex", "simpler"),
    "Readability": ("more readable", "less readable"),
}


def bar_width(values, value: float) -> float:
    lo, hi = min(values), max(values)
    if hi - lo < 1e-12:
        return 100.0
    return max(2.0, (value - lo) / (hi - lo) * 100)


def leaderboard_html(groups, m) -> str:
    entries = []
    for group in groups:
        agg = group["aggregate"][m["json_metric"]][m["value"]]
        if not math.isfinite(agg["mean"]):
            continue
        entries.append((group, agg))
    entries.sort(key=lambda e: e[1]["mean"], reverse=m["sort"] == "desc")

    shown = [agg["mean"] for _, agg in entries]
    rows = []
    for i, (group, agg) in enumerate(entries, 1):
        rank_class = f" r{i}" if i <= 3 else ""
        color = group["color"]
        row_class = " lb-human" if group["text_source"] == "human" else ""
        rows.append(
            f'<div class="lb-row{row_class}" title="median {fmt_metric(m, agg["median"])}">'
            f'<span class="lb-rank"><span class="rank-chip{rank_class}">{i}</span></span>'
            f'<span class="lb-name"><i class="dot" style="background:{color}"></i>'
            f'{esc(group["label"])}</span>'
            f'<span class="lb-barwrap"><span class="lb-bar" '
            f'style="width:{bar_width(shown, agg["mean"]):.0f}%;background:{color}"></span></span>'
            f'<span class="lb-value">{fmt_with_sd(m, agg)}</span>'
            f"</div>"
        )
    return f'<div class="lb">{lb_head()}<div class="lb-rows">{"".join(rows)}</div></div>'


def lb_head():
    return (
        '<div class="lb-head"><span></span><span>model</span>'
        "<span></span><span>score</span></div>"
    )


def hist_toggles(groups, m) -> str:
    """Checkboxes selecting whose per-document values the histogram shows.

    The human reference is ticked by default; models can be ticked to
    overlay their distributions.
    """
    items = []
    for group in groups:
        agg = group["aggregate"][m["json_metric"]][m["value"]]
        if not math.isfinite(agg["mean"]):
            continue
        checked = " checked" if group["text_source"] == "human" else ""
        items.append(
            f'<label><input type="checkbox"{checked} '
            f'data-hist="{esc(group["label"])}">'
            f'<i class="dot" style="background:{group["color"]}"></i>'
            f'{esc(group["label"])}</label>'
        )
    return f'<div class="hist-toggles">{"".join(items)}</div>'


def metric_card(groups, m) -> str:
    histogram = report.histogram_chart(groups, m)
    return (
        '<div class="card metric-card">'
        f"<h3>{esc(m['label'])}</h3>"
        f'<p class="desc">{esc(m["desc"])}</p>'
        '<div class="metric-grid">'
        f"<div>{leaderboard_html(groups, m)}</div>"
        "<div>"
        '<p class="fig-title">Per-story distribution. Tick groups to overlay.</p>'
        f"{hist_toggles(groups, m)}"
        f'<div class="hist-wrap">{histogram}</div>'
        "</div>"
        "</div>"
        "</div>"
    )


def radar_card(groups) -> str:
    """The Overview tab's radar: one axis per tab.

    A group's radius on an axis is that tab's overall score — the mean of
    the tab's metrics, each standardized against the human reference and
    oriented to the spoke's direction (more difficult vocabulary, more
    complex syntax, more readable text). Per axis, one ring is one
    standard deviation of the human per-story composite, so "one ring
    out" means one human spread further from the human mean. Checkboxes
    show or hide groups, like the histograms.
    """
    human = next(g for g in groups if g["text_source"] == "human")
    cx, cy, r_max = 280.0, 220.0, 158.0
    n = len(RADAR_FAMILIES)
    step = 2 * math.pi / n

    def radius(z: float) -> float:
        z = max(-_RADAR_CLIP, min(_RADAR_CLIP, z))
        return (z + _RADAR_CLIP) / (2 * _RADAR_CLIP) * r_max

    def vertex(i: int, z: float) -> tuple[float, float]:
        ang = -math.pi / 2 + i * step
        r = radius(z)
        return cx + r * math.cos(ang), cy + r * math.sin(ang)

    # Human reference mean/stdev per metric; per tab, the human per-story
    # spread of the standardized composite (the ring unit of that axis).
    refs = {
        key: human["aggregate"][SITE_METRICS[key]["json_metric"]][
            SITE_METRICS[key]["value"]
        ]
        for _, keys, _ in RADAR_FAMILIES
        for key in keys
    }

    def oriented(key: str, z: float, outward: str) -> float:
        """Sign a z-score so + points along the spoke's outward direction."""
        if (SITE_METRICS[key].get("higher_is") or "harder") != outward:
            return -z
        return z

    sigmas = []
    for _, keys, outward in RADAR_FAMILIES:
        comps = []
        for doc in human["docs"]:
            zs = []
            for key in keys:
                value = doc.get(key, math.nan)
                sd = refs[key]["stdev"]
                if math.isfinite(value) and sd:
                    z = (value - refs[key]["mean"]) / sd
                    zs.append(oriented(key, z, outward))
            if zs:
                comps.append(statistics.fmean(zs))
        sigmas.append(statistics.stdev(comps) if len(comps) > 1 else 1.0)

    def composite(group, keys, outward, sigma: float) -> tuple[float, str]:
        """Overall spoke score in human composite SDs + breakdown."""
        zs = []
        parts = []
        for key in keys:
            m = SITE_METRICS[key]
            agg = group["aggregate"][m["json_metric"]][m["value"]]
            sd = refs[key]["stdev"]
            if math.isfinite(agg["mean"]) and sd:
                z = (agg["mean"] - refs[key]["mean"]) / sd
                z = oriented(key, z, outward)
                zs.append(z)
                parts.append(f"{_RADAR_SHORT[key]} {z:+.1f}")
        mean_z = statistics.fmean(zs) / sigma if zs else 0.0
        return mean_z, ", ".join(parts)

    # Web grid: triangle rings at -1, 0, +1, +2 sigma (the -2 sigma ring is
    # the centre point) plus one spoke per tab.
    rings = []
    for z in (-1, 0, 1, 2):
        pts = " ".join(
            f"{x:.1f},{y:.1f}" for x, y in (vertex(i, z) for i in range(n))
        )
        rings.append(f'<polygon points="{pts}"/>')
    spokes = []
    for i in range(n):
        x2, y2 = vertex(i, _RADAR_CLIP)
        spokes.append(
            f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{x2:.1f}" y2="{y2:.1f}"/>'
        )

    def axis_label(i: int, text: str) -> str:
        ang = -math.pi / 2 + i * step
        x, y = cx + (r_max + 20) * math.cos(ang), cy + (r_max + 20) * math.sin(ang)
        cos_a, sin_a = math.cos(ang), math.sin(ang)
        anchor = "middle" if abs(cos_a) < 0.35 else ("start" if cos_a > 0 else "end")
        dy = 0 if sin_a < -0.85 else 12
        return (
            f'<text x="{x:.1f}" y="{y + dy:.1f}" text-anchor="{anchor}" '
            f'class="radar-axis">{esc(text)}</text>'
        )

    ring_labels = []
    for z, text in ((-1, "−1σ"), (0, "human"), (1, "+1σ"), (2, "+2σ")):
        y = cy - radius(z) + 4
        # Left of the vertical spoke, clear of its vertices and data lines.
        ring_labels.append(
            f'<text x="{cx - 12:.1f}" y="{y:.1f}" text-anchor="end" '
            f'class="radar-ring">{text}</text>'
        )

    def series(group, scores) -> str:
        color = group["color"]
        pts = " ".join(
            f"{x:.1f},{y:.1f}"
            for x, y in (vertex(i, z) for i, (z, _) in enumerate(scores))
        )
        if group is human:
            # The human reference sits on the 0σ triangle by construction; a
            # solid, darker triangle over the light grid reads as the
            # human's profile.
            polygon = (
                f'<polygon points="{pts}" fill="none" stroke="#475569" '
                f'stroke-width="2">'
                f'<title>{esc(group["label"])}</title></polygon>'
            )
        else:
            polygon = (
                f'<polygon points="{pts}" fill="{color}" fill-opacity="0.10" '
                f'stroke="{color}" stroke-width="1.75">'
                f'<title>{esc(group["label"])}</title></polygon>'
            )
        dots = []
        for i, ((z, breakdown), (fam, _, _)) in enumerate(
            zip(scores, RADAR_FAMILIES)
        ):
            x, y = vertex(i, z)
            pos, neg = _RADAR_DIRECTIONS[fam]
            if abs(z) <= 0.005:
                rel = "human mean"
            else:
                rel = pos if z > 0 else neg
            versus = "" if group is human else " vs human"
            tip = f'{group["label"]}: {fam} {z:+.2f}σ, {rel}{versus} ({breakdown})'
            dots.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.6" fill="{color}"/>')
            dots.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="9" fill="transparent">'
                f"<title>{esc(tip)}</title></circle>"
            )
        return (
            f'<g data-radar-group="{esc(group["label"])}">{polygon}'
            f'{"".join(dots)}</g>'
        )

    rendered = []
    for group in groups:
        scores = [
            composite(group, keys, outward, sigma)
            for (_, keys, outward), sigma in zip(RADAR_FAMILIES, sigmas)
        ]
        rendered.append(series(group, scores))

    toggles = []
    for group in groups:
        toggles.append(
            f'<label><input type="checkbox" checked data-radar="{esc(group["label"])}">'
            f'<i class="dot" style="background:{group["color"]}"></i>'
            f'{esc(group["label"])}</label>'
        )

    axis_labels = "".join(
        axis_label(i, fam) for i, (fam, _, _) in enumerate(RADAR_FAMILIES)
    )
    return (
        '<div class="card radar-card">'
        "<h3>Style profile</h3>"
        f'<div class="hist-toggles">{"".join(toggles)}</div>'
        f'<div class="radar-wrap"><svg viewBox="0 0 560 430" width="560" '
        f'role="img" aria-label="Radar chart of vocabulary difficulty, '
        f'syntactic complexity, and readability relative to the human '
        f'reference">'
        f'<g class="radar-grid">{"".join(rings)}{"".join(spokes)}</g>'
        f'{"".join(ring_labels)}{axis_labels}'
        f'{"".join(rendered)}'
        f"</svg></div></div>"
    )


def extras_table(groups) -> str:
    """Small table for the values that do not get their own leaderboard."""
    extras = [
        ("average word frequency (raw)", "mean-word-frequency", "mean_frequency", lambda v: f"{v:.2e}"),
        ("words not in the list", "mean-word-frequency", "oov_rate", lambda v: f"{v * 100:.1f}%"),
    ]
    head = "".join(
        f"<th>{esc(label)}</th>" for label, _, _, _ in extras
    )
    rows = []
    for group in groups:
        cells = f"<td>{esc(group['label'])}</td>"
        for _, json_metric, value, fmt in extras:
            agg = group["aggregate"][json_metric][value]
            if math.isfinite(agg["mean"]):
                sd = agg["stdev"]
                text = fmt(agg["mean"]) + (f" ± {fmt(sd)}" if sd is not None else "")
            else:
                text = "n/a"
            cells += f"<td>{text}</td>"
        klass = ' class="lb-ref"' if group["text_source"] == "human" else ""
        rows.append(f"<tr{klass}>{cells}</tr>")
    return (
        '<div class="card"><h3>Other vocabulary measures</h3>'
        '<p class="desc">How often the average word appears in English, and the share of '
        "words missing from the list.</p>"
        f'<table><thead><tr><th>group</th>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table>'
        "</div>"
    )


def keywords_panel(kw_results, groups) -> str:
    """The interactive pair picker (same data format as the report card)."""
    payload = {
        "groups": [{"name": g["label"], "color": g["color"]} for g in groups],
        "contrasts": [
            {
                "a": c["group_a"],
                "b": c["group_b"],
                "n_a": c["n_texts_a"],
                "n_b": c["n_texts_b"],
                "rows_a": [report._compact_row(r) for r in c["characteristic_a"]],
                "rows_b": [report._compact_row(r) for r in c["characteristic_b"]],
            }
            for c in kw_results["contrasts"]
        ],
    }
    embedded = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    return (
        '<div class="card">'
        "<h3>Keywords</h3>"
        '<p class="note">The words that stand out most on each side of a '
        'comparison. Pick a pair. \u201cHuman\u201d is the model\u2019s own '
        "baseline: the same prompts.</p>"
        '<div class="kw-picker">'
        '<label>A <select id="kw-a"></select></label>'
        "<span>vs</span>"
        '<label>B <select id="kw-b"></select></label>'
        '<span class="kw-meta" id="kw-meta"></span>'
        "</div>"
        '<div class="kw-cols">'
        '<div><p class="fig-title" id="kw-title-a"></p><ol class="kw-list" id="kw-list-a"></ol></div>'
        '<div><p class="fig-title" id="kw-title-b"></p><ol class="kw-list" id="kw-list-b"></ol></div>'
        "</div>"
        f'<script type="application/json" id="kw-data">{embedded}</script>'
        "<script>" + report._KW_JS + "</script>"
        "</div>"
    )


_CSS = """
:root { --bg:#f1f5f9; --ink:#0f172a; --muted:#64748b; --line:#e2e8f0;
        --accent:#d97706; --side:#0f172a; }
* { box-sizing:border-box; }
body { margin:0; font-family:system-ui,-apple-system,"Segoe UI",sans-serif;
       background:var(--bg); color:var(--ink); line-height:1.5; }
.app { display:flex; min-height:100vh; }
.sidebar { width:232px; flex:0 0 232px; background:var(--side); color:#e2e8f0;
           padding:24px 16px; display:flex; flex-direction:column; gap:22px;
           position:sticky; top:0; height:100vh; }
.brand { font-size:21px; font-weight:700; letter-spacing:-0.02em; }
.brand .accent { color:#f59e0b; }
.brand-sub { font-size:11.5px; color:#94a3b8; margin-top:2px; }
.side-label { font-size:10.5px; text-transform:uppercase; letter-spacing:0.09em;
              color:#64748b; margin-bottom:8px; }
.genre { display:flex; align-items:center; gap:9px; width:100%; text-align:left;
         padding:9px 12px; border-radius:8px; color:#e2e8f0; font:inherit;
         background:rgba(255,255,255,0.07); border:1px solid rgba(255,255,255,0.10);
         cursor:default; }
.genre .dot { background:#f59e0b; }
.side-facts { font-size:12px; color:#94a3b8; padding:0 2px 6px; }
.side-note { margin-top:auto; }
.content { flex:1; padding:30px 38px 60px; }
.content-inner { max-width:1080px; margin:0 auto; }
.page-head h1 { margin:0; font-size:30px; letter-spacing:-0.02em; }
.page-head .sub { color:var(--muted); margin:4px 0 0; font-size:14.5px; }
.tabs { display:flex; gap:6px; border-bottom:1px solid var(--line); margin:22px 0 24px; }
.tab { padding:10px 16px; border:none; background:none; font:inherit;
       color:var(--muted); cursor:pointer; border-bottom:2px solid transparent; }
.tab:hover { color:var(--ink); }
.tab.active { color:var(--ink); font-weight:600; border-bottom-color:var(--accent); }
.tab-panel { display:none; }
.tab-panel.show { display:block; }
.card { background:#fff; border:1px solid var(--line); border-radius:12px;
        padding:18px 20px 14px; margin-bottom:20px;
        box-shadow:0 1px 2px rgba(15,23,42,.05); }
.card h3 { margin:0 0 2px; font-size:16px; }
.desc, .note { color:var(--muted); font-size:13px; margin:0 0 12px; }
.metric-grid { display:grid; grid-template-columns:1.15fr 1fr; gap:26px; align-items:start; }
@media (max-width:1000px) { .metric-grid { grid-template-columns:1fr; } }
.lb-head { display:grid; grid-template-columns:34px minmax(200px, max-content) 1fr 150px;
           gap:12px; font-size:11px; color:var(--muted); padding:0 0 4px; }
.lb-rows { display:flex; flex-direction:column; }
.lb-row { display:grid; grid-template-columns:34px minmax(200px, max-content) 1fr 150px;
          gap:12px; align-items:center; padding:6px 0; }
.lb-row.lb-human { background:#e7ecf3; border-radius:8px; padding:6px 6px;
                    margin:0 -6px; }
.lb-name { display:flex; align-items:center; min-width:0; white-space:nowrap; }
.lb-name .label-text { overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.dot { width:10px; height:10px; border-radius:50%; display:inline-block;
       margin-right:8px; flex:0 0 10px; }
.lb-barwrap { background:#f1f5f9; border-radius:999px; height:14px; overflow:hidden; }
.lb-bar { display:block; height:100%; border-radius:999px; }
.lb-value { font-variant-numeric:tabular-nums; font-size:13.5px; }
.hist-toggles { display:flex; flex-wrap:wrap; gap:4px 16px; margin:0 0 8px;
                font-size:12.5px; }
.hist-toggles label { display:inline-flex; align-items:center; cursor:pointer; }
.hist-toggles input { accent-color:#d97706; margin:0 5px 0 0; }
.rank-chip { display:inline-flex; align-items:center; justify-content:center;
             width:22px; height:22px; border-radius:6px; background:#f1f5f9;
             font-size:12px; font-weight:600; color:var(--muted); }
.rank-chip.r1 { background:#fef3c7; color:#92400e; }
.rank-chip.r2 { background:#e2e8f0; color:#334155; }
.rank-chip.r3 { background:#fde8d7; color:#9a3412; }
table { border-collapse:collapse; width:100%; font-size:13.5px; }
th, td { padding:7px 10px; text-align:right; border-bottom:1px solid var(--line);
         white-space:nowrap; }
th:first-child, td:first-child { text-align:left; }
thead th { color:var(--muted); font-weight:600; font-size:12.5px;
           border-bottom:2px solid var(--line); }
tr.lb-ref td { background:#e7ecf3; }
tr.lb-ref td:first-child { font-weight:600; }
svg { display:block; max-width:100%; height:auto; }
svg text { font-family:system-ui, sans-serif; }
.fig-title { font-size:12px; color:var(--muted); margin:0 0 6px; }
.radar-wrap { margin:0 auto; max-width:620px; }
.radar-grid polygon, .radar-grid line { fill:none; stroke:#e2e8f0; stroke-width:1; }
.radar-wrap text { fill:#64748b; font-size:11px; }
.radar-wrap text.radar-axis { fill:#475569; font-size:12.5px; font-weight:600; }
.radar-wrap text.radar-ring { font-size:10px; fill:#64748b; font-weight:600;
                              paint-order:stroke; stroke:#fff; stroke-width:4px;
                              stroke-linejoin:round; }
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
.kw-word { position:relative;
           font-family:ui-monospace,SFMono-Regular,Menlo,monospace; }
.kw-count { position:relative; color:var(--muted); font-size:12px; }
@media (max-width:860px) {
  .app { flex-direction:column; }
  .sidebar { width:auto; height:auto; position:static; flex:none;
             flex-direction:row; flex-wrap:wrap; align-items:center; }
  .side-note { margin-top:0; }
  .content { padding:20px 16px 40px; }
  .lb-head, .lb-row { grid-template-columns:28px minmax(150px, max-content) 1fr 120px; }
}
"""

_TAB_JS = """
(function () {
  var tabs = document.querySelectorAll(".tab");
  tabs.forEach(function (btn) {
    btn.addEventListener("click", function () {
      tabs.forEach(function (b) { b.classList.toggle("active", b === btn); });
      document.querySelectorAll(".tab-panel").forEach(function (p) {
        p.classList.toggle("show", p.id === "panel-" + btn.dataset.tab);
      });
    });
  });

  document.querySelectorAll(".metric-card").forEach(function (card) {
    var svg = card.querySelector(".hist-wrap svg");
    var boxes = card.querySelectorAll("input[data-hist]");
    if (!svg || !boxes.length) return;
    function apply() {
      var active = {};
      boxes.forEach(function (b) { active[b.dataset.hist] = b.checked; });
      svg.querySelectorAll("path[data-group]").forEach(function (p) {
        p.style.display = active[p.dataset.group] ? "" : "none";
      });
    }
    boxes.forEach(function (b) { b.addEventListener("change", apply); });
    apply();
  });
})();
"""


_RADAR_JS = """
(function () {
  var card = document.querySelector(".radar-card");
  if (!card) return;
  var svg = card.querySelector("svg");
  var boxes = card.querySelectorAll("input[data-radar]");
  function apply() {
    var active = {};
    boxes.forEach(function (b) { active[b.dataset.radar] = b.checked; });
    svg.querySelectorAll("[data-radar-group]").forEach(function (el) {
      el.style.display = active[el.dataset.radarGroup] ? "" : "none";
    });
  }
  boxes.forEach(function (b) { b.addEventListener("change", apply); });
  apply();
})();
"""


# The Storytelling tab: one card per judged metric that has results.
_JUDGE_CARDS = [
    ("moralizing", "Moralizing",
     "An AI judge rated every story from 1 (no moral or lesson) to 5 "
     "(an explicit moral)."),
    ("show-vs-tell", "Show versus tell",
     "An AI judge rated every story from 1 (fully shown in scene and "
     "detail) to 5 (told in summary)."),
]


def storytelling_panel(judge_groups, site_groups) -> str:
    """The Storytelling tab: how the judged scores are distributed."""
    styles = {g["model"]: (g["label"], g["color"]) for g in site_groups}
    cards = []
    for key, title, desc in _JUDGE_CARDS:
        metric_groups = judge_groups.get(key) or []
        if not metric_groups:
            continue
        cards.append(
            '<div class="card">'
            f"<h3>{esc(title)}</h3>"
            f'<p class="desc">{desc}</p>'
            f"{judge_report.figure_svg(metric_groups, judge_report.METRICS[key], styles)}"
            "</div>"
        )
    if not cards:
        return '<div class="card"><p class="note">No judged results found yet.</p></div>'
    return "".join(cards)


def sidebar() -> str:
    return (
        f'<aside class="sidebar">'
        f'<div><div class="brand">style<span class="accent">bench</span></div>'
        f'<div class="brand-sub">LLM style map</div></div>'
        f'<div><div class="side-label">Genre</div>'
        f'<button class="genre" type="button">'
        f'<i class="dot"></i><span class="label-text">Stories</span></button></div>'
        f"</aside>"
    )


def build_page(groups, kw_results, judge_groups) -> str:
    tab_buttons = "".join(
        f'<button class="tab{" active" if i == 0 else ""}" data-tab="{tid}">{esc(label)}</button>'
        for i, (tid, label, _) in enumerate(TABS)
    )
    tab_buttons += '<button class="tab" data-tab="storytelling">Storytelling</button>'
    tab_buttons += '<button class="tab" data-tab="keywords">Keywords</button>'

    panels = []
    for i, (tid, label, metric_keys) in enumerate(TABS):
        if metric_keys is None:
            inner = radar_card(groups)
        else:
            inner = "".join(metric_card(groups, SITE_METRICS[key]) for key in metric_keys)
        panels.append(
            f'<section class="tab-panel{" show" if i == 0 else ""}" '
            f'id="panel-{tid}">{inner}</section>'
        )
    panels.append(
        f'<section class="tab-panel" id="panel-storytelling">'
        f"{storytelling_panel(judge_groups, groups)}</section>"
    )
    if kw_results:
        kw_panel = keywords_panel(kw_results, groups)
    else:
        kw_panel = (
            '<div class="card"><p class="note">No keyword contrasts found yet.</p></div>'
        )
    panels.append(
        f'<section class="tab-panel" id="panel-keywords">{kw_panel}</section>'
    )

    head = (
        '<header class="page-head">'
        "<h1>Stories</h1>"
        '<p class="sub">How LLMs write compared with humans on the same '
        "story prompts.</p>"
        f'<nav class="tabs">{tab_buttons}</nav>'
        "</header>"
    )

    return (
        "<!doctype html>\n"
        "<html lang='en'>\n<head>\n<meta charset='utf-8'>\n"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>\n"
        "<title>stylebench · Stories</title>\n"
        f"<style>{_CSS}</style>\n</head>\n<body>\n"
        f"<div class='app'>{sidebar()}"
        f"<main class='content'><div class='content-inner'>{head}"
        f"{''.join(panels)}</div></main></div>\n"
        f"<script>{_TAB_JS}</script>\n<script>{_RADAR_JS}</script>\n"
        "</body>\n</html>\n"
    )


def main():
    groups = report.load_groups()
    kw_results = report.load_keywords()
    judge_groups = {}
    for key in judge_report.METRICS:
        try:
            judge_groups[key] = judge_report.load_groups(key)
        except FileNotFoundError:
            judge_groups[key] = []
    OUTPUT.parent.mkdir(exist_ok=True)
    page = build_page(groups, kw_results, judge_groups)
    OUTPUT.write_text(page, encoding="utf-8")
    print(f"Wrote {OUTPUT} ({OUTPUT.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
