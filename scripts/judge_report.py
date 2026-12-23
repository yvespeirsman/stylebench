#!/usr/bin/env python3
"""Figures for the LLM-judged metrics: score distributions per group.

Reads the per-document results files written by the judged metrics,
from the results/ directory at the repo root:

    results/results_moralizing*.jsonl     moralizing scores (human + models)
    results/results_show_vs_tell*.jsonl   show-versus-tell scores (human + models)

and renders each metric as one stacked-bar SVG (human baseline first,
then the models by mean, each bar's mean ticked). `scripts/build_site.py`
embeds the figures in the site's Storytelling tab; running this module
writes a standalone preview page with the same figures and nothing else.
"""

import glob
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from stylebench.results import read_documents  # noqa: E402

RESULTS_DIR = ROOT / "results"
OUTPUT = ROOT / "judge_report.html"

LABEL_W, BAR_WIDTH, BAR_HEIGHT, ROW_H = 180, 680, 34, 48
INK, MUTED, HUMAN_ROW = "#0f172a", "#64748b", "#e7ecf3"

METRICS = {
    "moralizing": {
        "patterns": ["results_moralizing*.jsonl"],  # inside RESULTS_DIR
        "value": "moralizing",
        "title": "Moralizing",
        "aria": "Share of stories at each moralizing judge score, per group",
        "colors": {1: "#3f6d9e", 2: "#7fa8c9", 3: "#e8c35a", 4: "#d97b3f", 5: "#b3271e"},
        "labels": {
            1: "no moralizing",
            2: "lesson in subtext",
            3: "somewhat moralizing",
            4: "clearly moralizing",
            5: "explicit moral",
        },
    },
    "show-vs-tell": {
        # The human baseline file uses the same _<model> suffix pattern
        # (results_show_vs_tell_human.jsonl), so one glob covers everything.
        "patterns": ["results_show_vs_tell*.jsonl"],  # inside RESULTS_DIR
        "value": "show_vs_tell",
        "title": "Show versus tell",
        "aria": "Share of stories at each show-versus-tell judge score, per group",
        "colors": {1: "#2e7d4f", 2: "#7cb98a", 3: "#d6d0c4", 4: "#c08a4e", 5: "#7a4526"},
        "labels": {
            1: "pure showing",
            2: "mostly showing",
            3: "balanced",
            4: "mostly telling",
            5: "pure telling",
        },
    },
}


def load_groups(metric_key: str) -> list[dict]:
    """The judged groups for one metric: the human baseline plus every model.

    The group named "human" becomes the baseline; every other group is a
    model. A story present in several files (or scored twice) is kept
    once, first score wins.
    """
    spec = METRICS[metric_key]
    groups: dict[str, dict] = {}
    for pattern in spec["patterns"]:
        for path in sorted(glob.glob(str(RESULTS_DIR / pattern))):
            for doc in read_documents(path):
                block = doc["values"].get(metric_key)
                if block is None or spec["value"] not in block:
                    continue  # a line from another metric appended to this file
                score = block[spec["value"]]
                if score != score:  # NaN (unscored text) excluded
                    continue
                name = doc["model"]
                group = groups.setdefault(
                    name, {"group": name, "scores": {}, "human": name == "human"}
                )
                group["scores"].setdefault(doc["story_id"], int(score))
    if not groups:
        raise FileNotFoundError(f"No results files match {spec['patterns']} yet")
    return list(groups.values())


def _text_shade(fill: str) -> str:
    """Dark ink on light fills, white on dark ones."""
    r, g, b = (int(fill[i:i + 2], 16) for i in (1, 3, 5))
    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    return "#1c2430" if luminance > 150 else "#fff"


def _legend(spec, y) -> str:
    colors, labels = spec["colors"], spec["labels"]
    items, x = [], 0
    for s in range(1, 6):
        label = f"{s} · {labels[s]}"
        items.append(
            f'<rect x="{x}" y="{y}" width="13" height="13" fill="{colors[s]}" rx="2"/>'
            f'<text x="{x + 18}" y="{y + 11}" font-size="11" fill="{MUTED}">{label}</text>'
        )
        x += 18 + len(label) * 5.6 + 26
    return "".join(items)


def figure_svg(groups, spec, styles=None):
    """One metric's stacked-bar figure as a single inline SVG.

    `styles` optionally maps group name -> (display label, dot color), so
    the figure can reuse the site's group labels and colors; without it
    the raw group names are shown.
    """
    styles = styles or {}
    colors, labels = spec["colors"], spec["labels"]
    width = LABEL_W + BAR_WIDTH + 40
    ordered = sorted(
        groups,
        key=lambda g: (not g["human"], sum(g["scores"].values()) / len(g["scores"])),
    )
    top = 30  # legend height
    parts = [_legend(spec, 8)]
    for row, g in enumerate(ordered):
        n = len(g["scores"])
        dist = Counter(g["scores"].values())
        shares = {s: dist.get(s, 0) / n for s in range(1, 6)}
        mean = sum(g["scores"].values()) / n
        y = top + row * ROW_H
        label, dot = styles.get(g["group"], (g["group"], MUTED))
        if g["human"]:
            parts.append(
                f'<rect x="0" y="{y - 7}" width="{width}" height="{ROW_H}" '
                f'fill="{HUMAN_ROW}" rx="8"/>'
            )
        weight = ' font-weight="600"' if g["human"] else ""
        parts.append(f'<circle cx="7" cy="{y + BAR_HEIGHT / 2}" r="5" fill="{dot}"/>')
        parts.append(
            f'<text x="18" y="{y + BAR_HEIGHT / 2 + 4}" font-size="13"{weight} '
            f'fill="{INK}">{label}</text>'
        )
        x = LABEL_W
        for s in range(1, 6):
            w = shares[s] * BAR_WIDTH
            if w <= 0:
                continue
            parts.append(
                f'<rect x="{x:.1f}" y="{y}" width="{w:.1f}" height="{BAR_HEIGHT}" '
                f'fill="{colors[s]}"/>'
            )
            if shares[s] >= 0.055:
                parts.append(
                    f'<text x="{x + w / 2:.1f}" y="{y + BAR_HEIGHT / 2 + 4}" '
                    f'font-size="11" text-anchor="middle" fill="{_text_shade(colors[s])}">'
                    f'{shares[s] * 100:.0f}%</text>'
                )
            x += w
        tick_x = LABEL_W + (mean - 1) / 4 * BAR_WIDTH
        parts.append(
            f'<line x1="{tick_x:.1f}" y1="{y - 5}" x2="{tick_x:.1f}" '
            f'y2="{y + BAR_HEIGHT + 5}" stroke="{INK}" stroke-width="2"/>'
            f'<text x="{tick_x + 6:.1f}" y="{y + BAR_HEIGHT + 5}" font-size="11" '
            f'font-weight="600" fill="{INK}">{mean:.2f}</text>'
        )
    height = top + len(ordered) * ROW_H + 6
    return (
        f'<svg viewBox="0 0 {width} {height}" width="{width}" role="img" '
        f'aria-label="{spec["aria"]}">'
        f'{"".join(parts)}</svg>'
    )


def main():
    """Write a standalone preview page: the figures and nothing else."""
    sections = []
    for key, spec in METRICS.items():
        try:
            groups = load_groups(key)
        except FileNotFoundError as exc:
            print(f"Skipping {key}: {exc}")
            continue
        sections.append(f"<h2>{spec['title']}</h2>" + figure_svg(groups, spec))
    body = "".join(sections) or "<p>No judged results found yet.</p>"
    OUTPUT.write_text(
        "<!DOCTYPE html>\n<html lang='en'>\n<head>\n<meta charset='utf-8'>\n"
        "<title>stylebench judged metrics: preview</title>\n"
        "<style>body{margin:0;font-family:system-ui,sans-serif;background:#fff;}"
        ".card{max-width:960px;margin:24px auto;padding:24px;}</style>\n"
        "</head>\n<body>\n<div class='card'>" + body + "</div>\n</body>\n</html>\n",
        encoding="utf-8",
    )
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
