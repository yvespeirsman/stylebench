#!/usr/bin/env python3
"""The moralizing figure: how the 1-5 judge scores are distributed per group.

Reads the per-document results files written by `--metric moralizing`:

    results_moralizing.json                  the pooled human baseline
    results_moralizing_<model>.json          one model's generated stories

and renders them as one stacked-bar SVG (human baseline first, then the
models by mean, each bar's mean ticked). `scripts/build_site.py` embeds
the figure in the site's Morality tab; running this module writes a
standalone preview page with the same figure and nothing else.
"""

import glob
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HUMAN_FILE = ROOT / "results_moralizing.json"
MODEL_GLOB = "results_moralizing_*.json"
OUTPUT = ROOT / "moralizing_report.html"

SCORE_COLORS = {1: "#3f6d9e", 2: "#7fa8c9", 3: "#e8c35a", 4: "#d97b3f", 5: "#b3271e"}
SCORE_LABELS = {
    1: "no moralizing",
    2: "lesson in subtext",
    3: "somewhat moralizing",
    4: "clearly moralizing",
    5: "explicit moral",
}
LABEL_W, BAR_WIDTH, BAR_HEIGHT, ROW_H = 180, 680, 34, 48
INK, MUTED, HUMAN_ROW = "#0f172a", "#64748b", "#e7ecf3"


def load_scores(path):
    """Return (group_name, {story_id: score}) from one results file."""
    data = json.loads(Path(path).read_text())
    metric = data["metrics"][0]["name"]
    group = data["groups"][0]
    scores = {}
    for doc in group["documents"]:
        value = doc["values"][metric]["moralizing"]
        if value == value:  # NaN (unscored text) excluded
            scores[doc["story_id"]] = int(value)
    return group["group"], scores


def load_groups():
    """The moralizing groups: the human baseline plus every scored model."""
    groups = []
    name, scores = load_scores(HUMAN_FILE)
    groups.append({"group": name, "scores": scores, "human": True})
    for path in sorted(glob.glob(str(ROOT / MODEL_GLOB))):
        name, scores = load_scores(path)
        if name == "human":
            continue  # the baseline file matches MODEL_GLOB only in name
        groups.append({"group": name, "scores": scores, "human": False})
    return groups


def _legend(y):
    items = []
    x = 0
    for s in range(1, 6):
        label = f"{s} · {SCORE_LABELS[s]}"
        items.append(
            f'<rect x="{x}" y="{y}" width="13" height="13" fill="{SCORE_COLORS[s]}" rx="2"/>'
            f'<text x="{x + 18}" y="{y + 11}" font-size="11" fill="{MUTED}">{label}</text>'
        )
        x += 18 + len(label) * 5.6 + 26
    return "".join(items)


def figure_svg(groups, styles=None):
    """The stacked-bar figure as one inline SVG.

    `styles` optionally maps group name -> (display label, dot color), so
    the figure can reuse the site's group labels and colors; without it
    the raw group names are shown.
    """
    styles = styles or {}
    width = LABEL_W + BAR_WIDTH + 40
    ordered = sorted(
        groups,
        key=lambda g: (not g["human"], sum(g["scores"].values()) / len(g["scores"])),
    )
    top = 30  # legend height
    parts = [_legend(8)]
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
                f'fill="{SCORE_COLORS[s]}"/>'
            )
            if shares[s] >= 0.055:
                shade = "#fff" if s in (1, 4, 5) else "#1c2430"
                parts.append(
                    f'<text x="{x + w / 2:.1f}" y="{y + BAR_HEIGHT / 2 + 4}" '
                    f'font-size="11" text-anchor="middle" fill="{shade}">'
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
        f'aria-label="Share of stories at each moralizing judge score, per group">'
        f'{"".join(parts)}</svg>'
    )


def main():
    """Write a standalone preview page: the figure and nothing else."""
    svg = figure_svg(load_groups())
    OUTPUT.write_text(
        "<!DOCTYPE html>\n<html lang='en'>\n<head>\n<meta charset='utf-8'>\n"
        "<title>moralizing — preview</title>\n"
        "<style>body{margin:0;font-family:system-ui,sans-serif;background:#fff;}"
        ".card{max-width:960px;margin:24px auto;padding:24px;}</style>\n"
        "</head>\n<body>\n<div class='card'>" + svg + "</div>\n</body>\n</html>\n",
        encoding="utf-8",
    )
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
