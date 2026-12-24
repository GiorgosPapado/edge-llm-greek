"""Draw the README chart (docs/readme_chart.svg) from two committed result files. Standard library only.

    python tools/plot_readme_chart.py

Reads results/rag/gate_calibration.json and results/greeklish_retrieval.json; no number is typed here.
"""

from __future__ import annotations

import json
from html import escape
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "readme_chart.svg"
WIDTH, HEIGHT = 800, 334
X0, PLOT_W = 240, 480  # left edge and length of the 0-100% scale
BAR_H, ROW_H = 24, 36
BEFORE, AFTER, INK, MUTED, GRID = "#a3a9b3", "#2563b8", "#1f2328", "#59636e", "#d8dde3"


def _load(rel: str) -> dict[str, Any]:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))["results"]


def panels() -> list[dict[str, Any]]:
    """The two before/after pairs, each value with its 95% CI and n, read from the result files."""
    gate = _load("results/rag/gate_calibration.json")["test"]["at_dev_threshold"]
    recall = _load("results/greeklish_retrieval.json")["headline_round_robin_schemes"]["recall_at_4"]
    return [
        {
            "title": "Unanswerable questions let through (lower is better)",
            "bars": [
                ("Best-cosine score", gate["S1"]["false_accept_rate"]),
                ("Margin score", gate["S2"]["false_accept_rate"]),
            ],
        },
        {
            "title": "Greeklish questions with the right passage in the top 4 (higher is better)",
            "bars": [
                ("As typed", recall["greeklish_unconverted"]),
                ("Converted to Greek script", recall["greeklish_converted"]),
            ],
        },
    ]


def _text(x: float, y: float, s: str, size: int = 14, fill: str = INK, extra: str = "") -> str:
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}"{extra}>{escape(s)}</text>'


def render(data: list[dict[str, Any]]) -> str:
    """The SVG text. Bars share one 0-100% scale; the thin line on a bar is the 95% confidence interval."""
    desc = ". ".join(
        f"{p['title']}: " + ", ".join(f"{name} {d['value']:.0%}" for name, d in p["bars"]) for p in data
    )
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" width="{WIDTH}" height="{HEIGHT}" '
        'role="img" aria-labelledby="t d" font-family="Segoe UI, Helvetica, Arial, sans-serif">',
        '<title id="t">Two retrieval fixes, before and after</title>',
        f'<desc id="d">{escape(desc)}</desc>',
        f'<rect width="{WIDTH}" height="{HEIGHT}" fill="#ffffff"/>',
    ]
    y = 30
    for p in data:
        out.append(_text(20, y, p["title"], 16, extra=' font-weight="600"'))
        top = y + 14
        bottom = top + ROW_H * len(p["bars"])
        for tick in (0, 50, 100):
            x = X0 + PLOT_W * tick / 100
            out.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{bottom}" stroke="{GRID}"/>')
            out.append(_text(x, bottom + 15, f"{tick}%", 12, MUTED, ' text-anchor="middle"'))
        for i, (name, d) in enumerate(p["bars"]):
            by = top + ROW_H * i + (ROW_H - BAR_H) / 2
            mid = by + BAR_H / 2
            lo, hi = (X0 + PLOT_W * v for v in d["ci95"])
            out.append(_text(X0 - 12, mid + 5, name, extra=' text-anchor="end"'))
            out.append(
                f'<rect x="{X0}" y="{by:.1f}" width="{PLOT_W * d["value"]:.1f}" height="{BAR_H}" '
                f'fill="{(BEFORE, AFTER)[i]}"/>'
            )
            out.append(f'<line x1="{lo:.1f}" y1="{mid:.1f}" x2="{hi:.1f}" y2="{mid:.1f}" stroke="{INK}" '
                       'stroke-width="1.5"/>')  # fmt: skip
            out.append(_text(hi + 10, mid + 5, f"{d['value']:.0%}", 15, extra=' font-weight="600"'))
        y = bottom + 52
    ns = " and ".join(str(p["bars"][0][1]["n"]) for p in data)
    note = f"Measured on PCs, not on a phone. Invented questions, n = {ns}. Thin lines: 95% confidence intervals."
    out += [_text(20, HEIGHT - 14, note, 12, MUTED), "</svg>", ""]
    return "\n".join(out)


def main() -> None:
    """Write the chart with LF line endings."""
    OUT.write_bytes(render(panels()).encode("utf-8"))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
