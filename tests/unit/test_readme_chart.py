"""The README chart must match the committed result files it is drawn from. Pure: no model, GPU or network."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _tool():
    spec = importlib.util.spec_from_file_location("plot_readme_chart", ROOT / "tools" / "plot_readme_chart.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_committed_chart_is_up_to_date():
    tool = _tool()
    svg = tool.render(tool.panels())
    assert tool.OUT.read_text(encoding="utf-8") == svg, "run: python tools/plot_readme_chart.py"


def test_readme_percentages_match_the_result_files():
    values = [f"{d['value']:.0%}" for p in _tool().panels() for _, d in p["bars"]]
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert f"from {values[0]} to {values[1]}" in readme
    assert f"from {values[2]} to {values[3]}" in readme
