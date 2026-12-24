"""stats, env and report tests on seeded synthetic data."""

import json

import numpy as np
import pytest

from edge_llm.common.env import git_sha, hardware_info, today_iso
from edge_llm.common.report import REQUIRED_FIELDS, MetadataError, report_paths, write_results
from edge_llm.common.stats import bootstrap_ci, ci_half_width, coefficient_of_variation, iqr, latency_stats, percentile


def test_percentile_matches_numpy_and_validates():
    """Linear interpolation, edge cases and errors."""
    v = [1, 2, 3, 4]
    assert percentile(v, 50) == 2.5 and percentile(v, 0) == 1 and percentile(v, 100) == 4
    assert percentile([7], 95) == 7
    with pytest.raises(ValueError):
        percentile([], 50)
    with pytest.raises(ValueError):
        percentile(v, 101)


def test_latency_stats_and_cv():
    """Known values: 1..5."""
    s = latency_stats([1, 2, 3, 4, 5])
    assert s["n"] == 5 and s["median"] == 3 and s["mean"] == 3 and s["iqr"] == 2 and s["max"] == 5
    assert iqr([1, 2, 3, 4, 5]) == 2
    assert coefficient_of_variation([10, 10, 10]) == 0
    assert coefficient_of_variation([9, 11]) == pytest.approx(0.1)
    with pytest.raises(ValueError):
        latency_stats([])
    with pytest.raises(ValueError):
        coefficient_of_variation([0, 0])


def test_bootstrap_ci_seeded_and_covers_true_mean():
    """Same seed -> identical CI; CI of N(10,2) sample contains 10 and narrows with n; degenerate for n=1."""
    rng = np.random.default_rng(1)
    x = rng.normal(10, 2, 200)
    a = bootstrap_ci(x, seed=5)
    assert a == bootstrap_ci(x, seed=5)
    pt, lo, hi = a
    assert lo < pt < hi and lo < 10 < hi
    assert ci_half_width(lo, hi) < ci_half_width(*bootstrap_ci(x[:20], seed=5)[1:])
    assert bootstrap_ci([3.0]) == (3.0, 3.0, 3.0)
    assert bootstrap_ci(x, stat=np.median, seed=1)[1] < 10 < bootstrap_ci(x, stat=np.median, seed=1)[2]
    with pytest.raises(ValueError):
        bootstrap_ci([])


def test_env_capture():
    """Hardware info has the keys the report needs; git sha is a string; date is ISO."""
    h = hardware_info()
    assert {"device", "soc", "os", "ram_gb"} <= set(h) and h["ram_gb"] > 0
    assert isinstance(git_sha(), str)
    assert len(today_iso()) == 10


def full_meta(**kw):
    """Complete metadata for a synthetic stub report."""
    m = {k: "x" for k in REQUIRED_FIELDS}
    m.update(ctx=2048, threads=4, prompt_length=256, run_count=5, measurement_kind="stub_backend")
    m.update(kw)
    return m


def test_report_written_with_labels_and_source_file(tmp_path):
    """Both files are written, caveats and kind label come first, source_results_file is auto-filled."""
    j, m = write_results(tmp_path / "r", {"decode_tps": 1.5}, full_meta(), ["only 5 runs"])
    data = json.loads(j.read_text(encoding="utf-8"))
    assert data["metadata"]["source_results_file"] == "r.json"
    assert data["label"].startswith("STUB BACKEND")
    md = m.read_text(encoding="utf-8")
    assert md.index("## Caveats") < md.index("## Metadata") and "only 5 runs" in md


@pytest.mark.parametrize("field", REQUIRED_FIELDS)
def test_report_refuses_each_missing_field(tmp_path, field):
    """Dropping, blanking or None-ing any required field blocks the write and leaves no file."""
    for broken in ("drop", "", None):
        meta = full_meta()
        if broken == "drop":
            del meta[field]
        else:
            meta[field] = broken
        with pytest.raises(MetadataError):
            write_results(tmp_path / "r", {}, meta)
    assert list(tmp_path.iterdir()) == []


def test_long_results_are_linked_not_repeated_in_markdown(tmp_path):
    """Per-item dumps stay in the JSON file; short results are still shown inline."""
    js, md = write_results(tmp_path / "long", {"per_item": list(range(500))}, full_meta())
    text = md.read_text(encoding="utf-8")
    assert "## Results" in text and "(long.json)" in text and "```json" not in text
    assert len(json.loads(js.read_text(encoding="utf-8"))["results"]["per_item"]) == 500
    _, md = write_results(tmp_path / "short", {"x": 1}, full_meta())
    assert "```json" in md.read_text(encoding="utf-8")


def test_report_refuses_bad_kind(tmp_path):
    """An unknown measurement_kind is rejected."""
    with pytest.raises(MetadataError):
        write_results(tmp_path / "r", {}, full_meta(measurement_kind="phone-ish"))


@pytest.mark.parametrize(
    "base",
    ["qwen3-0.6b", "pixel-8.pro", "σπορά-0.6b", "spora-1.7b", "qwen3-0.6b.json", "qwen3-0.6b.md", "qwen3-0.6b.JSON"],
)
def test_write_results_keeps_dots_in_the_base_name(tmp_path, base):
    """Dotted names (Greek, Greeklish, English) are appended to, never truncated; one .json/.md is stripped."""
    j, m = write_results(tmp_path / base, {"a": 1}, full_meta())
    stem = base.rsplit(".", 1)[0] if base.lower().endswith((".json", ".md")) else base
    assert (j.name, m.name) == (f"{stem}.json", f"{stem}.md")
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([j.name, m.name])
    assert json.loads(j.read_text(encoding="utf-8"))["metadata"]["source_results_file"] == j.name
    assert report_paths(tmp_path / base) == (j, m)
