"""Pins the sustained / predictor / placeholder CLI commands.

Pins: stub labelling, refusal to write stub data under results/, refusal without full metadata, loud 'not
implemented' placeholders, predictor fit + selection on synthetic stub data.
Needs: pure (no weights, network or phone). Model labels are Greek, English and Greeklish on purpose.
Run: pytest tests/unit/test_cli_commands.py
"""
from __future__ import annotations

import json

import pytest

from edge_llm.cli import ROOT, main

META = {
    "device": "synthetic-dev", "soc": "none", "os": "none", "runtime": "synthetic", "runtime_version": "0",
    "model": "synthetic", "model_revision": "none", "quant": "n/a", "ctx": 4096, "threads": "n/a",
    "prompt_length": "n/a", "run_count": 1, "date": "2026-01-01", "git_sha": "unknown",
    "measurement_kind": "stub_backend",
}  # fmt: skip
MODELS = [("μοντέλο-0.5b", 0.5), ("small-1b", 1.0), ("mikro-2b", 2.0), ("big-4b", 4.0), ("megalo-8b", 8.0)]


def _file(tmp_path, meta=None, with_sel=True):
    rows = [
        {"device": "synthetic-dev", "model": n, "params_b": p, "bits_per_weight": 4.5, "prompt_tokens": pt,
         "ctx": 4096, "ttft_s": 0.2 * p * pt / 1000, "decode_tps": 30 / p, "ttft_p95_s": 0.3 * p * pt / 1000}
        for n, p in MODELS for pt in (256, 1024, 2000)
    ]  # fmt: skip
    d = {"metadata": META if meta is None else meta, "measurements": rows}
    if with_sel:
        d["candidates"] = [{"name": n, "params_b": p, "bits_per_weight": 4.5, "n_layers": 24, "n_kv_heads": 4,
                            "head_dim": 64} for n, p in MODELS]  # fmt: skip
        d["tiers"] = [{"name": "tier-test", "device": "synthetic-dev", "ram_gb": 8.0}]
    f = tmp_path / "m.json"
    f.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    return f


def test_sustained_fake_writes_stub_report(tmp_path):
    """Fake sustained run writes a stub-labelled report with 20 windows and a throttle ratio < 1."""
    assert main(["sustained", "--out", str(tmp_path)]) == 0
    [j] = tmp_path.glob("*.json")
    data = json.loads(j.read_text(encoding="utf-8"))
    assert data["metadata"]["measurement_kind"] == "stub_backend" and "not a measurement" in data["label"]
    assert len(data["results"]["windows"]) == 20 and data["results"]["throttle_ratio"] < 1.0


def test_sustained_refuses_results_dir_and_real_backend(tmp_path, capsys):
    """Stub output under results/ is refused; the unimplemented real backend fails loudly."""
    assert main(["sustained", "--out", str(ROOT / "results" / "x")]) == 2
    assert not (ROOT / "results" / "x").exists()
    assert main(["sustained", "--backend", "llamacpp", "--out", str(tmp_path)]) == 3
    assert "not implemented" in capsys.readouterr().err


def test_predictor_fit_and_select_on_stub(tmp_path, capsys):
    """Synthetic stub input yields fit + selection reports, both labelled as stub data."""
    assert main(["predictor", "--measurements", str(_file(tmp_path)), "--out", str(tmp_path / "o")]) == 0
    reports = sorted((tmp_path / "o").glob("*.json"))
    assert len(reports) == 2 and "tier tier-test" in capsys.readouterr().out
    for r in reports:
        data = json.loads(r.read_text(encoding="utf-8"))
        assert data["metadata"]["measurement_kind"] == "stub_backend"
        assert any("STUB" in c for c in data["caveats"])


def test_predictor_refuses_incomplete_metadata(tmp_path, capsys):
    """Missing metadata field: exit 2, nothing written."""
    meta = {k: v for k, v in META.items() if k != "soc"}
    out = tmp_path / "o"
    assert main(["predictor", "--measurements", str(_file(tmp_path, meta)), "--out", str(out)]) == 2
    assert "soc" in capsys.readouterr().err and not out.exists()


def test_predictor_refuses_stub_into_results_and_missing_file(tmp_path):
    """Stub data cannot go to results/; a missing input file is a clean error."""
    assert main(["predictor", "--measurements", str(_file(tmp_path)), "--out", str(ROOT / "results" / "p")]) == 2
    assert main(["predictor", "--measurements", str(tmp_path / "none.json")]) == 2


def test_predictor_too_few_models_exits_2(tmp_path, capsys):
    """Fewer than 3 models on a device cannot be fitted."""
    f = _file(tmp_path, with_sel=False)
    d = json.loads(f.read_text(encoding="utf-8"))
    d["measurements"] = [r for r in d["measurements"] if r["model"] in ("small-1b", "big-4b")]
    f.write_text(json.dumps(d), encoding="utf-8")
    assert main(["predictor", "--measurements", str(f), "--out", str(tmp_path / "o")]) == 2
    assert "cannot fit" in capsys.readouterr().err


@pytest.mark.parametrize("cmd", ["retrieval-eval", "eval"])
def test_placeholders_fail_loudly(cmd, capsys):
    """Placeholders exit non-zero and say 'not implemented'."""
    assert main([cmd]) == 3
    assert "not implemented" in capsys.readouterr().err
