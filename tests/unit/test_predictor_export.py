"""Pins the predictor -> app catalog export (all data SYNTHETIC, seeded; nothing is a measurement).

Pins: exported coefficients evaluated by an independent pure-python evaluator match DevicePredictor.predict;
refusal of unscored candidates, <4 base models as real, missing predictor/metadata; synthetic flag; CLI exit codes;
the committed Dart fixture equals a fresh regeneration (drift check). Needs: numpy only. Greek/English/Greeklish names.
Run: pytest tests/unit/test_predictor_export.py
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import pytest

from edge_llm.cli import main
from edge_llm.predictor.export import ExportError, build_catalog, count_base_models, write_catalog
from edge_llm.predictor.fit import fit_predictors
from edge_llm.predictor.select import Budget
from edge_llm.predictor.synthetic import build_fixture, synthetic_candidates, synthetic_rows, synthetic_tiers

FIXTURE = Path(__file__).resolve().parents[2] / "app/test/device/fixtures/catalog_exported.json"
META = {"measurement_kind": "stub_backend", "device": "d", "fit_date": "2026-01-01", "git_sha": "abc"}


def _eval(model: dict, f: list[float]) -> float:
    """Independent evaluator of the exported schema: exp(intercept + sum((f-mean)/scale*coef))."""
    s = model["intercept"]
    for x, m, sc, c in zip(f, model["mean"], model["scale"], model["coef"], strict=True):
        s += (x - m) / sc * c
    return math.exp(s)


def _catalog(rows=None, meta=None, cands=None, quants=None):
    rows = rows or synthetic_rows()
    c, q = synthetic_candidates()
    return build_catalog(
        fit_predictors(rows), cands or c, synthetic_tiers(), Budget(),
        quants=quants or q, metadata=meta or META, n_base_models=count_base_models(rows),
    )  # fmt: skip


def test_exported_coefficients_match_predict() -> None:
    rows = synthetic_rows()
    preds = fit_predictors(rows)
    cat = _catalog(rows)
    cands, _ = synthetic_candidates()
    for tier in cat["tiers"]:
        p = preds[tier["device"]]
        for c in cands:
            for prompt, ctx in ((2000, 4096), (1000, 2048), (5000, 8192)):
                f = [math.log(c.params_b), c.bits_per_weight, math.log(prompt), math.log(ctx)]
                ref = p.predict(tier["device"], c.params_b, c.bits_per_weight, prompt, ctx)
                assert _eval(tier["ttft"], f) == pytest.approx(ref["ttft_s"], rel=1e-9), f"ttft {tier['name']} {c.name}"
                assert _eval(tier["decode"], f) == pytest.approx(ref["decode_tps"], rel=1e-9), f"decode {c.name}"
        assert tier["p95_over_p50"] == pytest.approx(p.p95_over_p50)
        for k, bounds in p.envelope.items():
            assert tier["envelope"][k] == pytest.approx(list(bounds)), f"envelope {k}"


def test_schema_and_synthetic_flag() -> None:
    cat = _catalog()
    assert cat["synthetic"] is True
    assert any("SYNTHETIC" in c for c in cat["caveats"])
    assert cat["metadata"]["git_sha"] == "abc"
    assert {c["model"] for c in cat["candidates"]} >= {"μοντέλο", "mesaio-mikro"}
    assert all("quant" in c and "quality" in c for c in cat["candidates"])
    real = dict(META, measurement_kind="phone")
    assert _catalog(meta=real)["synthetic"] is False


def test_refuses_unscored_candidate() -> None:
    cands, q = synthetic_candidates()
    cands[0] = dataclasses.replace(cands[0], quality=None)
    with pytest.raises(ExportError, match="no quality"):
        _catalog(cands=cands, quants=q)


def test_refuses_missing_quant_and_metadata() -> None:
    with pytest.raises(ExportError, match="quant"):
        _catalog(quants={"x": "Q4"})
    with pytest.raises(ExportError, match="missing metadata"):
        _catalog(meta={k: v for k, v in META.items() if k != "git_sha"})
    with pytest.raises(ExportError, match="measurement_kind"):
        _catalog(meta=dict(META, measurement_kind="guess"))


def test_refuses_real_export_with_fewer_than_4_base_models() -> None:
    rows = [r for r in synthetic_rows() if r.group in ("μοντέλο", "tiny-model", "mesaio-mikro")]
    assert set(count_base_models(rows).values()) == {3}
    with pytest.raises(ExportError, match="base model"):
        _catalog(rows, meta=dict(META, measurement_kind="phone"))
    assert _catalog(rows)["synthetic"] is True  # synthetic stays exportable, flagged


def test_refuses_tier_without_predictor() -> None:
    rows = [r for r in synthetic_rows() if r.device == "synthetic-4gb"]
    with pytest.raises(ExportError, match="no predictor"):
        _catalog(rows)


def test_write_rejects_nan(tmp_path: Path) -> None:
    with pytest.raises(ExportError):
        write_catalog(tmp_path / "x.json", {"a": float("nan")})


def _same(a: object, b: object, path: str = "$") -> str | None:
    """First difference between two JSON values, or None. Floats compare to rel 1e-9 (BLAS/CPU
    last-digit noise); everything else, including structure, keys and strings, is exact."""
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return f"{path}: keys {sorted(a.keys() ^ b.keys())}"
        return next((d for k in a if (d := _same(a[k], b[k], f"{path}.{k}"))), None)
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return f"{path}: length {len(a)} != {len(b)}"
        return next((d for i, (x, y) in enumerate(zip(a, b)) if (d := _same(x, y, f"{path}[{i}]"))), None)
    if isinstance(a, float) and isinstance(b, float):
        return None if a == pytest.approx(b, rel=1e-9) else f"{path}: {a!r} != {b!r}"
    return None if type(a) is type(b) and a == b else f"{path}: {a!r} != {b!r}"


def test_committed_fixture_matches_regeneration() -> None:
    diff = _same(json.loads(FIXTURE.read_text(encoding="utf-8")), json.loads(json.dumps(build_fixture())))
    assert diff is None, f"catalog_exported.json drifted ({diff}): run python scripts/gen_catalog_exported.py"


def test_fixture_comparison_tolerates_float_noise_only() -> None:
    assert _same({"a": [1.0, "σπορά"]}, {"a": [1.0 + 4e-15, "σπορά"]}) is None
    assert _same({"a": 1.0}, {"a": 1.001}) is not None
    assert _same({"a": "spora"}, {"a": "σπορά"}) is not None  # Greeklish vs Greek is not noise
    assert _same({"a": 1}, {"a": 1.0}) is not None and _same({"a": 1}, {"b": 1}) is not None


def test_cli_export_roundtrip_and_refusal(tmp_path: Path) -> None:
    cands, quants = synthetic_candidates()
    cdicts = [dict(dataclasses.asdict(c), quant=quants[c.name]) for c in cands]
    meta = {k: "x" for k in ("device", "soc", "os", "runtime", "runtime_version", "model", "model_revision", "quant")}
    meta |= {"ctx": 4096, "threads": 1, "prompt_length": 2000, "run_count": 1, "date": "2026-01-01",
             "git_sha": "abc", "measurement_kind": "stub_backend"}  # fmt: skip
    data = {"metadata": meta, "measurements": [dataclasses.asdict(r) for r in synthetic_rows()],
            "candidates": cdicts, "tiers": [dataclasses.asdict(t) for t in synthetic_tiers()]}  # fmt: skip
    src = tmp_path / "m.json"
    src.write_text(json.dumps(data), encoding="utf-8")
    out = tmp_path / "cat.json"
    assert main(["export-catalog", "--measurements", str(src), "--out", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["synthetic"] is True
    data["candidates"][0]["quality"] = None
    src.write_text(json.dumps(data), encoding="utf-8")
    assert main(["export-catalog", "--measurements", str(src), "--out", str(tmp_path / "bad.json")]) == 2
    assert not (tmp_path / "bad.json").exists()
