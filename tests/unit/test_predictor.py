"""Pins the per-device latency predictor and the budget selector on seeded synthetic data.

Pins: ridge fit determinism, leave-one-model-out MAPE/Spearman next to noise, refusal to transfer across devices,
RAM estimator, explicit 'not feasible', fail-closed p95 and extrapolation, reports via common/report.py.
Needs: pure (numpy only; no weights, network or phone). Model labels are Greek, English and Greeklish on purpose.
Run: pytest tests/unit/test_predictor.py
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from edge_llm.common.report import MetadataError
from edge_llm.predictor.fit import (
    InsufficientDataError,
    Measurement,
    TransferError,
    cross_validate_all,
    fit_predictors,
    leave_one_model_out,
    mape,
    spearman,
    write_fit_report,
)
from edge_llm.predictor.select import (
    Budget,
    Candidate,
    Tier,
    estimate_ram_gb,
    select_for_tier,
    select_per_tier,
    write_selection_report,
)

# (name, params_b, bits/weight): Greek, English and Greeklish model labels
MODELS = [
    ("μοντέλο-0.5b", 0.5, 4.5),
    ("model-1b", 1.0, 4.5),
    ("montelo-1.5b", 1.5, 8.5),
    ("μοντέλο-3b", 3.0, 4.5),
    ("model-4b", 4.0, 8.5),
    ("montelo-7b", 7.0, 4.5),
]
PROMPTS = (500, 1000, 2000)


def synth(device: str, speed: float, seed: int, noise: float = 0.03) -> list[Measurement]:
    """TTFT ~ params*prompt/speed, decode ~ speed/(params*bpw), lognormal noise."""
    rng = np.random.default_rng(seed)
    rows = []
    for name, p, bpw in MODELS:
        for pt in PROMPTS:
            ttft = (p * pt / 1000) * 4.0 / speed * np.exp(rng.normal(0, noise))
            dec = speed * 40.0 / (p * bpw / 4.5) * np.exp(rng.normal(0, noise))
            rows.append(
                Measurement(
                    device,
                    name,
                    p,
                    bpw,
                    pt,
                    4096,
                    float(ttft),
                    float(dec),
                    ttft_cv=noise,
                    decode_cv=noise,
                    ttft_p95_s=float(ttft) * 1.4,
                )
            )
    return rows


META = {
    "device": "synthetic",
    "soc": "synthetic",
    "os": "synthetic",
    "runtime": "none",
    "runtime_version": "0",
    "model": "n/a",
    "model_revision": "n/a",
    "quant": "n/a",
    "ctx": 4096,
    "threads": 1,
    "prompt_length": 2000,
    "run_count": 1,
    "date": "2026-12-03",
    "git_sha": "unknown",
    "measurement_kind": "stub_backend",
}


def test_fit_is_deterministic_and_accurate():
    a = fit_predictors(synth("devA", 10.0, 1))["devA"]
    b = fit_predictors(synth("devA", 10.0, 1))["devA"]
    pa = a.predict("devA", 3.0, 4.5, 1000, 4096)
    assert pa == b.predict("devA", 3.0, 4.5, 1000, 4096)
    assert pa["ttft_s"] == pytest.approx(3.0 * 1.0 * 4.0 / 10.0, rel=0.35)


def test_lomo_reports_mape_spearman_and_noise():
    cv = leave_one_model_out(synth("devA", 10.0, 2), "devA", alpha=0.1)
    for k in ("ttft_s", "decode_tps"):
        assert cv[k]["mape_pct"] < 60
        assert cv[k]["spearman"] > 0.8
        assert cv[k]["measurement_noise_cv_pct"] == pytest.approx(3.0)
        assert cv[k]["error_vs_noise"] == pytest.approx(cv[k]["mape_pct"] / 3.0)


def test_lomo_holds_out_whole_models():
    rows = synth("devA", 10.0, 3)
    cv = leave_one_model_out(rows, "devA")
    assert cv["n_models"] == len(MODELS) and cv["n_rows"] == len(rows)


def test_refuses_to_transfer_across_devices():
    preds = fit_predictors(synth("devA", 10.0, 4) + synth("devB", 2.5, 5))
    a, b = preds["devA"], preds["devB"]
    with pytest.raises(TransferError):
        a.predict("devB", 3.0, 4.5, 2000, 4096)
    # why: the same model is 4x slower on devB, so a transferred prediction would be badly wrong
    truth_b = b.predict("devB", 3.0, 4.5, 2000, 4096)["ttft_s"]
    assert truth_b > 2.5 * a.predict("devA", 3.0, 4.5, 2000, 4096)["ttft_s"]


def test_unknown_device_has_no_predictor_in_selection():
    preds = fit_predictors(synth("devA", 10.0, 6))
    sel = select_per_tier([_cand("model-1b", 1.0, 4.5)], [Tier("A", "devNEW", 12.0)], preds)[0]
    assert not sel.feasible and sel.chosen is None and "refusing to transfer" in sel.reason


def test_too_few_models_raises():
    rows = [r for r in synth("devA", 10.0, 7) if r.model in {"model-1b", "model-4b"}]
    with pytest.raises(InsufficientDataError):
        fit_predictors(rows)
    rep = cross_validate_all(synth("devA", 10.0, 7)[:9] + synth("devB", 3.0, 7))
    assert "devA" in rep.skipped and len(rep.cv) == 1


def test_metric_helpers():
    assert mape([2.0, 4.0], [1.0, 5.0]) == pytest.approx(37.5)
    assert spearman([1, 2, 3], [10, 20, 30]) == pytest.approx(1.0)
    assert spearman([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)
    assert np.isnan(spearman([1, 1, 1], [1, 2, 3]))


def test_measurement_rejects_nonpositive():
    with pytest.raises(ValueError):
        Measurement("d", "m", 0.0, 4.5, 100, 1024, 1.0, 1.0)


def _cand(name: str, p: float, bpw: float, quality: float | None = None) -> Candidate:
    """Synthetic candidate; quality defaults to params_b (a stand-in score, not a measurement)."""
    return Candidate(name, p, bpw, n_layers=28, n_kv_heads=4, head_dim=128, quality=p if quality is None else quality)


def test_ram_estimator_components_and_margin():
    c = _cand("model-1b", 1.0, 8.0)
    base = estimate_ram_gb(c, 4096, overhead_gb=0.5)
    weights = 1.0
    kv = 2 * 28 * 4 * 128 * 4096 * 2 / 1e9
    assert base == pytest.approx(weights + kv + 0.5)
    assert estimate_ram_gb(c, 4096, 0.5, 1.5) == pytest.approx(base * 1.5)
    with pytest.raises(ValueError):
        estimate_ram_gb(c, 4096, safety_margin=0.9)


def test_selection_best_under_budget_and_margin_effect():
    preds = fit_predictors(synth("devA", 10.0, 8))
    cands = [_cand(n, p, b) for n, p, b in MODELS]
    tier = Tier("B", "devA", 8.0)
    sel = select_for_tier(cands, tier, preds["devA"], safety_margin=1.0)
    assert sel.feasible and sel.chosen is not None
    chosen = next(e for e in sel.evaluations if e.candidate == sel.chosen)
    assert chosen.ram_gb <= 0.4 * 8.0 and chosen.ttft_p50_s <= 4.0 and chosen.decode_tps >= 8.0
    # a harsher margin can only shrink or keep the feasible set
    strict = select_for_tier(cands, tier, preds["devA"], safety_margin=3.0)
    n_ok = lambda s: sum(e.feasible for e in s.evaluations)  # noqa: E731
    assert n_ok(strict) <= n_ok(sel)


def test_not_feasible_is_explicit():
    preds = fit_predictors(synth("devA", 10.0, 9))
    sel = select_for_tier([_cand("model-4b", 4.0, 8.5)], Tier("A", "devA", 3.0), preds["devA"])
    assert sel.feasible is False and sel.chosen is None and sel.reason.startswith("not feasible")
    assert any("RAM" in f for f in sel.evaluations[0].failures)


def test_extrapolation_rejected_unless_allowed():
    preds = fit_predictors(synth("devA", 10.0, 10))
    huge = _cand("montelo-70b", 70.0, 4.5)
    tier = Tier("C", "devA", 1000.0)
    assert not select_for_tier([huge], tier, preds["devA"]).feasible
    ev = select_for_tier([huge], tier, preds["devA"]).evaluations[0]
    assert any("extrapolation" in f for f in ev.failures)


def test_missing_p95_ratio_fails_closed():
    rows = [
        Measurement(r.device, r.model, r.params_b, r.bits_per_weight, r.prompt_tokens, r.ctx, r.ttft_s, r.decode_tps)
        for r in synth("devA", 10.0, 11)
    ]
    p = fit_predictors(rows)["devA"]
    sel = select_for_tier([_cand("model-1b", 1.0, 4.5)], Tier("B", "devA", 8.0), p)
    assert not sel.feasible and "p95" in sel.reason
    assert select_for_tier([_cand("model-1b", 1.0, 4.5)], Tier("B", "devA", 8.0), p, p95_over_p50=1.5).feasible


def test_reports_go_through_report_writer(tmp_path):
    rows = synth("devA", 10.0, 12)
    rep = cross_validate_all(rows)
    j, md = write_fit_report(tmp_path / "fit", rep, META)
    data = json.loads(j.read_text(encoding="utf-8"))
    assert data["metadata"]["measurement_kind"] == "stub_backend" and "STUB" in md.read_text(encoding="utf-8")
    preds = fit_predictors(rows)
    sels = select_per_tier([_cand("model-1b", 1.0, 4.5)], [Tier("B", "devA", 8.0)], preds)
    j2, _ = write_selection_report(tmp_path / "sel", sels, Budget(), 1.2, META)
    assert json.loads(j2.read_text(encoding="utf-8"))["results"]["tiers"][0]["tier"] == "B"
    bad = {k: v for k, v in META.items() if k != "git_sha"}
    with pytest.raises(MetadataError):
        write_fit_report(tmp_path / "nope", rep, bad)
    assert not (tmp_path / "nope.json").exists()


def _with_base(rows, base_of):
    return [
        Measurement(
            r.device, r.model, r.params_b, r.bits_per_weight, r.prompt_tokens, r.ctx, r.ttft_s, r.decode_tps,
            r.ttft_cv, r.decode_cv, r.ttft_p95_s, base_model=base_of(r.model),
        )
        for r in rows
    ]  # fmt: skip


def test_lomo_groups_quant_variants_by_base_model():
    # "montelo-1.5b" (8-bit) and "model-1b" are quants of one family; "μοντέλο-3b"/"model-4b" are another.
    fam = {"model-1b": "fam-a", "montelo-1.5b": "fam-a", "μοντέλο-3b": "fam-b", "model-4b": "fam-b"}
    rows = _with_base(synth("devA", 10.0, 13), lambda m: fam.get(m, m))
    cv = leave_one_model_out(rows, "devA", alpha=0.1)
    assert cv["n_base_models"] == len({r.group for r in rows}) < cv["n_models"]
    held = {f["held_out"] for f in cv["folds"]}
    assert {"fam-a", "fam-b"} <= held and "model-1b" not in held
    assert next(f for f in cv["folds"] if f["held_out"] == "fam-a")["n_rows"] == 2 * len(PROMPTS)
    assert sum(f["n_rows"] for f in cv["folds"]) == cv["n_rows"]


def test_lomo_reports_per_fold_worst_fold_and_noise_floor():
    cv = leave_one_model_out(synth("devA", 10.0, 14), "devA", alpha=0.1)
    assert len(cv["folds"]) == len(MODELS)
    for k, fk in (("ttft_s", "ttft_mape_pct"), ("decode_tps", "decode_mape_pct")):
        assert cv["worst_fold"][k]["mape_pct"] == max(f[fk] for f in cv["folds"])
        assert cv["worst_fold"][k]["mape_pct"] >= cv[k]["mape_pct"] - 1e-9
        assert cv[k]["noise_floor_mape_pct"] == pytest.approx(0.7979 * 3.0, rel=1e-3)


def test_lomo_needs_four_base_models_not_four_variants():
    rows = _with_base(synth("devA", 10.0, 15), lambda m: "one-family" if m in {"model-1b", "model-4b"} else m)
    n_groups = len({r.group for r in rows})
    assert n_groups == len(MODELS) - 1
    assert leave_one_model_out(rows, "devA")["n_base_models"] == n_groups
    three = _with_base(synth("devA", 10.0, 15), lambda m: "f" + str(len(m) % 3))
    with pytest.raises(InsufficientDataError, match="base models"):
        leave_one_model_out(three, "devA")


@pytest.mark.parametrize("field", ["ttft_cv", "decode_cv"])
@pytest.mark.parametrize("bad", [-0.1, float("nan")])
def test_measurement_rejects_bad_cv(field, bad):
    with pytest.raises(ValueError, match=field):
        Measurement("d", "m", 1.0, 4.5, 100, 1024, 1.0, 1.0, **{field: bad})
    assert Measurement("d", "m", 1.0, 4.5, 100, 1024, 1.0, 1.0, **{field: 0.0}).group == "m"


def test_quality_none_fails_instead_of_ranking_last():
    preds = fit_predictors(synth("devA", 10.0, 16))
    tier = Tier("B", "devA", 8.0)
    unscored = Candidate("model-1b", 1.0, 4.5, 28, 4, 128)
    sel = select_for_tier([unscored], tier, preds["devA"], safety_margin=1.0)
    assert not sel.feasible and any("quality" in f for f in sel.evaluations[0].failures)
    mixed = select_for_tier([unscored, _cand("model-0.5b", 0.5, 4.5, quality=0.1)], tier, preds["devA"])
    assert mixed.chosen == "model-0.5b"  # the unscored one is not silently ranked below it


def test_selection_carries_headroom_and_uncertain_flag():
    preds = fit_predictors(synth("devA", 10.0, 17))
    tier = Tier("B", "devA", 8.0)
    sel = select_for_tier([_cand("model-1b", 1.0, 4.5)], tier, preds["devA"], safety_margin=1.0)
    assert sel.feasible and sel.min_headroom is not None and sel.min_headroom > 0 and sel.tightest_budget
    # an unrealistically large prediction error makes every pass "uncertain"
    big = select_for_tier([_cand("model-1b", 1.0, 4.5)], tier, preds["devA"],
                          safety_margin=1.0, uncertainty_pct=sel.min_headroom * 100 + 1)  # fmt: skip
    assert big.uncertain and "verify" in big.uncertainty_note
    small = select_for_tier([_cand("model-1b", 1.0, 4.5)], tier, preds["devA"],
                            safety_margin=1.0, uncertainty_pct=0.0)  # fmt: skip
    assert not small.uncertain
    assert not select_for_tier([_cand("model-1b", 1.0, 4.5)], Tier("Z", "devA", 8.0), None).uncertain


def test_budget_boundary_is_inclusive():
    preds = fit_predictors(synth("devA", 10.0, 18))
    c = _cand("model-1b", 1.0, 4.5)
    ram = estimate_ram_gb(c, 4096, 0.5, 1.0)
    tier = Tier("B", "devA", 1.0)  # fraction * 1.0 is exact
    at = select_for_tier([c], tier, preds["devA"], Budget(ram_fraction=ram), safety_margin=1.0)
    assert at.feasible and at.min_headroom == pytest.approx(0.0, abs=1e-12)  # exactly at the limit passes
    below = select_for_tier([c], tier, preds["devA"], Budget(ram_fraction=ram * 0.999), safety_margin=1.0)
    assert not below.feasible
