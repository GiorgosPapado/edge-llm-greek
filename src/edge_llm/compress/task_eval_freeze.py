"""Freeze rule v2 for the ladder task eval (open question Q7 of PLAN_c4-c5-a1-a6-execution.md). Pure.

Rule v1 (`FREEZE_RULE` of the first C4c dev run) is SUPERSEDED. v2 was written AFTER the v1 dev results were seen, in
response to an ML-systems review of them (the baseline refused most questions, answers hit the n_predict limit, echo
and empty answers were invisible, key facts failed on number words, CI verdicts were drawn from 3 clusters). Configs
frozen on dev are therefore optimistic; this is stated in the rule text, in the plan and in the report.

The rule text, the thresholds the code uses and the plan's Q7 section must agree: the text is built from
`FREEZE_THRESHOLDS`, `FREEZE_RULE_SHA256` covers text plus a canonical dump of the thresholds, a unit test compares the
plan with `FREEZE_RULE`, and the T1 side refuses a frozen set written under another version or sha.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any

from edge_llm.compress import task_eval as te
from edge_llm.compress.registry import QUANT_ORDER
from edge_llm.compress.task_eval import ConfigKey, Job, Scores, TaskEvalError

FREEZE_RULE_VERSION = 2
FREEZE_TOLERANCE = 0.10  # the minimum tol; the parity delta of a metric can only widen it
IMATRIX_B = te.IMATRIX_B
TOLERANCE_METRICS = ("false_refusal_valid", "key_fact_coverage")
FREEZE_THRESHOLDS: dict[str, Any] = {
    "rule_version": FREEZE_RULE_VERSION,
    "baseline_quant": te.BASELINE_QUANT,
    "baseline_false_refusal_max": 0.30,
    "greek_floor": te.GREEK_FLOOR,
    "floor_offscript_max": te.FLOOR_OFFSCRIPT_MAX,
    "floor_degenerate_max": te.FLOOR_DEGENERATE_MAX,
    "tolerance_min": FREEZE_TOLERANCE,
    "empty_share_max_increase": 0.10,
    "echo_share_max_increase": 0.10,
    "ooc_correct_refusal_max_drop": 0.10,
    "ci_min_clusters": te.MIN_CLUSTERS,
    "ci_n_boot": te.N_BOOT,
    "ci_seed": te.SEED,
    "ci_level": 0.95,
}
_T = FREEZE_THRESHOLDS
_BASE, _FR_MAX = _T["baseline_quant"], _T["baseline_false_refusal_max"]
_OFF, _DEG = _T["floor_offscript_max"] * 100, _T["floor_degenerate_max"] * 100
FREEZE_RULE = "\n".join(
    [
        f"Freeze rule v{FREEZE_RULE_VERSION} (Q7). It SUPERSEDES rule v1. It was written AFTER the dev results of "
        "v1 were seen, in response to an ML-systems review of them: configs frozen on the dev split are optimistic.",
        f"Per model, on the dev split, against that model's own {_BASE}; point estimates unless stated.",
        f"Precondition: the {_BASE} baseline is usable: it passes the ladder floor and its false-refusal rate on "
        f"answerable jobs is <= {_FR_MAX:.2f}. If not, nothing is frozen for that model "
        "(config A and config B: 'not frozen: unusable baseline').",
        f"Ladder floor: at most {_OFF:.0f}% of answers have a Greek-script ratio below {_T['greek_floor']} "
        f"and at most {_DEG:.0f}% are degenerate.",
        "A rung passes when ALL of these hold:",
        "(1) it passes the ladder floor;",
        "(2) its empty-answer share is not higher than the baseline's by more than "
        f"{_T['empty_share_max_increase']:.2f};",
        "(3) its echo share (answers that repeat the instruction text, copy a whole retrieved passage or list "
        "two or more passages) is not higher than the baseline's by more than "
        f"{_T['echo_share_max_increase']:.2f};",
        "(4) its false-refusal rate on VALID answerable answers (non-empty, not disclaimer-only, "
        "non-degenerate, no echo) is not higher than the baseline's by more than tol;",
        "(5) its normalised key-fact coverage on answerable jobs is not lower than the baseline's by more than tol;",
        "(6) its out-of-corpus correct-refusal rate is not lower than the baseline's by more than "
        f"{_T['ooc_correct_refusal_max_drop']:.2f} (12 questions: one question is 0.083, two are 0.167);",
        "(7) no deterioration of (4) or (5) whose paired clustered bootstrap CI excludes 0 "
        f"(n_boot={_T['ci_n_boot']}, seed {_T['ci_seed']}, {_T['ci_level'] * 100:.0f}% CI), tested only with >= "
        f"{_T['ci_min_clusters']} clusters; with fewer clusters the test is reported 'not testable' "
        "(never as a verdict) and the rung is not frozen.",
        f"tol = max({_T['tolerance_min']:.2f}, the CUDA-vs-CPU parity delta of that metric) when parity rows "
        f"exist; without parity rows tol = {_T['tolerance_min']:.2f} and the report says so.",
        "Config A: the lowest-bit rung that passes (same bits: the rung without imatrix first).",
        "Config B: Q4_K_M+imat-greek when it passes the same criteria and is not config A, else Q8_0 "
        "(B is not exempt; if A is already Q8_0 and Q4_K_M+imat-greek fails, there is no config B).",
        "Nothing is frozen from a verdict computed from fewer than the minimum number of clusters.",
    ]
)


def thresholds_json() -> str:
    """Canonical dump of the thresholds (sorted keys, no spaces): the part of the registered hash that is code."""
    return json.dumps(FREEZE_THRESHOLDS, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


FREEZE_RULE_SHA256 = hashlib.sha256((FREEZE_RULE + "\n" + thresholds_json()).encode("utf-8")).hexdigest()


def rule_block() -> dict[str, Any]:
    """The rule as the report records it: version, sha, text, thresholds and the after-the-fact provenance."""
    return {
        "version": FREEZE_RULE_VERSION, "sha256": FREEZE_RULE_SHA256, "text": FREEZE_RULE,
        "thresholds": dict(FREEZE_THRESHOLDS), "supersedes": "rule v1 (first C4c dev run)",
        "written_after_dev_results": True,
        "provenance": "v2 was written after the v1 dev results were seen, in response to an ML-systems review; "
        "dev-frozen configs are optimistic and v1 is superseded",
    }  # fmt: skip


# ---------------------------------------------------------------- pieces of the rule


def _rung_order(key: ConfigKey) -> tuple[int, int]:
    """Lowest bits first; at equal bits the rung without imatrix first."""
    return (-QUANT_ORDER.index(key.quant), key.imatrix_id != te.NO_IMATRIX)


def _within(delta: float | None, limit: float) -> bool:
    """`delta <= limit` with a tiny float slack; an undefined delta never passes."""
    return delta is not None and delta <= limit + 1e-9


def _diff(a: float | None, b: float | None) -> float | None:
    return None if a is None or b is None else round(a - b, 4)


def parity_max_abs(parity_rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, float]]:
    """model -> metric -> largest |CPU - GPU mean delta| over that model's parity rows (each row needs `model`)."""
    out: dict[str, dict[str, float]] = {}
    for row in parity_rows:
        for metric, delta in row["metric_deltas_b_minus_a"].items():
            if delta is not None:
                cur = out.setdefault(row["model"], {})
                cur[metric] = max(cur.get(metric, 0.0), abs(delta))
    return out


def tolerances(
    parity_delta: Mapping[str, float] | None, minimum: float = FREEZE_TOLERANCE
) -> dict[str, dict[str, Any]]:
    """tol per metric = max(minimum, parity delta of that metric); the source says which one applied."""
    out: dict[str, dict[str, Any]] = {}
    for metric in TOLERANCE_METRICS:
        delta = (parity_delta or {}).get(metric)
        out[metric] = {
            "value": minimum if delta is None else round(max(minimum, delta), 4),
            "parity_delta": None if delta is None else round(delta, 4),
            "source": f"max({minimum:.2f}, parity delta)" if delta is not None else f"{minimum:.2f}: no parity rows",
        }
    return out


def baseline_usability(scores: Scores, jobs: Sequence[Job]) -> dict[str, Any]:
    """The precondition: the Q8_0 baseline passes the floor, refuses at most 30% of answerable jobs and has valid
    answers to compare against. Returns {usable, reasons, ...}."""
    floor = te.ladder_floor(scores)
    ans = te.summarise(scores, jobs)["answerable"]
    fr, frv = ans["false_refusal"], ans["false_refusal_valid"]
    reasons = []
    if not floor["passed"]:
        off, deg = floor["offscript_share"], floor["degenerate_share"]
        reasons.append(f"fails the ladder floor (off-script {off:.2f}, degenerate {deg:.2f})")
    if fr is None or fr > _FR_MAX + 1e-9:
        shown = "n/a" if fr is None else f"{fr:.2f}"
        reasons.append(f"false refusal on answerable {shown} > {_FR_MAX:.2f}")
    if frv is None:
        reasons.append("no valid answerable answer to compare against")
    return {
        "usable": not reasons, "reasons": reasons, "floor": floor, "false_refusal_answerable": fr,
        "false_refusal_valid": frv, "n_valid_answerable": ans["n_valid"],
    }  # fmt: skip


def _ci_view(c: Mapping[str, Any]) -> dict[str, Any]:
    return {k: c.get(k) for k in ("mean_diff", "lower", "upper", "excludes_zero", "testable", "n_clusters", "n")}


def _freeze_row(
    key: ConfigKey, scores: Scores, base: Scores, jobs: Sequence[Job], tols: Mapping[str, Mapping[str, Any]],
    n_boot: int, seed: int,
) -> dict[str, Any]:  # fmt: skip
    s, b = te.summarise(scores, jobs), te.summarise(base, jobs)
    floor = te.ladder_floor(scores)
    c = te.contrasts_vs_baseline(scores, base, jobs, TOLERANCE_METRICS, ("answerable",), n_boot, seed)["answerable"]
    cfr, ckf = c["false_refusal_valid"], c["key_fact_coverage"]
    testable = bool(cfr.get("testable")) and bool(ckf.get("testable"))
    worse = testable and (
        (cfr["excludes_zero"] and cfr["mean_diff"] > 0) or (ckf["excludes_zero"] and ckf["mean_diff"] < 0)
    )
    d = {
        "empty": _diff(s["all"]["empty"], b["all"]["empty"]),
        "echo": _diff(s["all"]["echo"], b["all"]["echo"]),
        "false_refusal_valid": _diff(s["answerable"]["false_refusal_valid"], b["answerable"]["false_refusal_valid"]),
        "key_fact_coverage": _diff(b["answerable"]["key_fact_coverage"], s["answerable"]["key_fact_coverage"]),
        "ooc_correct_refusal": _diff(b["ooc_top4"]["correct_refusal"], s["ooc_top4"]["correct_refusal"]),
    }  # drops are baseline - rung (positive = worse); increases are rung - baseline (positive = worse)
    checks = {
        "floor": floor["passed"],
        "empty_share_within_tolerance": _within(d["empty"], _T["empty_share_max_increase"]),
        "echo_share_within_tolerance": _within(d["echo"], _T["echo_share_max_increase"]),
        "false_refusal_valid_within_tolerance": _within(d["false_refusal_valid"], tols["false_refusal_valid"]["value"]),
        "key_fact_within_tolerance": _within(d["key_fact_coverage"], tols["key_fact_coverage"]["value"]),
        "ooc_correct_refusal_not_lower": _within(d["ooc_correct_refusal"], _T["ooc_correct_refusal_max_drop"]),
        "ci_testable": testable,
        "no_ci_deterioration": (not worse) if testable else None,  # None = not testable, never a verdict
    }  # fmt: skip
    return {
        "config": key.label, "floor": floor, "diffs": d, "checks": checks,
        "ci": {"false_refusal_valid": _ci_view(cfr), "key_fact_coverage": _ci_view(ckf)},
        "contrasts": c, "passes": all(v is True for v in checks.values()),
    }  # fmt: skip


def _status(label: str | None, why: str) -> str:
    return label if label else f"not frozen: {why}"


def freeze_model(
    model: str, all_scores: Mapping[ConfigKey, Scores], jobs: Sequence[Job], tols: Mapping[str, Mapping[str, Any]],
    n_boot: int, seed: int,
) -> dict[str, Any]:  # fmt: skip
    """Apply the rule to one model. `rows` lists every own rung, lowest bits first (empty when the baseline is
    unusable). config_a / config_b are labels or None; `config_a_status` / `config_b_status` say why not."""
    base_key = ConfigKey(model, te.BASELINE_QUANT)
    if base_key not in all_scores:
        raise TaskEvalError(f"{model}: no {te.BASELINE_QUANT} scores to contrast against")
    base = all_scores[base_key]
    usable = baseline_usability(base, jobs)
    out: dict[str, Any] = {
        "baseline": usable, "tolerances": tols, "rule": FREEZE_RULE, "rule_version": FREEZE_RULE_VERSION,
        "rule_sha256": FREEZE_RULE_SHA256,
    }  # fmt: skip
    if not usable["usable"]:
        why = "unusable baseline (" + "; ".join(usable["reasons"]) + ")"
        return {**out, "config_a": None, "config_b": None, "config_a_status": _status(None, why),
                "config_b_status": _status(None, why), "rows": []}  # fmt: skip
    keys = sorted(
        (k for k in all_scores if k.model == model and k.source == "own" and k.quant in QUANT_ORDER), key=_rung_order
    )
    rows = [_freeze_row(k, all_scores[k], base, jobs, tols, n_boot, seed) for k in keys]
    passing = {k for k, r in zip(keys, rows, strict=True) if r["passes"]}
    a = next((k for k in keys if k in passing), None)
    b_key = ConfigKey(model, "Q4_K_M", IMATRIX_B)
    if a is None:
        b = None
    elif b_key in passing and b_key != a:
        b = b_key
    else:
        b = base_key if base_key in passing and a != base_key else None
    return {
        **out, "config_a": a.label if a else None, "config_b": b.label if b else None,
        "config_a_status": _status(a.label if a else None, "no rung passes the rule"),
        "config_b_status": _status(b.label if b else None, "no distinct config B passes the rule"), "rows": rows,
    }  # fmt: skip


def freeze_configs(
    all_scores: Mapping[ConfigKey, Scores],
    jobs: Sequence[Job],
    tolerance: float = FREEZE_TOLERANCE,
    n_boot: int = te.N_BOOT,
    seed: int = te.SEED,
    parity: Mapping[str, Mapping[str, float]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Apply FREEZE_RULE per model. Returns model -> {config_a, config_b, *_status, baseline, tolerances, rows, rule,
    rule_version, rule_sha256}. `parity` maps model -> metric -> max |CPU - GPU delta| (`parity_max_abs`); without it
    tol is `tolerance` and the report says so. Only `source == "own"` rungs in QUANT_ORDER compete; BF16 and upstream
    rows are never frozen."""
    return {
        model: freeze_model(model, all_scores, jobs, tolerances((parity or {}).get(model), tolerance), n_boot, seed)
        for model in sorted({k.model for k in all_scores})
    }
