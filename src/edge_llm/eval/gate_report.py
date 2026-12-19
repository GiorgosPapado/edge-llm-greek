"""Gate calibration analysis over per-question score records (pure: no model, no files, no clock).

A record is a dict with: qid, set ('in' answerable | 'out' out-of-corpus), language, cluster (gold passage id or topic
group; ids must differ between the two sets), S1, S2, S3 (floats or None) and bm25 (float). Positive class of the
gate task is 'out' (refuse); a score is high when the question looks answerable, and the gate accepts score >= t.

Protocol (docs/plans/PLAN_rag-gate-calibration.md, P1): split by cluster into dev/test; choose the score and the
threshold on dev only; evaluate the chosen config on test once (the caller records that in the ledger). The
descriptive sections use all items but nothing is chosen from them.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from edge_llm.eval.answer_metrics import cluster_bootstrap_ci
from edge_llm.eval.gate_study import keep_complex_score, s4_scores, split_clusters
from edge_llm.eval.retrieval_metrics import (
    as_scores,
    cluster_bootstrap_auc,
    pick_threshold_at_frr,
    roc_auc,
    threshold_sweep,
)

PLACEHOLDER_THRESHOLD = 0.3
SCORES = ("S1", "S2", "S3", "S4")
FEATURES = ("S1", "S2", "S3", "bm25")
LANGUAGES = ("el", "el_informal", "en", "greeklish")
MIN_TEST_AUC_LOWER = 0.8  # plan: proposed minimum CI lower bound to accept any gate (owner to confirm)


def r4(x: float | None) -> float | None:
    """Round for reports; None stays None."""
    return None if x is None else round(float(x), 4)


def dist_stats(values: Sequence[float | None]) -> dict[str, Any] | None:
    """n, min, p5, p25, median, p75, p95, max of the real scores (None entries counted as n_missing); None if empty."""
    real = [v for v in values if v is not None]
    if not real:
        return None
    q = np.percentile(np.asarray(real, dtype=float), [0, 5, 25, 50, 75, 95, 100])
    keys = ("min", "p5", "p25", "median", "p75", "p95", "max")
    return {"n": len(real), "n_missing": len(values) - len(real), **{k: r4(v) for k, v in zip(keys, q, strict=True)}}


def _col(recs: Sequence[dict], key: str) -> list[float | None]:
    return [r[key] for r in recs]


def split_records(recs: Sequence[dict], dev_fraction: float, seed: int) -> tuple[list[dict], list[dict]]:
    """Dev/test by cluster, each class split separately (a gold passage or topic group never straddles)."""
    side: dict[str, str] = {}
    for cls in ("in", "out"):
        side.update(split_clusters([r["cluster"] for r in recs if r["set"] == cls], dev_fraction, seed))
    return ([r for r in recs if side[r["cluster"]] == "dev"], [r for r in recs if side[r["cluster"]] == "test"])


def add_s4(dev: list[dict], test: list[dict], seed: int) -> None:
    """Add S4 (logit of S1 + best BM25, ridge logistic fitted on dev with grouped folds) to every record, in place."""
    def feats(rs: Sequence[dict]) -> np.ndarray:
        return np.array([[as_scores([r["S1"]])[0], r["bm25"]] for r in rs], dtype=float)

    y = np.array([1.0 if r["set"] == "in" else 0.0 for r in dev])
    k = min(5, len({r["cluster"] for r in dev}))
    dev_s4, test_s4 = s4_scores(feats(dev), y, [r["cluster"] for r in dev], feats(test), k=k, seed=seed)
    for r, v in zip(dev, dev_s4, strict=True):
        r["S4"] = float(v)
    for r, v in zip(test, test_s4, strict=True):
        r["S4"] = float(v)


def _split(recs: Sequence[dict], key: str) -> tuple[list[float | None], list[float | None]]:
    return _col([r for r in recs if r["set"] == "in"], key), _col([r for r in recs if r["set"] == "out"], key)


def auc_report(recs: Sequence[dict], names: Sequence[str], n_boot: int, seed: int) -> dict[str, Any]:
    """Cluster-bootstrap AUC per score and paired deltas against S1 (rounded for the report)."""
    out = cluster_bootstrap_auc(
        {n: _col(recs, n) for n in names}, [r["set"] == "in" for r in recs], [r["cluster"] for r in recs],
        baseline="S1", n_boot=n_boot, seed=seed,
    )
    rounded: dict[str, Any] = {}
    for n, v in out.items():
        row = {"auc": r4(v["auc"]), "ci95": [r4(x) for x in v["ci95"]] if v["ci95"] else None,
               "n_in_corpus": v["n_in_corpus"], "n_out_of_corpus": v["n_out_of_corpus"]}
        if "delta_vs_baseline" in v:
            d = v["delta_vs_baseline"]
            row["delta_vs_S1"] = {"delta": r4(d["delta"]), "ci95": [r4(x) for x in d["ci95"]],
                                  "excludes_zero": d["excludes_zero"]}
        rounded[n] = row
    return rounded


def rate_ci(flags: Sequence[bool], clusters: Sequence[str], n_boot: int, seed: int) -> dict[str, Any] | None:
    """Share of True with a cluster-bootstrap 95% CI; None for an empty group."""
    if not flags:
        return None
    mean, lo, hi = cluster_bootstrap_ci([1.0 if f else 0.0 for f in flags], list(clusters), n_boot=n_boot, seed=seed)
    return {"value": r4(mean), "ci95": [r4(lo), r4(hi)], "n": len(flags), "n_clusters": len(set(clusters))}


def gate_rates(recs: Sequence[dict], key: str, threshold: float, n_boot: int, seed: int) -> dict[str, Any]:
    """FAR (out-of-corpus accepted) and FRR (answerable refused) at ``threshold``, with cluster CIs."""
    ins = [r for r in recs if r["set"] == "in"]
    outs = [r for r in recs if r["set"] == "out"]
    return {
        "threshold": r4(threshold),
        "false_accept_rate": rate_ci([_accepted(r, key, threshold) for r in outs], [r["cluster"] for r in outs],
                                     n_boot, seed),
        "false_reject_rate": rate_ci([not _accepted(r, key, threshold) for r in ins], [r["cluster"] for r in ins],
                                     n_boot, seed),
    }


def _accepted(r: dict, key: str, threshold: float) -> bool:
    s = r[key]
    return s is not None and s >= threshold


KINDS = ("near_domain", "off_domain", "chitchat")  # out-of-corpus question kinds


def far_by_kind(recs: Sequence[dict], key: str, threshold: float, n_boot: int, seed: int) -> dict[str, Any]:
    """False-accept rate (with cluster CI) of out-of-corpus questions per kind: near-domain, off-domain, chitchat."""
    out: dict[str, Any] = {"threshold": r4(threshold)}
    for kind in KINDS:
        sub = [r for r in recs if r["set"] == "out" and r["kind"] == kind]
        out[kind] = rate_ci([_accepted(r, key, threshold) for r in sub], [r["cluster"] for r in sub], n_boot, seed)
    return out


def per_language_rates(recs: Sequence[dict], key: str, threshold: float, n_boot: int, seed: int) -> dict[str, Any]:
    """`gate_rates` per language (the four script variants)."""
    return {lang: gate_rates([r for r in recs if r["language"] == lang], key, threshold, n_boot, seed)
            for lang in LANGUAGES}


def distributions(recs: Sequence[dict]) -> dict[str, Any]:
    """Per feature, set and language score statistics, plus an 'all' row (descriptive, all items)."""
    out: dict[str, Any] = {}
    for feat in FEATURES:
        out[feat] = {}
        for cls in ("in", "out"):
            rows = {lang: dist_stats([r[feat] for r in recs if r["set"] == cls and r["language"] == lang])
                    for lang in LANGUAGES}
            rows["all"] = dist_stats([r[feat] for r in recs if r["set"] == cls])
            out[feat][cls] = rows
    return out


def band_test(recs: Sequence[dict]) -> dict[str, Any]:
    """Tests the 'compressed high band' hypothesis on S1 and what the 0.3 placeholder gate does (all items)."""
    ins, outs = _split(recs, "S1")
    out_real = [v for v in outs if v is not None]
    in_real = [v for v in ins if v is not None]
    return {
        "placeholder_threshold": PLACEHOLDER_THRESHOLD,
        "out_of_corpus_S1_min": r4(min(out_real)) if out_real else None,
        "in_corpus_S1_min": r4(min(in_real)) if in_real else None,
        "out_of_corpus_refused_by_placeholder": sum(1 for v in outs if v is None or v < PLACEHOLDER_THRESHOLD),
        "in_corpus_refused_by_placeholder": sum(1 for v in ins if v is None or v < PLACEHOLDER_THRESHOLD),
        "n_out_of_corpus": len(outs), "n_in_corpus": len(ins),
        "all_items_S1_range": [r4(min(out_real + in_real)), r4(max(out_real + in_real))] if recs else None,
        "overlap_of_central_90pct": _overlap(ins, outs),
    }


def _overlap(ins: Sequence[float | None], outs: Sequence[float | None]) -> dict[str, Any] | None:
    a, b = [v for v in ins if v is not None], [v for v in outs if v is not None]
    if not a or not b:
        return None
    ia, ib = np.percentile(a, [5, 95]), np.percentile(b, [5, 95])
    lo, hi = max(ia[0], ib[0]), min(ia[1], ib[1])
    return {"in_p5_p95": [r4(ia[0]), r4(ia[1])], "out_p5_p95": [r4(ib[0]), r4(ib[1])],
            "intersection": [r4(lo), r4(hi)] if lo <= hi else None}


def curve(recs: Sequence[dict], key: str, grid: Sequence[float]) -> list[dict[str, Any]]:
    """FRR/FAR at each threshold of ``grid`` (rounded; counts included)."""
    ins, outs = _split(recs, key)
    rows = threshold_sweep(ins, outs, grid)
    return [{**row, "threshold": r4(row["threshold"]), "false_reject_rate": r4(row["false_reject_rate"]),
             "false_accept_rate": r4(row["false_accept_rate"])} for row in rows]


def grid_for(recs: Sequence[dict], key: str, n: int = 41) -> list[float]:
    """Evenly spaced thresholds over the observed range of a score (a display grid, not a selection)."""
    vals = [r[key] for r in recs if r[key] is not None]
    lo, hi = min(vals), max(vals)
    if key == "S1":  # 0.01 steps: readable and comparable with the 0.3 placeholder
        return [round(x, 2) for x in np.arange(np.floor(lo * 100) / 100, hi + 0.0101, 0.01)]
    return [float(x) for x in np.linspace(lo, hi, n)]


def dev_operating_points(dev: Sequence[dict], max_frr: float) -> dict[str, Any]:
    """Per score: the dev threshold at FRR <= max_frr and the dev rates there (None when none exists)."""
    out: dict[str, Any] = {}
    for name in SCORES:
        ins, outs = _split(dev, name)
        out[name] = pick_threshold_at_frr(ins, outs, max_frr)
    return out


def select_score(dev_auc: dict[str, Any], dev_ops: dict[str, Any]) -> dict[str, Any]:
    """Apply the keep rule to S2/S3/S4 against S1 on dev; returns the kept score and the evidence per candidate."""
    far_s1 = dev_ops["S1"]["false_accept_rate"] if dev_ops["S1"] else None
    verdicts: dict[str, Any] = {}
    for name in ("S2", "S3", "S4"):
        op = dev_ops[name]
        far = op["false_accept_rate"] if op else None
        verdicts[name] = {
            "dev_auc_delta_vs_S1": dev_auc[name].get("delta_vs_S1"), "dev_far": r4(far), "dev_far_S1": r4(far_s1),
            "kept": keep_complex_score(dev_auc[name].get("delta_vs_S1"), far, far_s1),
        }
    kept = [n for n, v in verdicts.items() if v["kept"]]
    best = max(kept, key=lambda n: dev_auc[n]["auc"]) if kept else "S1"
    return {"kept": best, "candidates": verdicts}


def special_items(recs: Sequence[dict], thresholds: dict[str, float], phone_qid: str, gold_ids: dict[str, str]) -> list:
    """Scores and gate decisions for the phone query and the questions whose gold is syn-002 / syn-041."""
    rows = []
    for r in recs:
        tag = "phone_query" if r["qid"] == phone_qid else gold_ids.get(r["qid"])
        if tag is None:
            continue
        rows.append({
            "tag": tag, "qid": r["qid"], "language": r["language"], "question": r["text"],
            "S1": r4(r["S1"]), "S2": r4(r["S2"]), "S3": r4(r["S3"]),
            "decision": {k: ("answer" if r["S1"] is not None and r["S1"] >= t else "refuse")
                         for k, t in thresholds.items()},
        })
    return rows


def evaluate_split(recs: Sequence[dict], chosen: str, thresholds: dict[str, float], n_boot: int, seed: int) -> dict:
    """Everything reported on one split for a frozen config: AUCs, rates of every score at its dev threshold, the
    chosen score per language, placeholder 0.3 and always-answer baselines."""
    ins, outs = _split(recs, "S1")
    return {
        "n_in_corpus": len(ins), "n_out_of_corpus": len(outs),
        "auc": auc_report(recs, SCORES, n_boot, seed),
        "at_dev_threshold": {n: gate_rates(recs, n, thresholds[n], n_boot, seed) for n in SCORES if n in thresholds},
        "chosen_score_per_language": per_language_rates(recs, chosen, thresholds[chosen], n_boot, seed),
        "placeholder_0.3": gate_rates(recs, "S1", PLACEHOLDER_THRESHOLD, n_boot, seed),
        "always_answer": {"false_accept_rate": 1.0 if outs else None, "false_reject_rate": 0.0 if ins else None},
        "share_S1_within_0.01_of_threshold": r4(_near(recs, thresholds["S1"])),
    }


def _near(recs: Sequence[dict], t: float, width: float = 0.01) -> float | None:
    vals = [r["S1"] for r in recs if r["S1"] is not None]
    return sum(abs(v - t) <= width for v in vals) / len(vals) if vals else None


def all_items_auc(recs: Sequence[dict], n_boot: int, seed: int) -> dict[str, Any]:
    """Descriptive AUC of S1-S3 over all items (no S4: it needs a fit)."""
    return auc_report(recs, SCORES[:3], n_boot, seed)


def s1_auc_by_language(recs: Sequence[dict], n_boot: int, seed: int) -> dict[str, Any]:
    """Descriptive S1 AUC per language (all items): in-corpus vs out-of-corpus of the same script variant."""
    out: dict[str, Any] = {}
    for lang in LANGUAGES:
        sub = [r for r in recs if r["language"] == lang]
        if not any(r["set"] == "in" for r in sub) or not any(r["set"] == "out" for r in sub):
            out[lang] = None
            continue
        out[lang] = auc_report(sub, ("S1",), n_boot, seed)["S1"]
        out[lang]["point_auc_check"] = r4(roc_auc(*_split(sub, "S1")))
    return out
