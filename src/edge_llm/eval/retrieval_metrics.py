"""Retrieval metrics over ranked chunk ids: recall@k and MRR (clean-room). Unanswerable items are skipped."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np

from edge_llm.common.stats import bootstrap_ci


def recall_at_k(ranked: Sequence[str], gold: Sequence[str], k: int) -> float:
    """Share of distinct gold chunks found in the top k. Raises on k < 1 or empty gold."""
    if k < 1:
        raise ValueError("k must be >= 1")
    gold_set = set(gold)
    if not gold_set:
        raise ValueError("recall needs at least one gold chunk")
    return len(gold_set & set(ranked[:k])) / len(gold_set)


def reciprocal_rank(ranked: Sequence[str], gold: Sequence[str]) -> float:
    """1 / rank of the first gold chunk (1-based); 0.0 when none is retrieved."""
    gold_set = set(gold)
    if not gold_set:
        raise ValueError("reciprocal rank needs at least one gold chunk")
    for pos, cid in enumerate(ranked, start=1):
        if cid in gold_set:
            return 1.0 / pos
    return 0.0


def false_accept_rate(
    best_scores: Mapping[str, float | None], gold: Mapping[str, Sequence[str]], threshold: float
) -> dict[str, float | int | None]:
    """Share of UNANSWERABLE items (empty gold) the not-found gate would let through (score >= threshold).

    `best_scores` maps item id -> the gate score (best dense cosine; None = no hit = correctly refused). Also
    returns the false-reject rate on answerable items, so the threshold trade-off is visible. A rate is None when
    its group is empty. The threshold itself must come from a dev split, never the test split.
    """
    missing = sorted(set(gold) - set(best_scores))
    if missing:
        raise ValueError(f"no gate score for items: {missing[:5]}")
    unans = [i for i, g in gold.items() if not g]
    ans = [i for i, g in gold.items() if g]

    def accepted(i: str) -> bool:
        sc = best_scores[i]
        return sc is not None and sc >= threshold

    fa = sum(accepted(i) for i in unans)
    fr = sum(not accepted(i) for i in ans)
    return {
        "threshold": threshold,
        "false_accept_rate": fa / len(unans) if unans else None,
        "n_unanswerable": len(unans),
        "n_false_accept": fa,
        "false_reject_rate": fr / len(ans) if ans else None,
        "n_answerable": len(ans),
    }


def evaluate_retrieval(
    rankings: Mapping[str, Sequence[str]],
    gold: Mapping[str, Sequence[str]],
    ks: Sequence[int] = (1, 3, 5),
    seed: int = 0,
    best_scores: Mapping[str, float | None] | None = None,
    gate_threshold: float | None = None,
) -> dict[str, dict[str, float]]:
    """Mean recall@k and MRR with bootstrap CIs over items that have gold chunks.

    `rankings` and `gold` must cover exactly the same item ids (a missing ranking is an error, not a silent 0).
    Items whose gold is empty (unanswerable) are excluded from recall/MRR. Each metric is
    {'mean','lower','upper','n'}. With `best_scores` and `gate_threshold`, the result also has a `gate` entry
    (see `false_accept_rate`).
    """
    if set(rankings) != set(gold):
        raise ValueError(
            f"ranking ids != gold ids: missing rankings {sorted(set(gold) - set(rankings))[:5]}, "
            f"unknown rankings {sorted(set(rankings) - set(gold))[:5]}"
        )
    if (best_scores is None) != (gate_threshold is None):
        raise ValueError("best_scores and gate_threshold go together")
    ids = sorted(i for i, g in gold.items() if g)
    if not ids:
        raise ValueError("no answerable items to score")
    out: dict[str, dict[str, float]] = {}
    series: dict[str, list[float]] = {
        f"recall@{k}": [recall_at_k(rankings[i], gold[i], k) for i in ids] for k in ks
    }
    series["mrr"] = [reciprocal_rank(rankings[i], gold[i]) for i in ids]
    for name, vals in series.items():
        mean, lo, hi = bootstrap_ci(vals, seed=seed)
        out[name] = {"mean": mean, "lower": lo, "upper": hi, "n": len(vals)}
    if best_scores is not None and gate_threshold is not None:
        out["gate"] = false_accept_rate(best_scores, gold, gate_threshold)  # type: ignore[assignment]
    return out


# --- gate-score separability: ROC AUC, threshold sweep, operating point, cluster bootstrap -----------------------
# Orientation: a HIGH score means "answerable" (the gate accepts score >= threshold). The positive class of the
# separation task is the answerable question, so AUC = P(score_in_corpus > score_out_of_corpus), ties count 1/2.
# A missing score (None / NaN) means "no hit" and ranks below every real score (the gate refuses it).


def as_scores(values: Sequence[float | None]) -> np.ndarray:
    """Float array with None and NaN mapped to -inf (no hit = lowest possible score)."""
    out = np.array([-math.inf if v is None or (isinstance(v, float) and math.isnan(v)) else v for v in values],
                   dtype=float)
    return out


def _auc_arrays(pos: np.ndarray, neg: np.ndarray) -> float | None:
    if pos.size == 0 or neg.size == 0:
        return None
    srt = np.sort(neg)
    below = np.searchsorted(srt, pos, side="left")
    upto = np.searchsorted(srt, pos, side="right")
    return float((below + 0.5 * (upto - below)).sum() / (pos.size * neg.size))


def roc_auc(in_scores: Sequence[float | None], out_scores: Sequence[float | None]) -> float | None:
    """P(in-corpus score > out-of-corpus score) + 0.5 * P(tie). None when either group is empty (never 0.0)."""
    return _auc_arrays(as_scores(in_scores), as_scores(out_scores))


def threshold_sweep(
    in_scores: Sequence[float | None], out_scores: Sequence[float | None], thresholds: Sequence[float]
) -> list[dict[str, float | int | None]]:
    """False-reject rate (in-corpus below threshold) and false-accept rate (out-of-corpus at or above) per threshold.

    Rates are None for an empty group. A missing score is always rejected, whatever the threshold.
    """
    a, b = as_scores(in_scores), as_scores(out_scores)
    rows: list[dict[str, float | int | None]] = []
    for t in thresholds:
        fr = int((a < t).sum())
        fa = int((b >= t).sum())
        rows.append({
            "threshold": float(t),
            "false_reject_rate": fr / a.size if a.size else None, "n_false_reject": fr, "n_in_corpus": int(a.size),
            "false_accept_rate": fa / b.size if b.size else None, "n_false_accept": fa, "n_out_of_corpus": int(b.size),
        })
    return rows


def pick_threshold_at_frr(
    in_scores: Sequence[float | None], out_scores: Sequence[float | None], max_frr: float
) -> dict[str, float | int | None] | None:
    """Highest threshold whose false-reject rate on in-corpus scores is <= ``max_frr`` (so false accepts are minimal).

    The threshold is an observed in-corpus score (the gate accepts score >= threshold). Returns the sweep row
    (see `threshold_sweep`) or None when there are no in-corpus scores or none is a real score. Choose this on a
    dev split only.
    """
    if not 0 <= max_frr <= 1:
        raise ValueError("max_frr must be in [0, 1]")
    a = as_scores(in_scores)
    real = np.unique(a[np.isfinite(a)])
    if real.size == 0:
        return None
    for t in real[::-1]:
        if (a < t).sum() / a.size <= max_frr:
            return threshold_sweep(in_scores, out_scores, [float(t)])[0]
    return None  # even the lowest observed score rejects too many (missing scores alone exceed max_frr)


def cluster_bootstrap_auc(
    scores: Mapping[str, Sequence[float | None]], answerable: Sequence[bool], clusters: Sequence[str],
    baseline: str | None = None, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0,
) -> dict[str, dict[str, object]]:
    """AUC per named score with a cluster bootstrap CI, plus paired AUC deltas against ``baseline``.

    Whole clusters (gold passage for answerable items, topic group for out-of-corpus items) are resampled with
    replacement within each class, so correlated questions do not make the interval too narrow. Cluster ids must
    not be shared between the two classes. The same resample feeds every score, so deltas are paired. Each entry:
    {'auc', 'ci95', 'n_in_corpus', 'n_out_of_corpus'} and, for non-baseline scores, 'delta_vs_baseline' =
    {'delta', 'ci95', 'excludes_zero'}. An AUC is None when a class is empty.
    """
    n = len(answerable)
    if len(clusters) != n or any(len(v) != n for v in scores.values()):
        raise ValueError("scores, answerable and clusters must have the same length")
    if baseline is not None and baseline not in scores:
        raise ValueError(f"unknown baseline {baseline!r}")
    arr = {k: as_scores(v) for k, v in scores.items()}
    ans = np.asarray(answerable, dtype=bool)
    groups: dict[bool, dict[str, list[int]]] = {True: {}, False: {}}
    for i, (c, a) in enumerate(zip(clusters, ans, strict=True)):
        if c in groups[not a]:
            raise ValueError(f"cluster {c!r} appears in both classes")
        groups[bool(a)].setdefault(c, []).append(i)
    pos_cl = [np.asarray(v) for _, v in sorted(groups[True].items())]
    neg_cl = [np.asarray(v) for _, v in sorted(groups[False].items())]
    point = {k: _auc_arrays(v[ans], v[~ans]) for k, v in arr.items()}
    result: dict[str, dict[str, object]] = {
        k: {"auc": point[k], "ci95": None, "n_in_corpus": int(ans.sum()), "n_out_of_corpus": int((~ans).sum())}
        for k in arr
    }
    if not pos_cl or not neg_cl:
        return result
    rng = np.random.default_rng(seed)
    draws: dict[str, list[float]] = {k: [] for k in arr}
    for _ in range(n_boot):
        pi = np.concatenate([pos_cl[j] for j in rng.integers(0, len(pos_cl), len(pos_cl))])
        ni = np.concatenate([neg_cl[j] for j in rng.integers(0, len(neg_cl), len(neg_cl))])
        for k, v in arr.items():
            draws[k].append(_auc_arrays(v[pi], v[ni]))  # type: ignore[arg-type]
    lo_q, hi_q = 100 * alpha / 2, 100 * (1 - alpha / 2)
    for k, d in draws.items():
        lo, hi = np.percentile(d, [lo_q, hi_q])
        result[k]["ci95"] = [float(lo), float(hi)]
        if baseline is not None and k != baseline:
            diff = np.asarray(d) - np.asarray(draws[baseline])
            dlo, dhi = np.percentile(diff, [lo_q, hi_q])
            result[k]["delta_vs_baseline"] = {
                "delta": float(point[k] - point[baseline]),  # type: ignore[operator]
                "ci95": [float(dlo), float(dhi)], "excludes_zero": bool(dlo > 0 or dhi < 0),
            }
    return result
