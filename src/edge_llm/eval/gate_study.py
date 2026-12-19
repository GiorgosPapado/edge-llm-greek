"""Pure analysis helpers for the not-found gate calibration (no model, no I/O).

Grouped dev/test split, grouped folds, a ridge logistic regression for the dense+BM25 score S4, and the rule for
keeping a more complex score. Everything is seeded and deterministic. See tools/gate_calibration.py for the study.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def split_clusters(clusters: Sequence[str], dev_fraction: float = 0.6, seed: int = 0) -> dict[str, str]:
    """Assign every distinct cluster id to 'dev' or 'test' (seeded shuffle of the sorted ids).

    Pass the clusters of ONE class (gold passage ids, or topic groups) so each class is split on its own and a
    cluster never straddles the split. At least one cluster goes to each side when there are two or more.
    """
    if not 0 < dev_fraction < 1:
        raise ValueError("dev_fraction must be in (0, 1)")
    ids = sorted(set(clusters))
    order = np.random.default_rng(seed).permutation(len(ids))
    n_dev = min(max(1, round(dev_fraction * len(ids))), max(1, len(ids) - 1)) if len(ids) > 1 else len(ids)
    dev = {ids[i] for i in order[:n_dev]}
    return {c: ("dev" if c in dev else "test") for c in ids}


def grouped_folds(clusters: Sequence[str], k: int = 5, seed: int = 0) -> list[int]:
    """Fold index (0..k-1) per item; all items of a cluster share a fold. Needs at least k distinct clusters."""
    ids = sorted(set(clusters))
    if k < 2 or len(ids) < k:
        raise ValueError("need k >= 2 and at least k clusters")
    order = np.random.default_rng(seed).permutation(len(ids))
    fold_of = {ids[j]: pos % k for pos, j in enumerate(order)}
    return [fold_of[c] for c in clusters]


def standardise(x: np.ndarray, mean: np.ndarray | None = None, std: np.ndarray | None = None):
    """Column-wise z-scoring; mean/std come from the training rows when given. Zero spread columns get std 1."""
    mean = x.mean(axis=0) if mean is None else mean
    std = x.std(axis=0) if std is None else std
    std = np.where(std < 1e-12, 1.0, std)
    return (x - mean) / std, mean, std


def fit_logistic(x: np.ndarray, y: np.ndarray, l2: float = 1.0, iters: int = 100) -> tuple[np.ndarray, float]:
    """Ridge logistic regression by Newton steps (intercept unpenalised). x [n, d] standardised, y in {0, 1}."""
    n, d = x.shape
    w, b = np.zeros(d), 0.0
    for _ in range(iters):
        z = np.clip(x @ w + b, -30, 30)
        p = 1.0 / (1.0 + np.exp(-z))
        grad_w = x.T @ (p - y) + l2 * w
        grad_b = float((p - y).sum())
        s = np.maximum(p * (1 - p), 1e-9)
        h = np.zeros((d + 1, d + 1))
        h[:d, :d] = (x * s[:, None]).T @ x + l2 * np.eye(d)
        h[:d, d] = h[d, :d] = (x * s[:, None]).sum(axis=0)
        h[d, d] = s.sum()
        step = np.linalg.solve(h, np.concatenate([grad_w, [grad_b]]))
        w, b = w - step[:d], b - float(step[d])
        if np.abs(step).max() < 1e-8:
            break
    return w, b


def s4_scores(
    dev_x: np.ndarray, dev_y: np.ndarray, dev_clusters: Sequence[str], test_x: np.ndarray, k: int = 5, seed: int = 0,
    l2: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """S4 logit scores: out-of-fold on dev (grouped folds, no row scored by a model that saw its cluster), and
    on test from a model fitted on all of dev. Features are standardised with training-row statistics only."""
    folds = np.asarray(grouped_folds(dev_clusters, k, seed))
    dev_out = np.zeros(len(dev_x))
    for f in range(k):
        tr, te = folds != f, folds == f
        xs, mu, sd = standardise(dev_x[tr])
        w, b = fit_logistic(xs, dev_y[tr], l2)
        dev_out[te] = standardise(dev_x[te], mu, sd)[0] @ w + b
    xs, mu, sd = standardise(dev_x)
    w, b = fit_logistic(xs, dev_y, l2)
    return dev_out, standardise(test_x, mu, sd)[0] @ w + b


def keep_complex_score(
    delta_vs_s1: dict[str, object] | None, far_complex: float | None, far_s1: float | None
) -> bool:
    """Plan rule: keep a more complex score only if its paired AUC gain over S1 has a CI above 0 AND it lowers the
    false-accept rate at the chosen operating point. Missing numbers mean no."""
    if not delta_vs_s1 or far_complex is None or far_s1 is None:
        return False
    lo = delta_vs_s1["ci95"][0]  # type: ignore[index]
    return bool(lo > 0 and far_complex < far_s1)
