"""Descriptive statistics and a seeded percentile bootstrap (clean-room)."""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolation percentile, q in [0, 100] (numpy default method)."""
    if len(values) == 0:
        raise ValueError("percentile of empty sequence")
    if not 0 <= q <= 100:
        raise ValueError("q must be in [0, 100]")
    return float(np.percentile(np.asarray(values, dtype=float), q))


def iqr(values: Sequence[float]) -> float:
    """Inter-quartile range (p75 - p25)."""
    return percentile(values, 75) - percentile(values, 25)


def latency_stats(samples: Sequence[float]) -> dict[str, float]:
    """Summary of timing samples in their own unit: n, mean, median, p95, iqr, min, max, std (population)."""
    if len(samples) == 0:
        raise ValueError("no samples")
    a = np.asarray(samples, dtype=float)
    return {
        "n": int(a.size),
        "mean": float(a.mean()),
        "median": percentile(a, 50),
        "p95": percentile(a, 95),
        "iqr": iqr(a),
        "min": float(a.min()),
        "max": float(a.max()),
        "std": float(a.std()),
    }


def coefficient_of_variation(samples: Sequence[float]) -> float:
    """std / mean (population std); used for gate G2 across launches. Raises on zero mean."""
    a = np.asarray(samples, dtype=float)
    if a.size == 0:
        raise ValueError("no samples")
    if a.mean() == 0:
        raise ValueError("mean is zero")
    return float(a.std() / abs(a.mean()))


def bootstrap_ci(
    values: Sequence[float],
    stat: Callable[[np.ndarray], float] = np.mean,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Percentile bootstrap CI. Returns (point_estimate, lower, upper) for `stat` at level 1 - alpha.

    Resamples with replacement using a seeded generator, so results are reproducible. With n < 2 the interval
    is degenerate (lower == upper == point) and the caller should say so.
    """
    a = np.asarray(values, dtype=float)
    if a.size == 0:
        raise ValueError("no values")
    if not 0 < alpha < 1 or n_boot < 1:
        raise ValueError("bad alpha or n_boot")
    point = float(stat(a))
    if a.size < 2:
        return point, point, point
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, a.size, size=(n_boot, a.size))
    boots = np.array([stat(a[row]) for row in idx])
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return point, float(lo), float(hi)


def ci_half_width(lower: float, upper: float) -> float:
    """Half-width of an interval."""
    if math.isnan(lower) or math.isnan(upper):
        raise ValueError("nan bound")
    return (upper - lower) / 2
