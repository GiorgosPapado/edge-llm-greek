"""Per-device ridge predictor of log(TTFT) and log(decode tok/s) (clean-room).

Features: log(params), bits/weight, log(prompt tokens), log(ctx). One model per device; predicting for a device that
was not fitted raises TransferError (plan P3: refit on every new device, never transfer without measuring).
Validation is leave-one-BASE-MODEL-out (LOMO), not random rows: quant variants of one base model are held out
together, otherwise a 4-bit variant is "predicted" from its own 8-bit sibling. Per-fold errors and the worst fold are
reported, and MAPE is shown next to measurement noise (CV), which is a different statistic (see
`leave_one_model_out`).
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from edge_llm.common.report import write_results

FEATURES = ("log_params_b", "bits_per_weight", "log_prompt_tokens", "log_ctx")
MIN_MODELS = 3  # LOMO needs at least 3 distinct models per device (2 train + 1 held out)


class TransferError(RuntimeError):
    """Raised when a prediction is requested for a device the predictor was not fitted on."""


class InsufficientDataError(ValueError):
    """Raised when a device has too few distinct models or rows to fit or validate."""


@dataclass(frozen=True)
class Measurement:
    """One measured row (a median over repeats). `*_cv` is the run-to-run coefficient of variation, if known."""

    device: str
    model: str
    params_b: float  # billions of parameters
    bits_per_weight: float
    prompt_tokens: int
    ctx: int
    ttft_s: float
    decode_tps: float
    ttft_cv: float | None = None
    decode_cv: float | None = None
    ttft_p95_s: float | None = None
    base_model: str | None = None  # family of `model`; quant variants share it. None: `model` is its own group.

    @property
    def group(self) -> str:
        """LOMO group: the base model (quant variants stay together)."""
        return self.base_model or self.model

    def __post_init__(self) -> None:
        for name in ("params_b", "bits_per_weight", "prompt_tokens", "ctx", "ttft_s", "decode_tps"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}")
        for name in ("ttft_cv", "decode_cv"):
            v = getattr(self, name)
            if v is not None and not v >= 0:  # also rejects NaN
                raise ValueError(f"{name} must be >= 0, got {v}")
        if self.ttft_p95_s is not None and not self.ttft_p95_s > 0:
            raise ValueError(f"ttft_p95_s must be positive, got {self.ttft_p95_s}")


def _features(params_b: float, bpw: float, prompt_tokens: float, ctx: float) -> np.ndarray:
    return np.array([math.log(params_b), bpw, math.log(prompt_tokens), math.log(ctx)], dtype=float)


def _design(rows: Sequence[Measurement]) -> np.ndarray:
    return np.vstack([_features(r.params_b, r.bits_per_weight, r.prompt_tokens, r.ctx) for r in rows])


def _ridge(x: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Standardised ridge with unpenalised intercept. Returns (coef_std, intercept, mean, scale)."""
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale = np.where(scale < 1e-12, 1.0, scale)  # constant column: centred to 0, ridge gives it coef 0
    z = (x - mean) / scale
    y_mean = float(y.mean())
    gram = z.T @ z + alpha * np.eye(z.shape[1])
    coef = np.linalg.solve(gram, z.T @ (y - y_mean))
    return coef, y_mean, mean, scale


@dataclass(frozen=True)
class DevicePredictor:
    """Fitted ridge pair for one device, plus the training envelope used to flag extrapolation."""

    device: str
    alpha: float
    ttft: tuple[np.ndarray, float, np.ndarray, np.ndarray]
    decode: tuple[np.ndarray, float, np.ndarray, np.ndarray]
    envelope: dict[str, tuple[float, float]]
    n_rows: int
    n_models: int
    p95_over_p50: float | None = None

    def in_envelope(self, params_b: float, bpw: float, prompt_tokens: float, ctx: float) -> bool:
        """True if every input lies within the min..max seen in training (no extrapolation)."""
        vals = {"params_b": params_b, "bits_per_weight": bpw, "prompt_tokens": prompt_tokens, "ctx": ctx}
        return all(lo <= vals[k] <= hi for k, (lo, hi) in self.envelope.items())

    def predict(self, device: str, params_b: float, bpw: float, prompt_tokens: float, ctx: float) -> dict[str, Any]:
        """Predict TTFT (s) and decode tok/s. Raises TransferError if `device` is not the fitted device."""
        if device != self.device:
            raise TransferError(
                f"predictor was fitted on {self.device!r}, refusing to predict for {device!r}: "
                "measure on the new device and refit"
            )
        if min(params_b, bpw, prompt_tokens, ctx) <= 0:
            raise ValueError("inputs must be positive")
        f = _features(params_b, bpw, prompt_tokens, ctx)

        def apply(m: tuple[np.ndarray, float, np.ndarray, np.ndarray]) -> float:
            coef, intercept, mean, scale = m
            return float(math.exp(intercept + ((f - mean) / scale) @ coef))

        return {
            "ttft_s": apply(self.ttft),
            "decode_tps": apply(self.decode),
            "extrapolated": not self.in_envelope(params_b, bpw, prompt_tokens, ctx),
        }


def estimate_p95_ratio(rows: Sequence[Measurement]) -> float | None:
    """Median of ttft_p95 / ttft_p50 over rows that carry a p95; None if no row does."""
    ratios = [r.ttft_p95_s / r.ttft_s for r in rows if r.ttft_p95_s is not None]
    return float(np.median(ratios)) if ratios else None


def _fit_one(device: str, rows: Sequence[Measurement], alpha: float) -> DevicePredictor:
    n_models = len({r.model for r in rows})
    if n_models < MIN_MODELS:
        raise InsufficientDataError(f"device {device!r}: {n_models} model(s), need >= {MIN_MODELS}")
    x = _design(rows)
    ttft = _ridge(x, np.log([r.ttft_s for r in rows]), alpha)
    decode = _ridge(x, np.log([r.decode_tps for r in rows]), alpha)
    env = {
        "params_b": (min(r.params_b for r in rows), max(r.params_b for r in rows)),
        "bits_per_weight": (min(r.bits_per_weight for r in rows), max(r.bits_per_weight for r in rows)),
        "prompt_tokens": (min(r.prompt_tokens for r in rows), max(r.prompt_tokens for r in rows)),
        "ctx": (min(r.ctx for r in rows), max(r.ctx for r in rows)),
    }
    return DevicePredictor(device, alpha, ttft, decode, env, len(rows), n_models, estimate_p95_ratio(rows))


def fit_predictors(rows: Sequence[Measurement], alpha: float = 1.0) -> dict[str, DevicePredictor]:
    """Fit one predictor per device. Devices with too little data raise InsufficientDataError (never skipped)."""
    if alpha < 0:
        raise ValueError("alpha must be >= 0")
    by_dev: dict[str, list[Measurement]] = defaultdict(list)
    for r in rows:
        by_dev[r.device].append(r)
    if not by_dev:
        raise InsufficientDataError("no measurements")
    return {dev: _fit_one(dev, rs, alpha) for dev, rs in by_dev.items()}


def _ranks(a: np.ndarray) -> np.ndarray:
    """Average ranks (ties share the mean rank)."""
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=float)
    ranks[order] = np.arange(len(a), dtype=float)
    for v in np.unique(a):
        mask = a == v
        if mask.sum() > 1:
            ranks[mask] = ranks[mask].mean()
    return ranks


def spearman(a: Sequence[float], b: Sequence[float]) -> float:
    """Spearman rank correlation; nan if either side is constant or n < 2."""
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if x.size != y.size:
        raise ValueError("length mismatch")
    if x.size < 2:
        return float("nan")
    rx, ry = _ranks(x), _ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def mape(actual: Sequence[float], predicted: Sequence[float]) -> float:
    """Mean absolute percentage error, in percent."""
    a, p = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    if a.size == 0 or a.size != p.size:
        raise ValueError("empty or mismatched inputs")
    return float(np.mean(np.abs(p - a) / np.abs(a)) * 100)


def _median_noise_pct(values: list[float | None]) -> float | None:
    known = [v for v in values if v is not None]
    return float(np.median(known) * 100) if known else None


GAUSSIAN_MAPE_PER_CV = math.sqrt(2 / math.pi)  # E|X - mu| / sd for a normal distribution (~0.80)


def _fold_errors(actual: dict[str, list[float]], pred: dict[str, list[float]]) -> dict[str, float]:
    return {k: mape(actual[k], pred[k]) for k in ("ttft_s", "decode_tps")}


def leave_one_model_out(rows: Sequence[Measurement], device: str, alpha: float = 1.0) -> dict[str, Any]:
    """Leave-one-BASE-MODEL-out CV on one device (all quant variants of the held-out base model are removed).

    Returns, per metric, MAPE (%) and Spearman over all held-out rows plus the median measurement noise (CV, %)
    when rows carry it; and `folds` (one entry per held-out base model with its own MAPE) and `worst_fold` (the
    base model with the largest MAPE per metric). A good pooled MAPE can hide one badly predicted model: read the
    worst fold.

    `error_vs_noise` = MAPE / CV is only a rough ratio. MAPE (mean absolute % error) and CV (std / mean) are
    different statistics: a perfect predictor under Gaussian noise already has MAPE ~ 0.8 x CV, reported as
    `noise_floor_mape_pct` (Gaussian assumption). Compare MAPE with that floor, not with the CV itself.
    """
    dev_rows = [r for r in rows if r.device == device]
    groups = sorted({r.group for r in dev_rows})
    if len(groups) < MIN_MODELS + 1:
        raise InsufficientDataError(
            f"device {device!r}: LOMO needs >= {MIN_MODELS + 1} base models, have {len(groups)}"
        )
    actual: dict[str, list[float]] = {"ttft_s": [], "decode_tps": []}
    pred: dict[str, list[float]] = {"ttft_s": [], "decode_tps": []}
    folds: list[dict[str, Any]] = []
    n_extrapolated = 0
    for held in groups:
        train = [r for r in dev_rows if r.group != held]
        test = [r for r in dev_rows if r.group == held]
        dp = _fit_one(device, train, alpha)
        f_act: dict[str, list[float]] = {"ttft_s": [], "decode_tps": []}
        f_pred: dict[str, list[float]] = {"ttft_s": [], "decode_tps": []}
        n_extra_fold = 0
        for r in test:
            p = dp.predict(device, r.params_b, r.bits_per_weight, r.prompt_tokens, r.ctx)
            n_extra_fold += bool(p["extrapolated"])
            for k, a in (("ttft_s", r.ttft_s), ("decode_tps", r.decode_tps)):
                f_act[k].append(a)
                f_pred[k].append(p[k])
        n_extrapolated += n_extra_fold
        for k in actual:
            actual[k] += f_act[k]
            pred[k] += f_pred[k]
        err = _fold_errors(f_act, f_pred)
        folds.append(
            {
                "held_out": held,
                "n_rows": len(test),
                "n_extrapolated": n_extra_fold,
                "ttft_mape_pct": err["ttft_s"],
                "decode_mape_pct": err["decode_tps"],
            }
        )
    noise = {
        "ttft_s": _median_noise_pct([r.ttft_cv for r in dev_rows]),
        "decode_tps": _median_noise_pct([r.decode_cv for r in dev_rows]),
    }
    out: dict[str, Any] = {
        "device": device,
        "alpha": alpha,
        "n_models": len({r.model for r in dev_rows}),
        "n_base_models": len(groups),
        "n_rows": len(dev_rows),
        "n_heldout_extrapolated": int(n_extrapolated),
        "folds": folds,
    }
    worst: dict[str, dict[str, Any]] = {}
    for k, fold_key in (("ttft_s", "ttft_mape_pct"), ("decode_tps", "decode_mape_pct")):
        w = max(folds, key=lambda f, fk=fold_key: f[fk])
        worst[k] = {"held_out": w["held_out"], "mape_pct": w[fold_key]}
        m = mape(actual[k], pred[k])
        out[k] = {
            "mape_pct": m,
            "spearman": spearman(actual[k], pred[k]),
            "measurement_noise_cv_pct": noise[k],
            "error_vs_noise": (m / noise[k]) if noise[k] else None,
            "noise_floor_mape_pct": (GAUSSIAN_MAPE_PER_CV * noise[k]) if noise[k] is not None else None,
        }
    out["worst_fold"] = worst
    return out


@dataclass
class FitReport:
    """Everything `write_fit_report` needs."""

    cv: list[dict[str, Any]] = field(default_factory=list)
    skipped: dict[str, str] = field(default_factory=dict)


def cross_validate_all(rows: Sequence[Measurement], alpha: float = 1.0) -> FitReport:
    """Leave-one-base-model-out per device; devices with too few base models go to `skipped` with the reason."""
    rep = FitReport()
    for dev in sorted({r.device for r in rows}):
        try:
            rep.cv.append(leave_one_model_out(rows, dev, alpha))
        except InsufficientDataError as e:
            rep.skipped[dev] = str(e)
    return rep


def write_fit_report(
    base_path: Path, report: FitReport, metadata: dict[str, Any], extra_caveats: list[str] | None = None
) -> tuple[Path, Path]:
    """Write the CV report through common/report.py (refuses incomplete metadata)."""
    caveats = [
        "Predictions are per device only; a predictor is never transferred to another device without measuring.",
        "Validation holds out one base model (all its quants) at a time; read the worst fold, not only pooled MAPE. "
        "MAPE and measurement CV are different statistics (a perfect predictor has MAPE ~ 0.8 x CV under Gaussian "
        "noise); the base-model count per device is small, so treat MAPE as indicative.",
    ] + list(extra_caveats or [])
    results = {"leave_one_model_out": report.cv, "skipped_devices": report.skipped}
    return write_results(base_path, results, metadata, caveats)
