"""Export fitted predictors + candidates + tiers as the catalog JSON the Dart `CandidateCatalog` reads (clean-room).

Schema (see app/lib/device/recommender.dart): `synthetic`, `candidates[]` (model, quant, params_b, bits_per_weight,
n_layers, n_kv_heads, head_dim, kv_bits, quality, download_gb), `tiers[]` (name, device, ram_gb, p95_over_p50,
envelope{params_b,bits_per_weight,prompt_tokens,ctx -> [lo, hi]}, ttft/decode{intercept, coef, mean, scale}).
Extra keys (`metadata`, `budget`, `caveats`) are ignored by Dart and carry the reporting metadata.

Refusals (fail closed): a candidate without a quality score; a tier whose device has no predictor; and, for data that
is not synthetic, a predictor fitted on fewer than MIN_REAL_BASE_MODELS base models. `synthetic` is true exactly when
measurement_kind is the stub kind; everything the exporter writes is a prediction, never a measurement.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from edge_llm.predictor.fit import DevicePredictor, Measurement
from edge_llm.predictor.select import Budget, Candidate, Tier

MIN_REAL_BASE_MODELS = 4
STUB_KIND = "stub_backend"
_MEASUREMENT_KINDS = ("phone", "desktop_proxy", "stub_backend", "vendor_reported")
_META_REQUIRED = ("measurement_kind", "device", "fit_date", "git_sha")


class ExportError(ValueError):
    """Raised when the catalog would be unsafe or incomplete; nothing is written."""


def count_base_models(rows: Sequence[Measurement]) -> dict[str, int]:
    """Distinct base models per device (quant variants of one base model count once)."""
    out: dict[str, set[str]] = {}
    for r in rows:
        out.setdefault(r.device, set()).add(r.group)
    return {d: len(s) for d, s in out.items()}


def _floats(values: Sequence[float], what: str) -> list[float]:
    out = [float(v) for v in values]
    if not all(math.isfinite(v) for v in out):
        raise ExportError(f"non-finite value in {what}")
    return out


def _model_json(m: tuple[Any, float, Any, Any], what: str) -> dict[str, Any]:
    coef, intercept, mean, scale = m
    return {
        "intercept": _floats([intercept], what)[0],
        "coef": _floats(coef, what),
        "mean": _floats(mean, what),
        "scale": _floats(scale, what),
    }


def _candidate_json(c: Candidate, quant: str) -> dict[str, Any]:
    if c.quality is None or not math.isfinite(c.quality):
        raise ExportError(f"candidate {c.name!r} has no quality score; refusing to export it")
    if not quant:
        raise ExportError(f"candidate {c.name!r} has no quant label")
    out: dict[str, Any] = {
        "model": c.name,
        "quant": quant,
        "params_b": c.params_b,
        "bits_per_weight": c.bits_per_weight,
        "n_layers": c.n_layers,
        "n_kv_heads": c.n_kv_heads,
        "head_dim": c.head_dim,
        "kv_bits": c.kv_bits,
        "quality": c.quality,
    }
    if c.download_gb is not None:
        out["download_gb"] = c.download_gb
    return out


def _check_metadata(meta: Mapping[str, Any]) -> None:
    missing = [k for k in _META_REQUIRED if not str(meta.get(k, "")).strip()]
    if missing:
        raise ExportError(f"missing metadata fields: {missing}")
    if meta["measurement_kind"] not in _MEASUREMENT_KINDS:
        raise ExportError(f"measurement_kind must be one of {_MEASUREMENT_KINDS}")


def _tier_json(
    t: Tier, p: DevicePredictor | None, n_base: Mapping[str, int], synthetic: bool
) -> dict[str, Any]:
    if p is None or p.device != t.device:
        raise ExportError(f"tier {t.name!r}: no predictor fitted for device {t.device!r}")
    have = n_base.get(t.device)
    if have is None:
        raise ExportError(f"tier {t.name!r}: base-model count for {t.device!r} not given")
    if not synthetic and have < MIN_REAL_BASE_MODELS:
        raise ExportError(
            f"tier {t.name!r}: predictor for {t.device!r} fitted on {have} base model(s); "
            f"need >= {MIN_REAL_BASE_MODELS} to export as real"
        )
    return {
        "name": t.name,
        "device": t.device,
        "ram_gb": t.ram_gb,
        "p95_over_p50": p.p95_over_p50,
        "n_base_models": have,
        "envelope": {k: _floats(v, "envelope") for k, v in p.envelope.items()},
        "ttft": _model_json(p.ttft, "ttft"),
        "decode": _model_json(p.decode, "decode"),
    }


def build_catalog(
    predictors: Mapping[str, DevicePredictor],
    candidates: Sequence[Candidate],
    tiers: Sequence[Tier],
    budget: Budget,
    *,
    quants: Mapping[str, str],
    metadata: Mapping[str, Any],
    n_base_models: Mapping[str, int],
    caveats: Sequence[str] = (),
) -> dict[str, Any]:
    """Build the catalog dict. Raises ExportError rather than emit anything unsafe."""
    _check_metadata(metadata)
    if not candidates or not tiers:
        raise ExportError("need at least one candidate and one tier")
    synthetic = metadata["measurement_kind"] == STUB_KIND
    cands = [_candidate_json(c, quants.get(c.name, "")) for c in candidates]
    ids = [f"{c['model']}-{c['quant']}" for c in cands]
    if len(set(ids)) != len(ids):
        raise ExportError("duplicate candidate ids (model-quant)")
    tier_json = [_tier_json(t, predictors.get(t.device), n_base_models, synthetic) for t in tiers]
    notes = [
        "Predictions from a per-device ridge fit, not measurements; verify with a sustained run.",
        "Tier coefficients apply only to the device they were fitted on.",
        *caveats,
    ]
    if synthetic:
        notes.append("SYNTHETIC: stub data, not a measurement and not a phone result.")
    elif metadata["measurement_kind"] == "desktop_proxy":
        notes.append("Desktop proxy data: not a phone measurement.")
    return {
        "synthetic": synthetic,
        "metadata": dict(metadata),
        "caveats": notes,
        "budget": asdict(budget),
        "candidates": cands,
        "tiers": tier_json,
    }


def write_catalog(path: Path, catalog: Mapping[str, Any]) -> Path:
    """Write the catalog as UTF-8 JSON (NaN/inf are rejected)."""
    try:
        text = json.dumps(catalog, indent=2, ensure_ascii=False, allow_nan=False)
    except ValueError as e:
        raise ExportError(f"catalog is not valid JSON: {e}") from e
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")
    return path
