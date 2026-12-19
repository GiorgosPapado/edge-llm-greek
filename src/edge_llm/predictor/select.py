"""Pick the best candidate that fits the budgets, per tier (clean-room).

Budgets (plan Q2, accepted): peak RSS <= 40% of RAM, TTFT p50 <= 4 s and p95 <= 8 s at a 2k-token prompt,
sustained decode >= 8 tok/s. The safety margin inflates predicted RAM and TTFT and deflates predicted decode speed;
it must be justified by the P3 sustained runs (a short probe cannot see thermal throttling).

Boundary rule: budgets are inclusive. A value exactly AT a limit passes (RAM <= fraction x RAM, TTFT <= budget,
decode >= minimum); only strictly worse values fail. Predictions are estimates with a CV error of their own, so a
candidate that passes by a thin margin is flagged `uncertain` on the Selection (see `headroom_warn`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from edge_llm.common.report import write_results
from edge_llm.predictor.fit import DevicePredictor, TransferError


@dataclass(frozen=True)
class Candidate:
    """A model + quant. KV geometry is needed for the RAM estimate. `quality` (higher is better) overrides size."""

    name: str
    params_b: float
    bits_per_weight: float
    n_layers: int
    n_kv_heads: int
    head_dim: int
    kv_bits: float = 16.0
    quality: float | None = None  # required: a candidate without a measured quality score fails (never ranks last)
    download_gb: float | None = None


@dataclass(frozen=True)
class Budget:
    """Accepted budgets. Defaults are the owner-accepted Q2 numbers."""

    ram_fraction: float = 0.40
    ttft_p50_s: float = 4.0
    ttft_p95_s: float = 8.0
    min_decode_tps: float = 8.0
    prompt_tokens: int = 2000
    ctx: int = 4096


@dataclass(frozen=True)
class Tier:
    """A RAM class tied to the one device whose predictor represents it."""

    name: str
    device: str
    ram_gb: float


def estimate_ram_gb(c: Candidate, ctx: int, overhead_gb: float = 0.5, safety_margin: float = 1.0) -> float:
    """Peak RSS estimate = (weights + KV cache + overhead) * safety_margin, in GB (1e9 bytes).

    KV = 2 (K and V) * layers * kv_heads * head_dim * ctx * kv_bits/8.
    """
    if safety_margin < 1.0:
        raise ValueError("safety_margin must be >= 1.0")
    if ctx <= 0 or overhead_gb < 0:
        raise ValueError("bad ctx or overhead")
    weights = c.params_b * 1e9 * c.bits_per_weight / 8
    kv = 2 * c.n_layers * c.n_kv_heads * c.head_dim * ctx * c.kv_bits / 8
    return ((weights + kv) / 1e9 + overhead_gb) * safety_margin


@dataclass
class Evaluation:
    """Verdict for one candidate on one tier."""

    candidate: str
    feasible: bool
    ram_gb: float | None = None
    ttft_p50_s: float | None = None
    ttft_p95_s: float | None = None
    decode_tps: float | None = None
    failures: list[str] = field(default_factory=list)


@dataclass
class Selection:
    """Result for one tier. `feasible` False means nothing fits; never silently returns a near miss."""

    tier: str
    feasible: bool
    chosen: str | None
    reason: str
    evaluations: list[Evaluation]
    min_headroom: float | None = None  # smallest relative margin of the chosen candidate to any budget
    tightest_budget: str | None = None
    uncertain: bool = False  # chosen candidate passes by less than the prediction uncertainty
    uncertainty_note: str = ""


def _rank_key(c: Candidate) -> tuple[float, float, float]:
    assert c.quality is not None  # unscored candidates are infeasible before ranking
    return (c.quality, c.params_b, c.bits_per_weight)


def _headroom(ev: Evaluation, budget: Budget, tier: Tier) -> tuple[float, str]:
    """Smallest relative margin to a budget (>= 0 for a feasible candidate) and which budget it is."""
    assert ev.ram_gb is not None and ev.ttft_p50_s is not None
    assert ev.ttft_p95_s is not None and ev.decode_tps is not None
    limit = budget.ram_fraction * tier.ram_gb
    margins = {
        "ram": 1 - ev.ram_gb / limit,
        "ttft_p50": 1 - ev.ttft_p50_s / budget.ttft_p50_s,
        "ttft_p95": 1 - ev.ttft_p95_s / budget.ttft_p95_s,
        "decode": ev.decode_tps / budget.min_decode_tps - 1,
    }
    name = min(margins, key=lambda k: margins[k])
    return margins[name], name


def select_for_tier(
    candidates: Sequence[Candidate],
    tier: Tier,
    predictor: DevicePredictor | None,
    budget: Budget = Budget(),
    safety_margin: float = 1.2,
    overhead_gb: float = 0.5,
    p95_over_p50: float | None = None,
    allow_extrapolation: bool = False,
    uncertainty_pct: float | None = None,
    headroom_warn: float = 0.15,
) -> Selection:
    """Best feasible candidate for `tier`, or an explicit 'not feasible' result.

    p95 is not predicted directly: p95 = predicted p50 * ratio, with the ratio taken from the argument, else from
    the fitted data, else the call fails closed (not feasible), because an invented ratio would be a hidden claim.
    A candidate outside the predictor's training envelope is rejected unless `allow_extrapolation`. A candidate
    with `quality` None fails (it is never ranked last by default). Limits are inclusive (see module docstring).

    The chosen candidate's smallest budget margin is returned as `min_headroom`; `uncertain` is True when it is
    below `uncertainty_pct / 100` (e.g. the worst LOMO fold MAPE) or, if that is not given, below `headroom_warn`.
    """
    if safety_margin < 1.0:
        raise ValueError("safety_margin must be >= 1.0")
    if predictor is None or predictor.device != tier.device:
        return Selection(
            tier.name,
            False,
            None,
            f"no predictor fitted for device {tier.device!r}; "
            "refusing to transfer from another device, measure and refit",
            [],
        )
    ratio = p95_over_p50 if p95_over_p50 is not None else predictor.p95_over_p50
    if ratio is None:
        return Selection(tier.name, False, None, "no p95/p50 ratio available (no p95 measurements, none given)", [])
    evals: list[Evaluation] = []
    for c in candidates:
        ev = Evaluation(c.name, False)
        if c.quality is None:
            ev.failures.append("no quality score for this candidate; measure quality before selecting")
        ev.ram_gb = estimate_ram_gb(c, budget.ctx, overhead_gb, safety_margin)
        if ev.ram_gb > budget.ram_fraction * tier.ram_gb:
            ev.failures.append(f"RAM {ev.ram_gb:.2f} GB > {budget.ram_fraction:.0%} of {tier.ram_gb} GB")
        try:
            p = predictor.predict(tier.device, c.params_b, c.bits_per_weight, budget.prompt_tokens, budget.ctx)
        except TransferError as e:  # defensive; guarded above
            ev.failures.append(str(e))
            evals.append(ev)
            continue
        if p["extrapolated"] and not allow_extrapolation:
            ev.failures.append("outside the predictor's training range (extrapolation); measure this candidate")
        ev.ttft_p50_s = p["ttft_s"] * safety_margin
        ev.ttft_p95_s = ev.ttft_p50_s * ratio
        ev.decode_tps = p["decode_tps"] / safety_margin
        if ev.ttft_p50_s > budget.ttft_p50_s:
            ev.failures.append(f"TTFT p50 {ev.ttft_p50_s:.2f}s > {budget.ttft_p50_s}s")
        if ev.ttft_p95_s > budget.ttft_p95_s:
            ev.failures.append(f"TTFT p95 {ev.ttft_p95_s:.2f}s > {budget.ttft_p95_s}s")
        if ev.decode_tps < budget.min_decode_tps:
            ev.failures.append(f"decode {ev.decode_tps:.1f} tok/s < {budget.min_decode_tps}")
        ev.feasible = not ev.failures
        evals.append(ev)
    ok = [c for c, e in zip(candidates, evals, strict=True) if e.feasible]
    if not ok:
        return Selection(tier.name, False, None, "not feasible: no candidate meets all budgets", evals)
    best = max(ok, key=_rank_key)
    best_ev = next(e for e in evals if e.candidate == best.name)
    headroom, tightest = _headroom(best_ev, budget, tier)
    warn = uncertainty_pct / 100 if uncertainty_pct is not None else headroom_warn
    uncertain = headroom < warn
    src = "given prediction error" if uncertainty_pct is not None else "default headroom_warn"
    note = (
        f"tightest budget {tightest}: {headroom:.1%} headroom vs {warn:.1%} ({src})"
        + ("; verify with a measured run" if uncertain else "")
    )
    return Selection(tier.name, True, best.name, "ok", evals, headroom, tightest, uncertain, note)


def select_per_tier(
    candidates: Sequence[Candidate],
    tiers: Sequence[Tier],
    predictors: Mapping[str, DevicePredictor],
    budget: Budget = Budget(),
    **kwargs: Any,
) -> list[Selection]:
    """Run `select_for_tier` for every tier using the predictor of that tier's own device."""
    return [select_for_tier(candidates, t, predictors.get(t.device), budget, **kwargs) for t in tiers]


def write_selection_report(
    base_path: Path,
    selections: Sequence[Selection],
    budget: Budget,
    safety_margin: float,
    metadata: dict[str, Any],
    extra_caveats: list[str] | None = None,
) -> tuple[Path, Path]:
    """Write the selection through common/report.py (refuses incomplete metadata)."""
    from dataclasses import asdict

    caveats = [
        "Selections are predictions from a per-device ridge fit, not measurements; verify with a sustained run.",
        f"Safety margin {safety_margin} is a parameter, not a finding; the P3 sustained runs must justify it.",
    ] + list(extra_caveats or [])
    results = {"budget": asdict(budget), "safety_margin": safety_margin, "tiers": [asdict(s) for s in selections]}
    return write_results(base_path, results, metadata, caveats)
