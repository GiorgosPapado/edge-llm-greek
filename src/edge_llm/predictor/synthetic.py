"""Seeded SYNTHETIC measurements, candidates and tiers for export tests and the committed Dart fixture.

Nothing here is a measurement: latencies come from a made-up power law plus seeded noise.
"""

from __future__ import annotations

import math
import random

from edge_llm.predictor.fit import Measurement
from edge_llm.predictor.select import Candidate, Tier

# (base model label, params_b): Greek, English and Greeklish labels on purpose
BASES = [("μοντέλο", 0.5), ("tiny-model", 1.0), ("mesaio-mikro", 2.0), ("μεγάλο", 3.0), ("big-model", 4.0)]
DEVICES = {"synthetic-4gb": (4.0, 1.0), "synthetic-8gb": (8.0, 2.0)}  # device -> (ram_gb, speed factor)
QUANTS = {"Q4": 4.5, "Q8": 8.5}


def synthetic_rows(seed: int = 7) -> list[Measurement]:
    """Rows for both devices: 5 base models x 2 quants x 2 prompt lengths x 2 contexts, seeded noise."""
    rng = random.Random(seed)
    rows: list[Measurement] = []
    for dev, (_, speed) in DEVICES.items():
        for base, params in BASES:
            for qname, bpw in QUANTS.items():
                for prompt in (1000, 2000):
                    for ctx in (2048, 4096):
                        noise = math.exp(rng.gauss(0.0, 0.03))
                        ttft = 1.2 * params**0.8 * (bpw / 4.5) ** 0.3 * (prompt / 2000) * (ctx / 4096) ** 0.1
                        ttft = ttft / speed * noise
                        tps = 30.0 * speed / (params * bpw / 4.5) ** 0.9 * math.exp(rng.gauss(0.0, 0.03))
                        rows.append(
                            Measurement(dev, f"{base}-{qname}", params, bpw, prompt, ctx, ttft, tps,
                                        ttft_p95_s=ttft * 1.4, base_model=base)  # fmt: skip
                        )
    return rows


def synthetic_candidates() -> tuple[list[Candidate], dict[str, str]]:
    """Scored candidates (one outside the training range) and their quant labels."""
    specs = [
        ("μοντέλο", 0.5, 4.5, 16, 4, 64, 0.40, 0.4),
        ("tiny-model", 1.0, 4.5, 16, 4, 64, 0.50, 0.7),
        ("mesaio-mikro", 2.0, 4.5, 18, 4, 128, 0.70, 1.4),
        ("μεγάλο", 3.0, 4.5, 24, 4, 128, 0.80, 2.0),
        ("big-model", 4.0, 8.5, 28, 8, 128, 0.85, 4.3),
        ("huge-7b", 7.0, 4.5, 32, 8, 128, 0.90, 4.2),
    ]
    cands = [Candidate(n, p, b, nl, kv, hd, quality=q, download_gb=d) for n, p, b, nl, kv, hd, q, d in specs]
    quants = {c.name: ("Q8" if c.bits_per_weight > 8 else "Q4") for c in cands}
    return cands, quants


def synthetic_tiers() -> list[Tier]:
    return [Tier("A", "synthetic-4gb", 4.0), Tier("B", "synthetic-8gb", 8.0)]


SAFETY_MARGIN = 1.2


def build_fixture(seed: int = 7) -> dict:
    """Exported catalog of the synthetic data plus `_expected` (Python predictions and selections) for Dart."""
    from edge_llm.predictor.export import build_catalog, count_base_models
    from edge_llm.predictor.fit import fit_predictors
    from edge_llm.predictor.select import Budget, select_per_tier

    rows = synthetic_rows(seed)
    predictors = fit_predictors(rows, 1.0)
    cands, quants = synthetic_candidates()
    tiers = synthetic_tiers()
    budget = Budget()
    meta = {
        "measurement_kind": "stub_backend",
        "device": "synthetic-4gb,synthetic-8gb",
        "fit_date": "2026-01-01",
        "git_sha": "synthetic-fixture",
        "seed": seed,
        "alpha": 1.0,
    }
    cat = build_catalog(predictors, cands, tiers, budget, quants=quants, metadata=meta,
                        n_base_models=count_base_models(rows))  # fmt: skip
    expected: dict = {"safety_margin": SAFETY_MARGIN, "tiers": {}}
    for sel in select_per_tier(cands, tiers, predictors, budget, safety_margin=SAFETY_MARGIN):
        by_name = {c.name: c for c in cands}
        expected["tiers"][sel.tier] = {
            "chosen": f"{sel.chosen}-{quants[sel.chosen]}" if sel.chosen else None,
            "evaluations": {
                f"{e.candidate}-{quants[by_name[e.candidate].name]}": {
                    "feasible": e.feasible, "ram_gb": e.ram_gb, "ttft_p50_s": e.ttft_p50_s,
                    "ttft_p95_s": e.ttft_p95_s, "decode_tps": e.decode_tps,
                }  # fmt: skip
                for e in sel.evaluations
            },
        }
    cat["_expected"] = expected
    return cat
