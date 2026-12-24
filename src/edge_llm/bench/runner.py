"""Benchmark loop: warmup, repeats, independent launches; summary stats and protocol warnings."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from edge_llm.bench.metrics import measure_once
from edge_llm.bench.protocol import Backend
from edge_llm.common.stats import coefficient_of_variation, latency_stats, percentile

METRICS = ("ttft_s", "prefill_tps", "decode_tps")
MIN_WARMUP, MIN_REPEATS, MIN_LAUNCHES = 2, 5, 3
G2_CV_LIMIT = 0.10


def protocol_warnings(warmup: int, repeats: int, launches: int) -> list[str]:
    """Warnings when the run is below the measurement protocol (warmup >= 2, repeats >= 5, launches >= 3)."""
    w = []
    if warmup < MIN_WARMUP:
        w.append(f"warmup {warmup} < {MIN_WARMUP}: below protocol")
    if repeats < MIN_REPEATS:
        w.append(f"repeats {repeats} < {MIN_REPEATS}: below protocol")
    if launches < MIN_LAUNCHES:
        w.append(f"launches {launches} < {MIN_LAUNCHES}: cross-launch variance (gate G2) not trustworthy")
    return w


def run_bench(
    factory: Callable[[], Backend],
    prompt_lengths: list[int],
    gen_tokens: int = 128,
    warmup: int = MIN_WARMUP,
    repeats: int = MIN_REPEATS,
    launches: int = MIN_LAUNCHES,
) -> dict[str, Any]:
    """Run the protocol; `factory()` builds a fresh backend per launch. Returns results plus `warnings`."""
    if min(warmup, repeats, launches, gen_tokens) < 1 or not prompt_lengths:
        raise ValueError("warmup/repeats/launches/gen_tokens must be >= 1 and prompt_lengths non-empty")
    samples: dict[int, dict[str, list[float]]] = {p: {m: [] for m in METRICS} for p in prompt_lengths}
    launch_medians: dict[int, list[float]] = {p: [] for p in prompt_lengths}
    load_s: list[float] = []
    peak_rss = 0
    for _ in range(launches):
        backend = factory()
        try:
            load_s.append(backend.load())
            for p in prompt_lengths:
                for _ in range(warmup):
                    measure_once(backend, p, gen_tokens)
                this = [measure_once(backend, p, gen_tokens) for _ in range(repeats)]
                for m in METRICS:
                    samples[p][m].extend(s[m] for s in this)
                launch_medians[p].append(percentile([s["decode_tps"] for s in this], 50))
            peak_rss = max(peak_rss, backend.rss_bytes())
        finally:
            backend.close()
    per_length = {}
    for p in prompt_lengths:
        cv = coefficient_of_variation(launch_medians[p]) if launches > 1 else None
        per_length[str(p)] = {
            **{m: latency_stats(samples[p][m]) for m in METRICS},
            "decode_tps_launch_medians": launch_medians[p],
            "decode_tps_cv_across_launches": cv,
            "g2_cv_le_10pct": None if cv is None else cv <= G2_CV_LIMIT,
        }
    return {
        "gen_tokens": gen_tokens, "warmup": warmup, "repeats": repeats, "launches": launches,
        "load_s": load_s, "peak_rss_mb": round(peak_rss / 1024**2, 1), "per_prompt_length": per_length,
        "warnings": protocol_warnings(warmup, repeats, launches),
    }  # fmt: skip
