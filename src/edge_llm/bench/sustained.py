"""Sustained run: continuous Q&A for a fixed duration, decode tok/s per window, throttle ratio.

Protocol: 10 min of back-to-back Q&A, decode tok/s in 30 s windows, throttle ratio = last window / first window,
thermal/battery samples at each window boundary. The clock and the sampler are injected so tests run instantly;
on a phone the sampler wraps `dumpsys thermalservice` / battery readings and the clock is `time.monotonic`.
The result is noisy by nature: screen state, brightness and charge state belong in the report metadata.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from edge_llm.bench.metrics import decode_tps
from edge_llm.bench.protocol import Backend

DEFAULT_DURATION_S = 600.0
DEFAULT_WINDOW_S = 30.0
Sampler = Callable[[], dict[str, Any]]


def throttle_ratio(window_tps: list[float | None]) -> float | None:
    """last / first window decode tok/s; None unless at least two windows have data."""
    vals = [v for v in window_tps if v is not None]
    if len(vals) < 2:
        return None
    return vals[-1] / vals[0]


def run_sustained(
    backend: Backend,
    clock: Callable[[], float],
    sampler: Sampler | None = None,
    duration_s: float = DEFAULT_DURATION_S,
    window_s: float = DEFAULT_WINDOW_S,
    prompt_tokens: int = 512,
    gen_tokens: int = 128,
) -> dict[str, Any]:
    """Loop Q&A (prefill + decode) until `duration_s` has passed on `clock`; bucket decode speed by window.

    Each Q&A is assigned to the window in which it finished. Only full windows are reported; a trailing partial
    window is dropped. `sampler()` is called once at the start and at every window boundary that is crossed.
    The backend must make `clock` advance (real backends take real time; test doubles advance a fake clock).
    """
    if duration_s <= 0 or window_s <= 0 or window_s > duration_s or prompt_tokens < 1 or gen_tokens < 1:
        raise ValueError("need 0 < window_s <= duration_s and positive token counts")
    n_windows = int(duration_s // window_s)
    tokens = [0] * n_windows
    seconds = [0.0] * n_windows
    qa_count = [0] * n_windows
    samples: list[dict[str, Any]] = []

    def sample(at: float) -> None:
        if sampler is not None:
            samples.append({"t_s": round(at, 3), **sampler()})

    start = clock()
    sample(0.0)
    next_boundary = 1
    stalled = 0
    while True:
        now = clock() - start
        if now >= duration_s:
            break
        before = now
        backend.prefill(prompt_tokens)
        d = backend.decode(gen_tokens)
        now = clock() - start
        if now <= before:  # clock did not move: a real run would never end, fail loudly instead
            stalled += 1
            if stalled >= 3:
                raise RuntimeError("clock did not advance across 3 Q&A rounds; refusing to loop forever")
        else:
            stalled = 0
        idx = int(now // window_s)
        if idx < n_windows:
            tokens[idx] += d.n_tokens
            seconds[idx] += d.seconds
            qa_count[idx] += 1
        while next_boundary <= n_windows and now >= next_boundary * window_s:
            sample(now)
            next_boundary += 1
    windows = [
        {
            "window": i, "start_s": i * window_s, "qa_count": qa_count[i],
            "decode_tps": None if qa_count[i] == 0 else decode_tps_of(tokens[i], seconds[i]),
        }
        for i in range(n_windows)
    ]  # fmt: skip
    tps = [w["decode_tps"] for w in windows]
    warnings = []
    if duration_s < DEFAULT_DURATION_S:
        warnings.append(f"duration {duration_s:.0f}s < {DEFAULT_DURATION_S:.0f}s: below protocol")
    empty = [w["window"] for w in windows if w["qa_count"] == 0]
    if empty:
        warnings.append(f"windows with no completed Q&A (excluded from the ratio): {empty}")
    if sampler is None:
        warnings.append("no thermal/battery sampler: throttle cause cannot be separated from other effects")
    return {
        "duration_s": duration_s, "window_s": window_s, "prompt_tokens": prompt_tokens, "gen_tokens": gen_tokens,
        "windows": windows, "throttle_ratio": throttle_ratio(tps), "samples": samples, "warnings": warnings,
    }  # fmt: skip


def decode_tps_of(n_tokens: int, seconds: float) -> float:
    """Aggregate decode speed over a window (total tokens / total decode seconds)."""
    from edge_llm.bench.protocol import DecodeResult

    return decode_tps(DecodeResult(n_tokens, seconds))
