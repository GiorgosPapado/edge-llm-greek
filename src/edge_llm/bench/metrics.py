"""TTFT and throughput arithmetic from backend timings."""
from __future__ import annotations

from edge_llm.bench.protocol import Backend, DecodeResult, PrefillResult


def _tps(n_tokens: int, seconds: float) -> float:
    """Tokens per second; both inputs must be positive."""
    if n_tokens <= 0 or seconds <= 0:
        raise ValueError(f"need positive tokens and seconds, got {n_tokens}, {seconds}")
    return n_tokens / seconds


def prefill_tps(p: PrefillResult) -> float:
    """Prompt-processing speed in tokens/s."""
    return _tps(p.n_tokens, p.seconds)


def decode_tps(d: DecodeResult) -> float:
    """Generation speed in tokens/s."""
    return _tps(d.n_tokens, d.seconds)


def ttft_seconds(p: PrefillResult, first: DecodeResult) -> float:
    """Time to first token = prefill time + time to generate one token."""
    if first.n_tokens != 1:
        raise ValueError("first-token result must cover exactly 1 token")
    if p.seconds <= 0 or first.seconds <= 0:
        raise ValueError("non-positive timing")
    return p.seconds + first.seconds


def measure_once(backend: Backend, prompt_tokens: int, gen_tokens: int) -> dict[str, float]:
    """One sample: prefill tok/s, TTFT, decode tok/s. Decode runs after a separate first-token call."""
    p = backend.prefill(prompt_tokens)
    first = backend.decode(1)
    d = backend.decode(gen_tokens)
    return {"ttft_s": ttft_seconds(p, first), "prefill_tps": prefill_tps(p), "decode_tps": decode_tps(d)}
