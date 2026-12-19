"""Deterministic FAKE backend for tests and `make smoke`. Its numbers are simulated, never measurements."""
from __future__ import annotations

import random

from edge_llm.bench.protocol import DecodeResult, PrefillResult


class FakeBackend:
    """Simulated timings: fixed throughput with seeded multiplicative jitter."""

    name = "fake"
    version = "fake-0"

    def __init__(self, prefill_tps: float = 400.0, decode_tps: float = 20.0, jitter: float = 0.02, seed: int = 0,
                 rss_mb: float = 512.0):
        self._p, self._d, self._j = prefill_tps, decode_tps, jitter
        self._rng = random.Random(seed)
        self._rss = int(rss_mb * 1024 * 1024)
        self.loaded = False
        self.closed = False

    def _noise(self) -> float:
        """Multiplicative jitter in [1 - j, 1 + j]."""
        return 1.0 + self._rng.uniform(-self._j, self._j)

    def load(self) -> float:
        """Pretend to load; fixed 0.5 s."""
        self.loaded = True
        return 0.5

    def prefill(self, n_prompt_tokens: int) -> PrefillResult:
        """Simulated prefill."""
        return PrefillResult(n_prompt_tokens, n_prompt_tokens / (self._p * self._noise()))

    def decode(self, n_tokens: int) -> DecodeResult:
        """Simulated decode."""
        return DecodeResult(n_tokens, n_tokens / (self._d * self._noise()))

    def rss_bytes(self) -> int:
        """Constant simulated RSS."""
        return self._rss

    def close(self) -> None:
        """Mark closed."""
        self.closed = True
