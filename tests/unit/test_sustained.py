"""Pins the sustained-run loop: windows, throttle ratio, sampler calls, no real waiting.

Pins: 10 min / 30 s = 20 windows, throttle ratio last/first, sampler at boundaries, stalled-clock failure,
bad arguments. Needs: pure (fake backend and fake clock; no weights, network or phone).
Prompts are Greek, English and Greeklish only to show the loop is text-agnostic (token counts drive it).
Run: pytest tests/unit/test_sustained.py
"""
from __future__ import annotations

import pytest

from edge_llm.bench.backends.fake import FakeBackend
from edge_llm.bench.protocol import DecodeResult
from edge_llm.bench.sustained import run_sustained, throttle_ratio

PROMPTS = ["Πότε ποτίζω τις ντομάτες;", "When do I water tomatoes?", "Pote potizo tis tomates?"]


class FakeClock:
    """Manual clock advanced by the backend wrapper."""

    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


class ClockedBackend(FakeBackend):
    """Fake backend whose simulated timings advance the fake clock; decode slows down after `throttle_at`."""

    def __init__(self, clock: FakeClock, throttle_at: float | None = None, factor: float = 0.5, **kw):
        super().__init__(jitter=0.0, **kw)
        self.clock, self.throttle_at, self.factor = clock, throttle_at, factor
        self.t0 = clock.t

    def prefill(self, n):
        r = super().prefill(n)
        self.clock.t += r.seconds
        return r

    def decode(self, n):
        r = super().decode(n)
        s = r.seconds
        if self.throttle_at is not None and self.clock.t - self.t0 >= self.throttle_at:
            s /= self.factor
        self.clock.t += s
        return DecodeResult(n, s)


def test_ten_minutes_twenty_windows_no_throttle():
    """Constant speed: 20 windows of ~20 tok/s, ratio 1.0, finishes with no real waiting."""
    clk = FakeClock()
    res = run_sustained(ClockedBackend(clk), clk, lambda: {"battery_temp_c": 30.0})
    assert len(res["windows"]) == 20
    assert all(w["decode_tps"] == pytest.approx(20.0) for w in res["windows"])
    assert res["throttle_ratio"] == pytest.approx(1.0)
    assert res["warnings"] == []


def test_throttle_ratio_last_over_first():
    """Decode halves after 5 min: last/first = 0.5."""
    clk = FakeClock()
    res = run_sustained(ClockedBackend(clk, throttle_at=300.0, factor=0.5), clk)
    assert res["throttle_ratio"] == pytest.approx(0.5)
    assert res["windows"][0]["decode_tps"] > res["windows"][-1]["decode_tps"]


def test_sampler_called_at_start_and_each_boundary():
    """Sampler gets start + one call per crossed boundary, with time stamps and the sampler's fields."""
    clk = FakeClock()
    n = []

    def sampler():
        n.append(1)
        return {"thermal_status": "NONE", "battery_pct": 90 - len(n), "note": PROMPTS[len(n) % 3]}

    res = run_sustained(ClockedBackend(clk), clk, sampler)
    assert len(res["samples"]) == 21 and res["samples"][0]["t_s"] == 0.0
    assert res["samples"][1]["battery_pct"] == 88


def test_short_run_and_missing_sampler_warn():
    """Below-protocol duration and no sampler are reported, never silent."""
    clk = FakeClock()
    res = run_sustained(ClockedBackend(clk), clk, None, duration_s=60.0)
    assert len(res["windows"]) == 2
    assert any("below protocol" in w for w in res["warnings"]) and any("sampler" in w for w in res["warnings"])


def test_stalled_clock_fails_loudly():
    """A clock that never moves must not hang."""
    with pytest.raises(RuntimeError, match="clock did not advance"):
        run_sustained(FakeBackend(), lambda: 5.0)


@pytest.mark.parametrize("kw", [{"duration_s": 0}, {"window_s": 0}, {"window_s": 700}, {"gen_tokens": 0}])
def test_bad_arguments(kw):
    """Invalid configuration raises ValueError."""
    with pytest.raises(ValueError):
        run_sustained(FakeBackend(), FakeClock(), **kw)


def test_throttle_ratio_needs_two_windows():
    """Fewer than two windows with data gives None, not a made-up number."""
    assert throttle_ratio([None, 10.0]) is None
    assert throttle_ratio([10.0, None, 5.0]) == 0.5
