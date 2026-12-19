"""LLM-judge plumbing with an injected callable (no vendor SDK). Judge policy: rubric.md.

The judge must be a different family from candidate and teacher; that is the caller's responsibility and is
recorded via `judge_id`. Deterministic metrics stay primary; a judge is only trusted after kappa calibration.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass

# judge(question, answer_a, answer_b) -> "A" | "B" | "tie"
JudgeFn = Callable[[str, str, str], str]
VERDICTS = ("A", "B", "tie")


@dataclass(frozen=True)
class PairVerdict:
    """Position-swapped comparison. `winner` is 'first', 'second', 'tie' or 'inconsistent' (judge flipped)."""

    winner: str
    forward: str
    swapped: str


def _check(v: str) -> str:
    if v not in VERDICTS:
        raise ValueError(f"judge returned {v!r}, expected one of {VERDICTS}")
    return v


def judge_pair_swapped(judge: JudgeFn, question: str, first: str, second: str) -> PairVerdict:
    """Ask twice with positions swapped; a verdict counts only if both orders agree, else 'inconsistent'."""
    fwd = _check(judge(question, first, second))
    swp = _check(judge(question, second, first))
    mapped_swp = {"A": "B", "B": "A", "tie": "tie"}[swp]  # back to the forward frame
    if fwd == mapped_swp:
        winner = {"A": "first", "B": "second", "tie": "tie"}[fwd]
    else:
        winner = "inconsistent"
    return PairVerdict(winner, fwd, swp)


def inconsistency_rate(verdicts: Sequence[PairVerdict]) -> float:
    """Share of pairs where the judge flipped with position (a position-bias indicator)."""
    if not verdicts:
        raise ValueError("no verdicts")
    return sum(v.winner == "inconsistent" for v in verdicts) / len(verdicts)


def verdict_breakdown(verdicts: Sequence[PairVerdict]) -> dict[str, float | int]:
    """Counts and shares of first / second / tie / inconsistent, kept separate.

    A tie (both orders say tie) is a stable judgement; 'inconsistent' (the verdict flipped with position) is
    unreliable. Folding them together hides position bias, so report both.
    """
    if not verdicts:
        raise ValueError("no verdicts")
    counts = Counter(v.winner for v in verdicts)
    n = len(verdicts)
    out: dict[str, float | int] = {"n": n}
    for k in ("first", "second", "tie", "inconsistent"):
        out[k] = counts.get(k, 0)
        out[f"{k}_rate"] = counts.get(k, 0) / n
    return out


def cohens_kappa(a: Sequence[str], b: Sequence[str]) -> float:
    """Cohen's kappa for two raters over the same items (nominal labels).

    Returns NaN when kappa is undefined: chance agreement is 1, i.e. both raters used one single identical
    label throughout. NaN is never a pass; callers must check `math.isnan` (see `kappa_report`).
    """
    if len(a) != len(b) or not a:
        raise ValueError("raters need equal, non-zero length")
    n = len(a)
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    if pe == 1.0:
        return math.nan
    return (po - pe) / (1 - pe)


def kappa_report(a: Sequence[str], b: Sequence[str]) -> dict[str, float | int | bool]:
    """Kappa with raw agreement, n and a `degenerate` flag (kappa undefined: single label, or too few items)."""
    k = cohens_kappa(a, b)
    return {
        "kappa": k,
        "observed_agreement": sum(x == y for x, y in zip(a, b, strict=True)) / len(a),
        "n": len(a),
        "n_labels": len(set(a) | set(b)),
        "degenerate": math.isnan(k),
    }
