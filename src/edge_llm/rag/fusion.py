"""Reciprocal Rank Fusion (k=60)."""
from __future__ import annotations

from collections.abc import Hashable, Sequence

RRF_K = 60


def rrf(
    rankings: Sequence[Sequence[Hashable]], k: int = RRF_K, top_k: int | None = None
) -> list[tuple[Hashable, float]]:
    """Fuse ranked id lists: score(id) = sum 1 / (k + rank), rank starting at 1.

    Ties are broken by first appearance (list order, then position), so the result is deterministic.
    """
    scores: dict[Hashable, float] = {}
    first_seen: dict[Hashable, int] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
            first_seen.setdefault(item, len(first_seen))
    fused = sorted(scores.items(), key=lambda kv: (-kv[1], first_seen[kv[0]]))
    return fused[:top_k] if top_k is not None else fused
