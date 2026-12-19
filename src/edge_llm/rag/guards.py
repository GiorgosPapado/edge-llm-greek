"""Cheap output guards and the not-found gate. All pure functions, no LLM calls."""
from __future__ import annotations

import re
from collections import Counter

from edge_llm.text.normalize import greek_ratio, normalize

_WORD = re.compile(r"\w+", re.UNICODE)


def _words(text: str) -> list[str]:
    return _WORD.findall(normalize(text))


def degenerate_repetition(text: str, ngram: int = 3, max_repeats: int = 4, max_share: float = 0.5) -> bool:
    """True when some word n-gram occurs more than ``max_repeats`` times and covers over ``max_share`` of the text.

    Texts shorter than ``2 * ngram`` words are never flagged.
    """
    words = _words(text)
    if len(words) < 2 * ngram:
        return False
    grams = Counter(tuple(words[i : i + ngram]) for i in range(len(words) - ngram + 1))
    count = grams.most_common(1)[0][1]
    return count > max_repeats and count * ngram / len(words) > max_share


def context_dump(answer: str, context: str, min_words: int = 20, min_share: float = 0.8) -> bool:
    """True when the answer is (almost) a verbatim copy of the context: its longest contiguous run of context words
    covers at least ``min_share`` of the answer and the answer has at least ``min_words`` words."""
    a, c = _words(answer), _words(context)
    if len(a) < min_words or not c:
        return False
    positions: dict[str, list[int]] = {}
    for j, w in enumerate(c):
        positions.setdefault(w, []).append(j)
    best = 0
    prev: dict[int, int] = {}
    for w in a:
        cur: dict[int, int] = {}
        for j in positions.get(w, ()):
            cur[j] = prev.get(j - 1, 0) + 1
            best = max(best, cur[j])
        prev = cur
    return best / len(a) >= min_share


def greek_script_ok(text: str, min_ratio: float = 0.9) -> bool:
    """True when at least ``min_ratio`` of the letters are Greek."""
    return greek_ratio(text) >= min_ratio


def lexical_overlap_with_context(answer: str, context: str, n: int = 4) -> bool:
    """True when the answer shares at least one word n-gram (normalised, accent-folded) with the context.

    This is LEXICAL OVERLAP only. It does not show that the answer cites a source or that the context supports
    the claim: a copied sentence passes, a correct paraphrase fails. Use real citation validation for that.
    """
    a, c = _words(answer), _words(context)
    if len(a) < n or len(c) < n:
        return False
    ctx = {tuple(c[i : i + n]) for i in range(len(c) - n + 1)}
    return any(tuple(a[i : i + n]) in ctx for i in range(len(a) - n + 1))


cites_context_fragment = lexical_overlap_with_context  # deprecated alias: the old name overstated what it checks


def not_found(best_score: float | None, threshold: float) -> bool:
    """Not-found gate: True (refuse to answer) when there is no hit or the best score is below ``threshold``."""
    return best_score is None or best_score < threshold
