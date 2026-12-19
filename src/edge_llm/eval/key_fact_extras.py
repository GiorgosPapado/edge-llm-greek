"""Optional extras on top of answer_metrics.fact_present (which is unchanged): per-fact alternatives (digit variants of
numeric facts) and the `echoed_in_question` flag. Pure.

A key-facts row may carry `"alternatives": {"<fact>": ["<variant>", ...]}`; a fact counts as present when the fact or
any alternative is found. A fact is `echoed_in_question` when its normalised text is a substring of the normalised
question: the answer can then score by repeating the question, so coverage is reported with and without such facts.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

from edge_llm.eval.answer_metrics import fact_present
from edge_llm.text.normalize import normalize

_NUM = re.compile(r"\d[\d.,  ]*\d|\d")


def digit_variants(fact: str) -> list[str]:
    """Other written forms of the numbers in `fact`: decimal comma/point, thousands separators (1.000, 1 000, 1000).

    Returns [] for a fact without digits; never contains `fact` itself.
    """
    if not re.search(r"\d", fact):
        return []
    forms: set[str] = set()
    for m in _NUM.finditer(fact):
        tok = m.group(0)
        swaps = {tok.replace(",", "."), tok.replace(".", ","), tok.replace(" ", "").replace(" ", "")}
        if re.fullmatch(r"\d{1,3}([.  ]\d{3})+|\d{4,}", tok):  # thousands grouping or a long plain number
            digits = re.sub(r"[.  ]", "", tok)
            swaps |= {digits, f"{int(digits):,}".replace(",", "."), f"{int(digits):,}".replace(",", " ")}
        forms |= {fact.replace(tok, s) for s in swaps}
    return sorted(forms - {fact})


def fact_present_with_alternatives(fact: str, answer: str, alternatives: Sequence[str] = ()) -> bool:
    """`fact_present` for the fact or any alternative."""
    return any(fact_present(f, answer) for f in (fact, *alternatives))


def echoed_in_question(fact: str, question: str) -> bool:
    """True when the normalised fact is a substring of the normalised question (empty fact: ValueError)."""
    nf = normalize(fact)
    if not nf:
        raise ValueError("empty key fact")
    return nf in normalize(question)


def coverage_with_and_without_echoed(
    answer: str, question: str, key_facts: Sequence[str], alternatives: Mapping[str, Sequence[str]] | None = None
) -> dict[str, float | None]:
    """Share of facts present (alternatives allowed): over all facts, and over the facts not echoed in the question
    (None when every fact is echoed). Facts are never dropped from the first number."""
    if not key_facts:
        raise ValueError("coverage needs key facts")
    alt = alternatives or {}
    hit = {f: fact_present_with_alternatives(f, answer, alt.get(f, ())) for f in key_facts}
    kept = [f for f in key_facts if not echoed_in_question(f, question)]
    return {
        "coverage_all": sum(hit.values()) / len(hit),
        "coverage_not_echoed": sum(hit[f] for f in kept) / len(kept) if kept else None,
        "echoed_facts": len(key_facts) - len(kept),
    }
