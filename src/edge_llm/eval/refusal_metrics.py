"""Deterministic per-answer metrics and paired contrasts for the refusal study (no LLM judge, no files, no clock).

Used by tools/refusal_study.py. Per answer: strict model refusal (the exact not-found sentence of the prompt), broad
refusal (the default Greek/English markers), Greek-script ratio, citation validity (a cited [n] points at the gold
passage's position in the context), context dump, degenerate repetition, lexical overlap with the gold passage.
Contrasts are paired bootstraps over the SAME items, clustered by gold passage (answerable) or topic group.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from edge_llm.eval.answer_metrics import greek_script_ratio, is_not_found, paired_bootstrap
from edge_llm.rag import guards
from edge_llm.rag.prompt import NOT_FOUND_SENTENCE
from edge_llm.text.normalize import tokenize

CITE = re.compile(r"\[(\d{1,3})\]")
METRICS = ("refused", "refused_broad", "greek_ratio", "citation_valid", "context_dump", "degenerate", "overlap_gold")


def citations(answer: str) -> list[int]:
    """All `[n]` numbers in the answer, in order (duplicates kept)."""
    return [int(m) for m in CITE.findall(answer)]


def answer_metrics(
    answer: str, context: Sequence[str], gold_text: str | None, gold_index: int | None
) -> dict[str, Any]:
    """Metrics of one answer. `gold_text` is None for out-of-corpus items; `gold_index` is the 1-based position of the
    gold passage in the context (None when it is not there). A metric that is undefined is None, never 0."""
    cites = citations(answer)
    if gold_text is None or not cites:
        valid = None
    else:
        valid = sum(c == gold_index for c in cites) / len(cites)
    a_tok = tokenize(answer)
    overlap = None
    if gold_text is not None and a_tok:
        g = set(tokenize(gold_text))
        overlap = sum(t in g for t in a_tok) / len(a_tok)
    return {
        "refused": float(is_not_found(answer, markers=(NOT_FOUND_SENTENCE,))),
        "refused_broad": float(is_not_found(answer)),
        "greek_ratio": greek_script_ratio(answer),
        "citation_valid": valid,
        "cited": float(bool(cites)),
        "context_dump": float(guards.context_dump(answer, "\n".join(context))),
        "degenerate": float(guards.degenerate_repetition(answer)),
        "overlap_gold": overlap,
        "n_words": len(a_tok),
    }


def contrast(
    a: dict[str, dict], b: dict[str, dict], metric: str, clusters: dict[str, str], seed: int = 0, n_boot: int = 2000
) -> dict[str, Any]:
    """Paired bootstrap of mean(a - b) of `metric` over the item ids present in both and defined in both.

    `a`, `b` map item id -> metrics dict. Returns the bootstrap dict plus `verdict`: a direction only when the CI
    excludes 0, otherwise 'not distinguishable at this n'.
    """
    ids = sorted(i for i in a if i in b and a[i].get(metric) is not None and b[i].get(metric) is not None)
    if len(ids) < 2:
        return {"n": len(ids), "verdict": "not computable (fewer than 2 paired items)"}
    res = paired_bootstrap(
        [a[i][metric] for i in ids],
        [b[i][metric] for i in ids],
        clusters=[clusters[i] for i in ids],
        n_boot=n_boot,
        seed=seed,
    )
    res = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}
    res["n_clusters"] = len({clusters[i] for i in ids})
    res["verdict"] = (
        ("a higher than b" if res["mean_diff"] > 0 else "a lower than b")
        if res["excludes_zero"]
        else "not distinguishable at this n"
    )
    return res
