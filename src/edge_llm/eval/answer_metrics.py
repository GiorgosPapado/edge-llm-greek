"""Deterministic answer metrics (primary per rubric.md): key-fact coverage, citation validity, Greek-script
ratio, not-found precision/recall, with bootstrap CIs. Normalised matching only; misses still need human review."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from edge_llm.common.stats import bootstrap_ci
from edge_llm.text.normalize import greek_ratio, normalize, tokenize

# Normalised (accent-folded, lower-case) markers of an explicit "not found" statement. Extend per prompt wording.
DEFAULT_NOT_FOUND_MARKERS: tuple[str, ...] = (
    "δεν βρηκα", "δεν βρεθηκε", "δεν βρισκω", "δεν υπαρχει πληροφορια", "δεν προκυπτει",
    "δεν αναφερεται", "δεν διαθετω πληροφοριες",
    "not found", "could not find", "no information", "not mentioned",
    "den brika", "den vrika", "den yparchei pliroforia",
)  # fmt: skip


DEFAULT_WINDOW_SLACK = 3


def fact_present_loose(fact: str, answer: str) -> bool:
    """LOOSE match: normalised substring, or all fact tokens occur anywhere in the answer (any order, any distance).

    Over-credits: '25 kg' matches an answer that says '25 ... kg' about different things. Reported beside the
    bounded variant so the gap is visible.
    """
    nf, na = normalize(fact), normalize(answer)
    if not nf:
        raise ValueError("empty key fact")
    if nf in na:
        return True
    toks = set(tokenize(answer))
    return all(t in toks for t in tokenize(fact))


def fact_present(fact: str, answer: str, slack: int = DEFAULT_WINDOW_SLACK) -> bool:
    """BOUNDED match (default): normalised substring, or the fact tokens occur in order within a window of
    len(fact tokens) + `slack` answer tokens. Accent, case and final-sigma insensitive; numbers are tokens.
    """
    nf = normalize(fact)
    if not nf:
        raise ValueError("empty key fact")
    if nf in normalize(answer):
        return True
    ftoks, atoks = tokenize(fact), tokenize(answer)
    if not ftoks:
        return False
    span = len(ftoks) + slack
    for start, tok in enumerate(atoks):
        if tok != ftoks[0]:
            continue
        pos, end = 1, min(len(atoks), start + span)
        for j in range(start + 1, end):
            if pos < len(ftoks) and atoks[j] == ftoks[pos]:
                pos += 1
        if pos == len(ftoks):
            return True
    return False


def key_fact_coverage(answer: str, key_facts: Sequence[str], loose: bool = False) -> float:
    """Share of key facts matched in the answer (bounded by default). Raises when there are no key facts."""
    if not key_facts:
        raise ValueError("coverage needs key facts")
    match = fact_present_loose if loose else fact_present
    return sum(match(f, answer) for f in key_facts) / len(key_facts)


def citation_validity(cited: Sequence[str], retrieved: Sequence[str], corpus_ids: set[str]) -> float | None:
    """Share of cited chunks that exist in the corpus AND were retrieved. None when nothing is cited.

    Existence/retrieval only; whether a chunk supports its sentence needs a human or judge (rubric item 2).
    """
    if not cited:
        return None
    retrieved_set = set(retrieved)
    return sum(c in corpus_ids and c in retrieved_set for c in cited) / len(cited)


def greek_script_ratio(answer: str) -> float:
    """Share of Greek letters among letters (delegates to text.normalize.greek_ratio)."""
    return greek_ratio(answer)


def _contains_run(tokens: list[str], run: list[str]) -> bool:
    n = len(run)
    return n > 0 and any(tokens[i : i + n] == run for i in range(len(tokens) - n + 1))


def is_not_found(
    answer: str, markers: Sequence[str] = DEFAULT_NOT_FOUND_MARKERS, key_facts: Sequence[str] = ()
) -> bool:
    """True if the answer contains an explicit not-found marker as whole words (token-run match, so 'not found'
    does not fire inside 'cannot be found out' fragments and punctuation does not matter).

    An answer that contains all the given key facts is not counted as not-found: it answered, and merely hedged.
    """
    if key_facts and all(fact_present(f, answer) for f in key_facts):
        return False
    toks = tokenize(answer)
    return any(_contains_run(toks, tokenize(m)) for m in markers)


def not_found_precision_recall(
    predicted: Sequence[bool], truth_unanswerable: Sequence[bool]
) -> dict[str, float | None]:
    """Precision/recall of the not-found behaviour; positive class = item is unanswerable.

    A value is None when its denominator is zero (no predictions / no unanswerable items), never silently 0.
    """
    if len(predicted) != len(truth_unanswerable):
        raise ValueError("length mismatch")
    tp = sum(p and t for p, t in zip(predicted, truth_unanswerable, strict=True))
    n_pred, n_true = sum(predicted), sum(truth_unanswerable)
    return {
        "precision": tp / n_pred if n_pred else None,
        "recall": tp / n_true if n_true else None,
        "n_pred_not_found": n_pred,
        "n_unanswerable": n_true,
    }


@dataclass(frozen=True)
class AnswerRecord:
    """One system answer for one item; `item` fields are passed flat to keep this module schema-independent."""

    item_id: str
    answer: str
    answerable: bool
    key_facts: tuple[str, ...] = ()
    cited: tuple[str, ...] = ()
    retrieved: tuple[str, ...] = ()
    source_doc_id: str = ""  # cluster key for the document-level bootstrap


def cluster_bootstrap_ci(
    values: Sequence[float],
    clusters: Sequence[str] | None = None,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Percentile bootstrap of the mean, resampling whole clusters (source documents) when given.

    Items from one document are correlated, so an item-level bootstrap is too narrow. Without `clusters` this is
    the plain item bootstrap. Returns (mean, lower, upper); one cluster gives a degenerate interval.
    """
    a = np.asarray(values, dtype=float)
    if a.size == 0:
        raise ValueError("no values")
    if clusters is None:
        return bootstrap_ci(a, seed=seed, n_boot=n_boot, alpha=alpha)
    if len(clusters) != a.size:
        raise ValueError("clusters and values differ in length")
    ids = sorted(set(clusters))
    sums = np.array([a[[c == k for c in clusters]].sum() for k in ids])
    cnts = np.array([sum(c == k for c in clusters) for k in ids], dtype=float)
    point = float(a.mean())
    if len(ids) < 2:
        return point, point, point
    idx = np.random.default_rng(seed).integers(0, len(ids), size=(n_boot, len(ids)))
    boots = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return point, float(lo), float(hi)


def paired_bootstrap(
    a: Sequence[float],
    b: Sequence[float],
    clusters: Sequence[str] | None = None,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, float | bool]:
    """Paired bootstrap of mean(a - b) over per-item scores of two systems on the SAME items (same order).

    Use this, not two overlapping unpaired intervals, to claim one system beats another. `excludes_zero` is a
    CI statement at level 1 - alpha, not a corrected multiple-comparison claim.
    """
    if len(a) != len(b):
        raise ValueError("paired scores differ in length")
    diffs = [x - y for x, y in zip(a, b, strict=True)]
    mean, lo, hi = cluster_bootstrap_ci(diffs, clusters, n_boot=n_boot, alpha=alpha, seed=seed)
    return {"mean_diff": mean, "lower": lo, "upper": hi, "n": len(diffs), "excludes_zero": lo > 0 or hi < 0}


def evaluate_answers(
    records: Sequence[AnswerRecord],
    corpus_ids: set[str],
    greek_threshold: float = 0.9,
    seed: int = 0,
    cluster_by_doc: bool = False,
) -> dict[str, object]:
    """Aggregate metrics with bootstrap CIs ({'mean','lower','upper','n'}); empty groups give None.

    Reports key-fact coverage both bounded (primary) and loose, citation validity (of answers that cite) beside
    `cited_answer_rate` (share of answerable answers that cite at all), and `greek_ok_share` (G3 wants >= 0.95).
    `cluster_by_doc` resamples source documents (records need `source_doc_id`) instead of items.
    """
    if not records:
        raise ValueError("no records")
    if cluster_by_doc and not all(r.source_doc_id for r in records):
        raise ValueError("cluster_by_doc needs source_doc_id on every record")

    def ci(pairs: list[tuple[float, str]]) -> dict[str, float] | None:
        if not pairs:
            return None
        vals = [v for v, _ in pairs]
        m, lo, hi = cluster_bootstrap_ci(vals, [c for _, c in pairs] if cluster_by_doc else None, seed=seed)
        return {"mean": m, "lower": lo, "upper": hi, "n": len(vals)}

    ans = [r for r in records if r.answerable]
    cov = [(key_fact_coverage(r.answer, r.key_facts), r.source_doc_id) for r in ans if r.key_facts]
    cov_loose = [(key_fact_coverage(r.answer, r.key_facts, loose=True), r.source_doc_id) for r in ans if r.key_facts]
    cites = [
        (v, r.source_doc_id) for r in ans if (v := citation_validity(r.cited, r.retrieved, corpus_ids)) is not None
    ]
    cited_rate = [(float(bool(r.cited)), r.source_doc_id) for r in ans]
    greek = [(float(greek_script_ratio(r.answer) >= greek_threshold), r.source_doc_id) for r in records]
    nf = not_found_precision_recall(
        [is_not_found(r.answer, key_facts=r.key_facts if r.answerable else ()) for r in records],
        [not r.answerable for r in records],
    )
    return {
        "key_fact_coverage": ci(cov),
        "key_fact_coverage_loose": ci(cov_loose),
        "citation_validity": ci(cites),
        "cited_answer_rate": ci(cited_rate),
        "greek_ok_share": ci(greek),
        "not_found": nf,
        "n_records": len(records),
        "bootstrap_unit": "source_doc" if cluster_by_doc else "item",
    }
