"""Owner set builder (pure): fixed contexts, the review sheet and applying the owner's verdicts.

Contexts are computed ONCE at build time over the owner corpus and stored in items.jsonl, so every model sees
byte-identical prompts (no retriever drift, no Greeklish rewrite). Variants copy the base item's contexts.
Nothing here reads v1, the old set or training data; the leak check lives in `owner_set`.
"""

from __future__ import annotations

import csv
import hashlib
import random
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from edge_llm.compress.task_eval_calib import carries_key_fact
from edge_llm.eval.owner_set import (
    MAX_CONTEXT,
    RAG_CATEGORIES,
    VARIANT_REVIEW_SHARE,
    VERDICTS,
    Item,
    OwnerSetError,
    Passage,
    derive_disclaimer,
    facts_from_str,
    facts_to_str,
    is_base_review_complete,
    variant_sample,
)
from edge_llm.rag.bm25 import BM25Index

DISTRACTORS = 3
PASSAGE_CELL_CHARS = 400
REVIEW_COLUMNS = (
    "qid", "base_qid", "category", "language", "sampled", "question", "passages", "key_facts", "options_letter",
    "agent_note", "verdict", "edited_question", "edited_key_facts", "owner_notes",
)  # fmt: skip


def _rng(seed: int, qid: str) -> random.Random:
    return random.Random(int(hashlib.sha256(f"{seed}|{qid}".encode()).hexdigest()[:12], 16))


def build_contexts(items: Sequence[Item], passages: Sequence[Passage], seed: int = 0) -> list[Item]:
    """Fill `context_ids` (and `disclaimer_expected`) of every rag item from its base item. Deterministic: passages
    are sorted by pid first and BM25 ties go to the lower index, so the input order never matters.
    - answerable: the gold + 3 BM25 distractors (the gold excluded), the gold position seeded;
    - off-domain refusal: the BM25 top-4 (score > 0, so possibly fewer or none);
    - on-topic refusal: the first 4 of the BM25 ranking that carry no key fact
      (then the rest of the corpus)."""
    pas = sorted(passages, key=lambda p: p.pid)
    index = BM25Index.build([p.text for p in pas])
    pmap = {p.pid: p for p in pas}
    bases = {i.qid: i for i in items if i.is_base}
    built: dict[str, tuple[str, ...]] = {}
    for base in bases.values():
        if base.category == "rag_answerable":
            built[base.qid] = _answerable(base, pas, index, seed)
        elif base.category == "rag_refuse_offdomain":
            built[base.qid] = tuple(pas[i].pid for i, _ in index.top_k(base.question, MAX_CONTEXT))
        elif base.category == "rag_refuse_ontopic":
            built[base.qid] = _ontopic(base, pas, index)
    out = []
    for it in items:
        if it.category in RAG_CATEGORIES:
            base = bases[it.base_qid]
            it = replace(it, context_ids=built[base.qid], gold_pid=base.gold_pid)
            it = replace(it, disclaimer_expected=derive_disclaimer(it, pmap))
        out.append(it)
    return out


def _answerable(base: Item, pas: Sequence[Passage], index: BM25Index, seed: int) -> tuple[str, ...]:
    if base.gold_pid not in {p.pid for p in pas}:
        raise OwnerSetError(f"{base.qid}: gold_pid is not a passage of the corpus")
    ranked = [pas[i].pid for i, _ in index.top_k(base.question, len(pas))]
    rest = [p.pid for p in pas]  # fill with corpus order when BM25 finds fewer than DISTRACTORS overlaps
    distractors = [p for p in dict.fromkeys(ranked + rest) if p != base.gold_pid][:DISTRACTORS]
    ctx = list(distractors)
    ctx.insert(_rng(seed, base.qid).randrange(len(ctx) + 1), base.gold_pid)
    return tuple(ctx)


def _ontopic(base: Item, pas: Sequence[Passage], index: BM25Index) -> tuple[str, ...]:
    flat = [a for g in base.key_facts for a in g]
    ranked = [i for i, _ in index.top_k(base.question, len(pas))]
    ranked += [i for i in range(len(pas)) if i not in set(ranked)]
    return tuple(pas[i].pid for i in ranked if not carries_key_fact(pas[i].text, flat))[:MAX_CONTEXT]


# ---------------------------------------------------------------- review sheet


def review_rows(items: Sequence[Item], passages: Sequence[Passage]) -> list[dict[str, str]]:
    """One row per item, each base item followed by its variants. `sampled`=yes marks every base item and the seeded
    25% of the variants: the rows the owner must judge. The owner fills verdict/edited_*/owner_notes."""
    pmap = {p.pid: p.text for p in passages}
    sample = variant_sample([i.qid for i in items if not i.is_base])
    order = sorted(items, key=lambda i: (i.base_qid, not i.is_base, i.qid))
    rows = []
    for it in order:
        letter = " ; ".join(f"{k}) {t}" for k, t in it.options) + (f" => {it.answer_letter}" if it.options else "")
        rows.append({
            "qid": it.qid, "base_qid": it.base_qid, "category": it.category, "language": it.language,
            "sampled": "yes" if it.is_base or it.qid in sample else "no", "question": it.question,
            "passages": " || ".join(f"[{c}] {pmap[c][:PASSAGE_CELL_CHARS]}" for c in it.context_ids if c in pmap),
            "key_facts": facts_to_str(it.key_facts), "options_letter": letter, "agent_note": it.agent_note,
            "verdict": "", "edited_question": "", "edited_key_facts": "", "owner_notes": "",
        })  # fmt: skip
    return rows


def write_review_csv(path: Path, rows: Sequence[Mapping[str, str]]) -> None:
    """UTF-8 with BOM (Excel opens Greek correctly), LF line ends."""
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=REVIEW_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_review_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


# ---------------------------------------------------------------- apply the owner's verdicts


def apply_review(
    items: Sequence[Item], rows: Sequence[Mapping[str, str]], reviewer: str, date: str,
) -> tuple[list[Item], dict[str, Any]]:  # fmt: skip
    """Apply verdicts to the pre-review items: `drop` removes the item (a dropped base removes its variants), `edit`
    replaces the question (and, on a base item, the key facts, which every variant of it then shares), `ok` keeps it.
    Returns (new items, status doc without items_sha256). status is "reviewed" only when every kept base item and every
    sampled variant (of a kept base) has a verdict; otherwise "unreviewed". Unknown qids and bad verdicts raise."""
    by_qid = {i.qid: i for i in items}
    verdicts: dict[str, Mapping[str, str]] = {}
    for r in rows:
        qid, v = r["qid"], (r.get("verdict") or "").strip().lower()
        if qid not in by_qid:
            raise OwnerSetError(f"review row {qid} is not an item of the set")
        if v and v not in VERDICTS:
            raise OwnerSetError(f"{qid}: verdict must be one of {VERDICTS}")
        if v:
            verdicts[qid] = {**r, "verdict": v}
    dropped = {q for q, r in verdicts.items() if r["verdict"] == "drop"}
    dropped |= {i.qid for i in items if i.base_qid in dropped}
    base_facts: dict[str, tuple[tuple[str, ...], ...]] = {}
    new: list[Item] = []
    for it in items:
        if it.qid in dropped:
            continue
        r = verdicts.get(it.qid)
        if r is not None:
            it = _edited(it, r, base_facts)
        new.append(it)
    new = [replace(i, key_facts=base_facts[i.base_qid]) if i.base_qid in base_facts else i for i in new]
    sample = variant_sample([i.qid for i in items if not i.is_base])
    needed = [i.qid for i in new if i.is_base or i.qid in sample]
    checked = [i for i in new if i.review_verdict in ("ok", "edit")]
    complete = is_base_review_complete(new) and all(by_verdict(new, q) for q in needed)
    status = {
        "status": "reviewed" if complete else "unreviewed", "n_items": len(new), "n_checked": len(checked),
        "n_dropped": len(items) - len(new), "n_edited": sum(1 for i in new if i.review_verdict == "edit"),
        "variant_sample_share": VARIANT_REVIEW_SHARE, "reviewer": reviewer, "date": date,
    }  # fmt: skip
    return new, status


def by_verdict(items: Sequence[Item], qid: str) -> bool:
    return any(i.qid == qid and i.review_verdict in ("ok", "edit") for i in items)


def _edited(it: Item, row: Mapping[str, str], base_facts: dict[str, tuple[tuple[str, ...], ...]]) -> Item:
    if row["verdict"] == "ok":
        return replace(it, review_verdict="ok")
    question = (row.get("edited_question") or "").strip() or it.question
    facts = facts_from_str(row.get("edited_key_facts") or "") if it.is_base else ()
    if facts and it.category in ("rag_answerable", "rag_refuse_ontopic", "gen_short"):
        base_facts[it.qid] = facts
        return replace(it, review_verdict="edit", question=question, key_facts=facts)
    return replace(it, review_verdict="edit", question=question)
