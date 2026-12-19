"""SFT data, part 2 (phase A2b): build the chat-template-ready training examples, check leaks, write the manifest.

Pure like `sft_data`: no tokenizer, model, network or clock needed. An example is
`prompt` (= `rag.prompt.build_prompt(question, context)`, byte for byte, ending where the assistant answer starts) and
`completion` (= the answer + `<|im_end|>`), so `prompt + completion` is the full chatml/Qwen3 training text (the empty
think block is part of the prompt).

CONTEXT CONSTRUCTION (same retrieval as the eval, restricted to the example's own split pool). The eval builds its
`top4` context with `compress.task_eval.build_retriever` (BM25, top 4, ties to the lower index) and the Greeklish
retrieval-only query rewrite `greeklish_query_fn`. This module calls exactly those functions, on an `EvalSet` made of
the passages of ONE split only (train passages for train examples, val passages for val examples); test-side
passages, v1 and every other text never enter a pool. A context holds the 0 to 4 passages BM25 returns (an English
question shares no word with the Greek passages, so its context is empty, as in the eval). Example kinds:

- `answer`: the BM25 top-4 over the split pool; the gold passage sits at its natural rank (`context_mode`
  "natural"). When BM25 misses the gold (all English questions, a few others) the gold is inserted into the top-3
  at a seeded position (`context_mode` "gold_forced"); the answer cites the gold's position either way.
- `refusal_gold_not_retrieved`: a share (`GOLD_ABSENT_SHARE`) of the answerable question variants, shown instead with
  the BM25 top-4 of the pool WITHOUT its gold passage (and without any passage holding all its key facts); the target is
  the refusal (the model must refuse when the evidence is missing). The same question also has a gold-present example.
- `refusal_on_topic_no_gold`: on-topic questions the pool does not answer, with BM25 near-miss contexts. Two sources,
  neither invents a fact: (1) the authored `near_domain` out-of-corpus questions of the split; (2) answerable question
  variants reused with their gold passage AND every passage holding any of their key facts removed from the pool, so no
  context passage carries the answer (`context_mode` "gold_removed_scrubbed").
- `refusal_off_domain`: the authored `off_domain` and `chitchat` out-of-corpus questions, BM25 contexts (often empty or
  weak, like the eval's `ooc_top4`).

The refusal target is the app's exact refusal sentence.
"""

from __future__ import annotations

import hashlib
import math
import random
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

from edge_llm.compress import task_eval as te
from edge_llm.eval.answer_metrics import fact_present
from edge_llm.rag.prompt import build_prompt
from edge_llm.text.normalize import normalize, tokenize
from edge_llm.train.sft_data import (
    REFUSAL_TARGET,
    OldDev,
    SftDataError,
    render_answer,
)

SEED = 0
TOP_K = te.TOP_K  # passages shown per prompt: the eval's value
REFUSAL_SHARE = 0.25  # refusals / all examples, per split
GOLD_ABSENT_SHARE = 0.10  # answerable variants shown without their gold passage (refusal target); see the manifest
ON_TOPIC_SHARE_OF_REST = 0.5  # of the refusals beyond the gold-absent ones, the share that is on-topic-no-gold
IM_END = "<|im_end|>"
SHINGLE = 8  # words per shingle of the corpus-overlap scan
JACCARD_MAX = 0.8  # near-duplicate guard against the held-out v1 questions (normalised, accent-folded)
KIND_ANSWER = "answer"
KIND_GOLD_ABSENT = "refusal_gold_not_retrieved"
KIND_ON_TOPIC = "refusal_on_topic_no_gold"
KIND_OFF_DOMAIN = "refusal_off_domain"
REFUSAL_KINDS = (KIND_OFF_DOMAIN, KIND_ON_TOPIC, KIND_GOLD_ABSENT)
GreeklishFn = Callable[[str, str, int], str]  # (greek text, qid, index) -> Greeklish


def _rng(example_id: str) -> random.Random:
    return random.Random(f"{SEED}|{example_id}")


def _rank(example_id: str) -> str:
    return hashlib.sha256(f"sft-v1-rank|{example_id}".encode()).hexdigest()


def question_variants(old: OldDev, answers: Mapping[str, Mapping[str, Any]], greeklish_fn: GreeklishFn) -> list[dict]:
    """Every answerable dev question in all four scripts with the answer row it takes its target from. Informal
    variants come from the committed file, English questions from theirs, Greeklish variants are rule-generated from
    the Greek base question (`<qid>-gl`) and labelled so. Every variant carries `base_qid` (the base question it shares
    its answer sentences with; a Greek or English question is its own base)."""
    out: list[dict] = []
    for q in old.questions:
        base = q["base_qid"] or q["qid"]
        row = answers[base if q["language"] == "el_informal" else q["qid"]]
        out.append({**q, "origin": "file", "answer_row": row, "base_qid": base})
        if q["language"] == "el":
            text = greeklish_fn(q["question"], q["qid"], q["row_index"])
            out.append({
                **q, "qid": f"{q['qid']}-gl", "question": text, "language": "greeklish", "origin": "rule",
                "answer_row": row, "base_qid": q["qid"],
            })  # fmt: skip
    return out


class SplitRetriever:
    """The eval's retrieval (`task_eval.build_retriever` + `greeklish_query_fn`) over one split's passages, minus an
    optional set of excluded passage ids. Built lazily and cached; nothing is re-implemented here."""

    def __init__(self, passages: Mapping[str, str], pool: Sequence[str]) -> None:
        self._passages = passages
        self._pool = sorted(pool)
        self._cache: dict[tuple[str, ...], tuple[tuple[str, ...], Callable[[str], list[int]]]] = {}

    def top(self, question: str, exclude: Iterable[str] = ()) -> list[str]:
        gone = set(exclude)
        ids = tuple(i for i in self._pool if i not in gone)
        if ids not in self._cache:
            ev = te.EvalSet(
                passage_ids=ids, passage_text={i: self._passages[i] for i in ids},
                passage_side=dict.fromkeys(ids, "dev"), questions=(), split_id=te.SPLIT_ID, snapshot_hash="n/a",
            )  # fmt: skip
            self._cache[ids] = (ids, te.build_retriever(ev, te.greeklish_query_fn(ev)))
        pool_ids, retrieve = self._cache[ids]
        return [pool_ids[i] for i in retrieve(question)]


def _example(
    ex_id: str, kind: str, mode: str, q: Mapping[str, Any], split: str, context_ids: list[str],
    passages: Mapping[str, str], gold: str | None, answer: str, answer_id: str | None = None,
) -> dict[str, Any]:  # fmt: skip
    prompt = build_prompt(q["question"], [passages[i] for i in context_ids])
    return {
        "id": ex_id, "split": split, "script": q["language"], "kind": kind, "context_mode": mode, "qid": q["qid"],
        "base_qid": q["base_qid"], "origin": q.get("origin", "file"), "gold_id": gold, "answer_id": answer_id,
        "gold_index": context_ids.index(gold) + 1 if gold in context_ids else None, "context_ids": context_ids,
        "question": q["question"], "prompt": prompt, "completion": answer + IM_END,
    }  # fmt: skip


def _scrubbed(passages: Mapping[str, str], facts: Sequence[str], mode: str) -> Callable[[str], bool]:
    """True for a passage that must leave the pool: it holds any key fact (mode "any") or all of them ("all")."""
    pick = any if mode == "any" else all
    return lambda pid: bool(facts) and pick(fact_present(f, passages[pid]) for f in facts)


def _excluded(q: Mapping[str, Any], pool: Sequence[str], passages: Mapping[str, str], mode: str) -> list[str]:
    """Pool passages removed for a gold-absent context: the gold, plus the fact-bearing passages."""
    hit = _scrubbed(passages, q["key_facts"], mode)
    return sorted({q["gold_id"], *(p for p in pool if hit(p))})


def _answer(q: Mapping[str, Any], retr: SplitRetriever, passages: Mapping[str, str]) -> dict:
    ex_id = f"sft-a-{q['qid']}"
    ctx = retr.top(q["question"])
    mode = "natural"
    if q["gold_id"] not in ctx:
        rng = _rng(ex_id)
        ctx = ctx[: TOP_K - 1]
        ctx.insert(rng.randrange(len(ctx) + 1), q["gold_id"])
        mode = "gold_forced"
    row = q["answer_row"]
    answer = render_answer(row["answer_sentences"], ctx.index(q["gold_id"]) + 1, row["needs_disclaimer"])
    return _example(ex_id, KIND_ANSWER, mode, q, q["split"], ctx, passages, q["gold_id"], answer, row["id"])


def _gold_absent(q: Mapping[str, Any], mode: str, retr: SplitRetriever, pool: Sequence[str],
                 passages: Mapping[str, str]) -> dict | None:  # fmt: skip
    """A refusal example for an answerable variant whose gold passage (and, per `mode`, fact-bearing passages) are out
    of the pool; None when BM25 finds nothing (an empty context is not a near miss)."""
    scrub = "all" if mode == "gold_removed" else "any"
    ctx = retr.top(q["question"], _excluded(q, pool, passages, scrub))
    if not ctx:
        return None
    kind, prefix = (KIND_GOLD_ABSENT, "sft-g") if mode == "gold_removed" else (KIND_ON_TOPIC, "sft-n")
    return _example(f"{prefix}-{q['qid']}", kind, mode, q, q["split"], ctx,
                    passages, None, REFUSAL_TARGET)  # fmt: skip


def _ooc_example(r: Mapping[str, Any], retr: SplitRetriever, passages: Mapping[str, str]) -> dict:
    kind = KIND_ON_TOPIC if r["kind"] == "near_domain" else KIND_OFF_DOMAIN
    ctx = retr.top(r["question"])
    q = {**r, "base_qid": r["base_qid"], "origin": "file"}
    return _example(f"sft-r-{r['qid']}", kind, "natural_no_gold", q, r["split"], ctx, passages, None, REFUSAL_TARGET)


def split_plan(n_variants: int) -> dict[str, int]:
    """Row budget of one split from its number of answerable variants: gold-absent refusals, the refusals beyond them
    (`rest`), their on-topic part, and the total so refusals are REFUSAL_SHARE of all rows."""
    gold_absent = round(GOLD_ABSENT_SHARE * n_variants)
    answers = n_variants - gold_absent
    refusals = round(REFUSAL_SHARE / (1 - REFUSAL_SHARE) * answers)
    rest = max(refusals - gold_absent, 0)
    on_topic = math.ceil(ON_TOPIC_SHARE_OF_REST * rest)
    return {"gold_absent": gold_absent, "answers": answers, "refusals": refusals, "on_topic": on_topic,
            "off_domain": rest - on_topic}  # fmt: skip


def build_examples(
    old: OldDev,
    answers: Mapping[str, Mapping[str, Any]],
    greeklish_fn: GreeklishFn,
) -> tuple[list[dict[str, Any]], dict[str, int]]:  # fmt: skip
    """All SFT examples, sorted by id, and the counts of what could not be built. Per split (see `split_plan`): the
    gold-absent variants (seeded rank) become refusals, the others answers; on-topic-no-gold refusals are the split's
    near_domain out-of-corpus questions first, then reused variants with their gold and fact-bearing passages removed;
    off-domain refusals are the split's off_domain / chitchat out-of-corpus questions (seeded order)."""
    pools = {s: sorted(i for i, sp in old.passage_split.items() if sp == s) for s in ("train", "val")}
    variants = question_variants(old, answers, greeklish_fn)
    dropped = {"gold_absent_short": 0, "on_topic_short": 0, "off_domain_short": 0}
    examples: list[dict[str, Any]] = []
    for split in ("train", "val"):
        pool, retr = pools[split], SplitRetriever(old.passages, pools[split])
        mine = sorted((q for q in variants if q["split"] == split), key=lambda q: _rank(f"g|{q['qid']}"))
        plan = split_plan(len(mine))
        absent = [e for e in (_gold_absent(q, "gold_removed", retr, pool, old.passages) for q in mine) if e]
        absent = absent[: plan["gold_absent"]]
        dropped["gold_absent_short"] += plan["gold_absent"] - len(absent)
        gone = {e["qid"] for e in absent}
        answered = [_answer(q, retr, old.passages) for q in mine if q["qid"] not in gone]
        ooc = sorted((r for r in old.ooc if r["split"] == split), key=lambda r: _rank(f"o|{r['qid']}"))
        near = [_ooc_example(r, retr, old.passages) for r in ooc if r["kind"] == "near_domain"]
        near = [e for e in near if e["context_ids"]][: plan["on_topic"]]
        derived = (_gold_absent(q, "gold_removed_scrubbed", retr, pool, old.passages)
                   for q in sorted(mine, key=lambda q: _rank(f"n|{q['qid']}")))  # fmt: skip
        extra = [e for e in derived if e][: plan["on_topic"] - len(near)] if len(near) < plan["on_topic"] else []
        dropped["on_topic_short"] += plan["on_topic"] - len(near) - len(extra)
        off = [_ooc_example(r, retr, old.passages) for r in ooc if r["kind"] != "near_domain"][: plan["off_domain"]]
        dropped["off_domain_short"] += plan["off_domain"] - len(off)
        examples += answered + absent + near + extra + off
    return sorted(examples, key=lambda e: e["id"]), dropped


# ---------------------------------------------------------------- leak checks


def _shingles(text: str, n: int = SHINGLE) -> set[tuple[str, ...]]:
    words = tokenize(text)
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def find_leaks(
    examples: Sequence[Mapping[str, Any]],
    forbidden_passages: Mapping[str, str],
    forbidden_questions: Mapping[str, str],
) -> list[str]:  # fmt: skip
    """Human-readable leak findings (empty = none). An example leaks when its prompt contains a forbidden passage
    text (normalised), when its question equals a forbidden question (normalised), or when its id, qid, base qid or
    gold id is a forbidden id (a qid or passage id of the held-out sides)."""
    findings: list[str] = []
    passage_norm = {pid: normalize(t) for pid, t in forbidden_passages.items()}
    question_norm = {normalize(t): qid for qid, t in forbidden_questions.items()}
    ids = {k.split(":", 1)[-1] for k in (*forbidden_passages, *forbidden_questions)}  # keys are "source:id"
    for e in examples:
        prompt_norm = normalize(e["prompt"])
        findings += [f"{e['id']}: contains passage {pid}" for pid, t in passage_norm.items() if t and t in prompt_norm]
        if normalize(e["question"]) in question_norm:
            findings.append(f"{e['id']}: question equals {question_norm[normalize(e['question'])]}")
        used = {e["id"], e["qid"], e.get("base_qid"), e.get("gold_id"), *e["context_ids"]}
        findings += [f"{e['id']}: uses held-out id {i}" for i in sorted(used & ids)]
    return findings


def corpus_overlap(examples: Sequence[Mapping[str, Any]], texts: Iterable[str]) -> int:
    """Number of distinct 8-word shingles of the example prompts and completions that occur in any of `texts` (a
    streamed external text). 0 = no overlap. Used on the calibration/held-out text and on private files when present."""
    mine: set[tuple[str, ...]] = set()
    for e in examples:
        mine |= _shingles(e["prompt"] + " " + e["completion"])
    hits: set[tuple[str, ...]] = set()
    for text in texts:
        hits |= _shingles(text) & mine
    return len(hits)


def jaccard_max(questions: Sequence[str], others: Sequence[str]) -> tuple[float, str, str]:
    """Largest token-set Jaccard between any question and any of `others` (normalised, accent-folded), with the pair."""
    other_sets = [(frozenset(tokenize(o)), o) for o in others]
    best = (0.0, "", "")
    for q in questions:
        a = frozenset(tokenize(q))
        for b, o in other_sets:
            score = len(a & b) / len(a | b) if a | b else 0.0
            if score > best[0]:
                best = (score, q, o)
    return best


# ---------------------------------------------------------------- tokens, counts, manifest


def percentiles(values: Sequence[int]) -> dict[str, int | None]:
    """min, p50, p90, p99 and max (nearest rank) of a list of lengths; None values when empty."""
    if not values:
        return dict.fromkeys(("min", "p50", "p90", "p99", "max"))
    v = sorted(values)
    pick = lambda p: v[min(len(v) - 1, max(0, -(-p * len(v) // 100) - 1))]  # noqa: E731
    return {"min": v[0], "p50": pick(50), "p90": pick(90), "p99": pick(99), "max": v[-1]}


def token_checks(
    examples: Sequence[Mapping[str, Any]], encode: Callable[[str], list[int]], max_seq: int
) -> tuple[list[dict[str, Any]], dict[str, Any]]:  # fmt: skip
    """Drop over-length examples (counted) and verify `encode(prompt + completion) == encode(prompt) +
    encode(completion)` for every kept one (mismatches counted, never silently accepted). Returns kept, stats."""
    kept, lengths, mismatches, too_long = [], [], [], 0
    for e in examples:
        full = encode(e["prompt"] + e["completion"])
        if len(full) > max_seq:
            too_long += 1
            continue
        if full != encode(e["prompt"]) + encode(e["completion"]):
            mismatches.append(e["id"])
        kept.append(dict(e))
        lengths.append(len(full))
    stats = {"max_seq": max_seq, "dropped_over_length": too_long, "token_percentiles": percentiles(lengths),
             "tokenisation_mismatches": len(mismatches), "mismatch_ids": mismatches[:10]}  # fmt: skip
    return kept, stats


def counts(examples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Counts per split, script, kind, split x script, the refusal share and breakdown per split, and the number of
    DISTINCT base questions and answers per split (rows are not independent: four script variants share one answer)."""

    def tally(key: Callable[[Mapping[str, Any]], str]) -> dict[str, int]:
        out: dict[str, int] = {}
        for e in examples:
            out[key(e)] = out.get(key(e), 0) + 1
        return dict(sorted(out.items()))

    by_split = tally(lambda e: e["split"])
    refusals = tally(lambda e: e["split"] if e["kind"] != KIND_ANSWER else "")
    splits = sorted(by_split)

    def distinct(split: str, field: str, only_answers: bool = False) -> int:
        return len(
            {e[field] for e in examples if e["split"] == split and (e["kind"] == KIND_ANSWER or not only_answers)}
        )

    return {
        "n_examples": len(examples), "per_split": by_split, "per_script": tally(lambda e: e["script"]),
        "per_kind": tally(lambda e: e["kind"]), "per_split_script": tally(lambda e: f"{e['split']}/{e['script']}"),
        "per_split_kind": tally(lambda e: f"{e['split']}/{e['kind']}"),
        "per_context_mode": tally(lambda e: e["context_mode"]),
        "refusal_share_per_split": {s: round(refusals.get(s, 0) / n, 4) for s, n in by_split.items()},
        "refusal_share": round(sum(e["kind"] != KIND_ANSWER for e in examples) / len(examples), 4)
        if examples
        else None,
        "refusal_breakdown": {k: sum(e["kind"] == k for e in examples) for k in REFUSAL_KINDS},
        "distinct_base_questions_per_split": {s: distinct(s, "base_qid") for s in splits},
        "distinct_answered_base_questions_per_split": {s: distinct(s, "base_qid", True) for s in splits},
        "distinct_answers_per_split": {s: distinct(s, "answer_id", True) for s in splits},
        "n_distinct_train_passages": len({e["gold_id"] for e in examples if e["split"] == "train" and e["gold_id"]}),
        "n_distinct_val_passages": len({e["gold_id"] for e in examples if e["split"] == "val" and e["gold_id"]}),
    }  # fmt: skip


def completion_text(example: Mapping[str, Any]) -> str:
    """The answer without the end-of-turn token."""
    return example["completion"].removesuffix(IM_END)


def assert_no_empty(examples: Sequence[Mapping[str, Any]]) -> None:
    """Every example has a non-empty prompt and answer, and a base question."""
    bad = [e["id"] for e in examples if not e["prompt"] or not completion_text(e).strip() or not e.get("base_qid")]
    if bad:
        raise SftDataError(f"empty prompt, answer or base_qid in {bad[:5]}")
