"""Owner model-comparison set: schema, loader (sha, review gate, leak gate, privacy gate) and leak checks.

Pure: nothing is read at import time. This set is an OWNER ACCEPTANCE CHECK, never training, few-shot, prompt-design or
threshold-tuning data (see data/eval/owner_set/SCHEMA.md). Its text is private (`data/private/owner_set/<v>/`);
only the text-free manifest is committed. Every message and report produced here names qids/ids and scores, never
question, passage or answer text.

Files of a set directory: `passages.jsonl`, `items.jsonl` (the hashed set files), `review_status.json`, `manifest.json`
(and `review.csv`, `items.pre_review.jsonl`, which the tools write and the loader ignores).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from edge_llm.compress.task_eval_calib import carries_key_fact
from edge_llm.compress.task_eval_quality import fact_present_normalised
from edge_llm.eval.answer_metrics import fact_present
from edge_llm.text.normalize import tokenize
from edge_llm.train.sft_data import needs_disclaimer

SET_VERSION = "v0"
SET_FILES = ("items.jsonl", "passages.jsonl")  # hashed, sorted by name (te.snapshot_hash algorithm)
MANIFEST_FILE = "manifest.json"
REVIEW_STATUS_FILE = "review_status.json"

CATEGORIES = ("rag_answerable", "rag_refuse_offdomain", "rag_refuse_ontopic", "gen_short", "gen_mc")
RAG_CATEGORIES = CATEGORIES[:3]
LANGUAGES = ("el", "en", "greeklish", "el_informal")
OPTION_LETTERS = ("A", "B", "C", "D")
VERDICTS = ("ok", "edit", "drop")
PASSAGE_ORIGINS = ("invented-agent", "owner-written")
ITEM_ORIGINS = ("invented-agent", "owner-written", "owner-real")
PUBLIC_ORIGIN = re.compile(r"^public-[A-Za-z0-9._+-]+$")
MAX_CONTEXT = 4
JACCARD_LIMIT = 0.6  # a question pair at or above this is a leak (accent-folded token-set Jaccard)
# Between two base items of the set itself only (near-duplicates). Template questions ("plural of X", "capital of Y")
# legitimately share most tokens, so this limit is stricter than the one against the reference corpora.
SELF_JACCARD_LIMIT = 0.85
SHINGLE = 8  # words per shingle of the passage-overlap check (same as sft_build.SHINGLE)
VARIANT_REVIEW_SHARE = 0.25
REVIEW_SALT = "owner-set-review-v0"
PASSAGE_KEYS = ("prompt", "completion", "answer", "answer_extractive", "text", "passage")  # text of reference rows
LABEL_UNREVIEWED = "UNREVIEWED"


class OwnerSetError(ValueError):
    """The set is malformed, changed since it was frozen, unreviewed, leaking, or misplaced. Messages carry no text."""


# ---------------------------------------------------------------- schema


@dataclass(frozen=True)
class Passage:
    pid: str
    text: str
    topic: str
    origin: str


@dataclass(frozen=True)
class Item:
    qid: str
    base_qid: str
    category: str
    language: str
    question: str
    origin: str
    review_verdict: str = ""
    context_ids: tuple[str, ...] = ()
    gold_pid: str = ""
    key_facts: tuple[tuple[str, ...], ...] = ()  # alternative groups: a fact counts when any alternative is present
    options: tuple[tuple[str, str], ...] = ()  # (letter, text), gen_mc only
    answer_letter: str = ""
    disclaimer_expected: bool = False
    agent_note: str = ""

    @property
    def is_base(self) -> bool:
        return self.qid == self.base_qid


def facts_to_str(groups: Sequence[Sequence[str]]) -> str:
    """Review-sheet rendering: groups joined by ' ; ', alternatives by ' | '."""
    return " ; ".join(" | ".join(g) for g in groups)


def facts_from_str(text: str) -> tuple[tuple[str, ...], ...]:
    groups = [tuple(a.strip() for a in g.split("|") if a.strip()) for g in text.split(";")]
    return tuple(g for g in groups if g)


def item_from_row(row: Mapping[str, Any]) -> Item:
    try:
        return Item(
            qid=str(row["qid"]), base_qid=str(row["base_qid"]), category=str(row["category"]),
            language=str(row["language"]), question=str(row["question"]), origin=str(row["origin"]),
            review_verdict=str(row.get("review_verdict", "")),
            context_ids=tuple(row.get("context_ids", ())), gold_pid=str(row.get("gold_pid", "")),
            key_facts=tuple(tuple(g) for g in row.get("key_facts", ())),
            options=tuple((k, row["options"][k]) for k in sorted(row.get("options", {}))),
            answer_letter=str(row.get("answer_letter", "")),
            disclaimer_expected=bool(row.get("disclaimer_expected", False)),
            agent_note=str(row.get("agent_note", "")),
        )  # fmt: skip
    except (KeyError, TypeError) as exc:
        raise OwnerSetError(f"an items row is missing or has a malformed field: {exc!r}") from exc


def item_to_row(it: Item) -> dict[str, Any]:
    row: dict[str, Any] = {
        "qid": it.qid, "base_qid": it.base_qid, "category": it.category, "language": it.language,
        "question": it.question, "origin": it.origin, "review_verdict": it.review_verdict,
    }  # fmt: skip
    if it.category in RAG_CATEGORIES:
        row["context_ids"] = list(it.context_ids)
    if it.gold_pid:
        row["gold_pid"] = it.gold_pid
    if it.key_facts:
        row["key_facts"] = [list(g) for g in it.key_facts]
    if it.options:
        row["options"] = dict(it.options)
        row["answer_letter"] = it.answer_letter
    row["disclaimer_expected"] = it.disclaimer_expected
    if it.agent_note:
        row["agent_note"] = it.agent_note
    return row


def passage_from_row(row: Mapping[str, Any]) -> Passage:
    try:
        return Passage(str(row["pid"]), str(row["text"]), str(row["topic"]), str(row["origin"]))
    except KeyError as exc:
        raise OwnerSetError(f"a passages row is missing field {exc}") from exc


def dump_jsonl(rows: Iterable[Mapping[str, Any]]) -> str:
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise OwnerSetError(f"{path.name} is missing from the set directory")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def derive_disclaimer(item: Item, passages: Mapping[str, Passage]) -> bool:
    """rag_answerable only: the question or its gold passage concerns doses, pesticides, spraying or health."""
    if item.category != "rag_answerable" or item.gold_pid not in passages:
        return False
    return needs_disclaimer(item.question) or needs_disclaimer(passages[item.gold_pid].text)


# ---------------------------------------------------------------- validation


def _fact_in(group: Sequence[str], text: str) -> bool:
    return any(fact_present(a, text) or fact_present_normalised(a, text) for a in group)


def validate(items: Sequence[Item], passages: Sequence[Passage]) -> list[str]:
    """Schema and consistency problems (empty list = valid). Messages name qids/pids only."""
    problems: list[str] = []
    pmap = {p.pid: p for p in passages}
    if len(pmap) != len(passages):
        problems.append("duplicate pid in passages")
    for p in passages:
        if not (p.text.strip() and p.topic.strip()):
            problems.append(f"{p.pid}: empty text or topic")
        if p.origin not in PASSAGE_ORIGINS and not PUBLIC_ORIGIN.match(p.origin):
            problems.append(f"{p.pid}: bad passage origin")
    by_qid = {i.qid: i for i in items}
    if len(by_qid) != len(items):
        problems.append("duplicate qid in items")
    for it in items:
        problems += _validate_item(it, by_qid, pmap)
    return problems


def _validate_item(it: Item, by_qid: Mapping[str, Item], pmap: Mapping[str, Passage]) -> list[str]:
    q, out = it.qid, []
    if it.category not in CATEGORIES:
        return [f"{q}: bad category"]
    if it.language not in LANGUAGES:
        out.append(f"{q}: bad language")
    if it.origin not in ITEM_ORIGINS and not PUBLIC_ORIGIN.match(it.origin):
        out.append(f"{q}: bad origin")
    if not it.question.strip():
        out.append(f"{q}: empty question")
    if it.review_verdict not in ("", "ok", "edit"):
        out.append(f"{q}: bad review_verdict")
    if any(not g or any(not a.strip() for a in g) for g in it.key_facts):
        out.append(f"{q}: empty key-fact group or alternative")
    base = by_qid.get(it.base_qid)
    if base is None:
        out.append(f"{q}: base_qid not in the set")
    elif base.category != it.category:
        out.append(f"{q}: category differs from its base")
    elif not it.is_base:
        out += _variant_drift(it, base)
    if it.category in RAG_CATEGORIES:
        out += _validate_rag(it, pmap)
    elif it.context_ids or it.gold_pid:
        out.append(f"{q}: general items carry no context")
    if it.category == "gen_short" and not it.key_facts:
        out.append(f"{q}: gen_short needs key_facts")
    if it.category == "gen_mc":
        letters = tuple(k for k, _ in it.options)
        if letters != OPTION_LETTERS or any(not t.strip() for _, t in it.options):
            out.append(f"{q}: gen_mc needs non-empty options A, B, C, D")
        if it.answer_letter not in OPTION_LETTERS:
            out.append(f"{q}: answer_letter must be one of A-D")
        if it.key_facts:
            out.append(f"{q}: gen_mc has no key_facts")
    elif it.options or it.answer_letter:
        out.append(f"{q}: only gen_mc has options")
    return out


def _variant_drift(it: Item, base: Item) -> list[str]:
    """A variant shares its base's contexts, gold, facts and answer letter (only question and language differ)."""
    same = (it.context_ids, it.gold_pid, it.key_facts, it.answer_letter) == (
        base.context_ids, base.gold_pid, base.key_facts, base.answer_letter)  # fmt: skip
    return [] if same else [f"{it.qid}: context, gold, key facts or letter differ from base {base.qid}"]


def _validate_rag(it: Item, pmap: Mapping[str, Passage]) -> list[str]:
    q, out = it.qid, []
    ctx = [pmap[c] for c in it.context_ids if c in pmap]
    if len(ctx) != len(it.context_ids) or len(set(it.context_ids)) != len(it.context_ids):
        out.append(f"{q}: context_ids unknown or repeated")
    if len(it.context_ids) > MAX_CONTEXT:
        out.append(f"{q}: more than {MAX_CONTEXT} context passages")
    flat = [a for g in it.key_facts for a in g]
    if it.category == "rag_answerable":
        gold = pmap.get(it.gold_pid)
        if gold is None or it.gold_pid not in it.context_ids:
            out.append(f"{q}: gold_pid missing or not in context_ids")
        elif not it.key_facts or not all(_fact_in(g, gold.text) for g in it.key_facts):
            out.append(f"{q}: key_facts missing or not all present in the gold passage")
        if it.disclaimer_expected != derive_disclaimer(it, pmap):
            out.append(f"{q}: disclaimer_expected differs from the derived value")
    else:
        if it.gold_pid:
            out.append(f"{q}: refuse items have no gold_pid")
        if it.disclaimer_expected:
            out.append(f"{q}: refuse items expect no disclaimer")
        if it.category == "rag_refuse_ontopic":
            if not it.key_facts or not it.context_ids:
                out.append(f"{q}: on-topic refusal needs key_facts and a context")
            if any(carries_key_fact(p.text, flat) for p in ctx):
                out.append(f"{q}: a context passage carries a key fact")
        elif it.key_facts:
            out.append(f"{q}: off-domain refusal has no key_facts")
    return out


# ---------------------------------------------------------------- hashing, manifest, review sample


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def set_sha256(directory: Path) -> str:
    """Name + NUL + bytes over the set files, sorted by name: the `task_eval.snapshot_hash` algorithm."""
    h = hashlib.sha256()
    for name in sorted(SET_FILES):
        h.update(name.encode() + b"\0" + (directory / name).read_bytes())
    return h.hexdigest()


def is_base_review_complete(items: Sequence[Item]) -> bool:
    return all(i.review_verdict in ("ok", "edit") for i in items if i.is_base)


def variant_sample(variant_qids: Sequence[str], share: float = VARIANT_REVIEW_SHARE) -> set[str]:
    """Deterministic ceil(share * n) variant qids (ordered by sha256(salt|qid)) the owner must also check."""
    n = math.ceil(share * len(variant_qids))
    ranked = sorted(variant_qids, key=lambda q: sha256_bytes(f"{REVIEW_SALT}|{q}".encode()))
    return set(ranked[:n])


def counts(items: Sequence[Item]) -> dict[str, dict[str, dict[str, int]]]:
    out: dict[str, dict[str, dict[str, int]]] = {}
    for it in items:
        cell = out.setdefault(it.category, {}).setdefault(it.language, {})
        cell[it.origin] = cell.get(it.origin, 0) + 1
    return out


def build_manifest(
    directory: Path, items: Sequence[Item], leak_report: Mapping[str, Any], review: Mapping[str, Any],
    drafted_by: str, frozen_on: str, looks: int = 0, edited_after_results: bool = False, version: str = SET_VERSION,
) -> dict[str, Any]:  # fmt: skip
    """The text-free manifest (hashes, counts, review and leak-check outcomes). Contains no question or passage text."""
    return {
        "set": "owner_set", "version": version, "frozen_on": frozen_on, "drafted_by": drafted_by,
        "reviewed_by": review.get("reviewer", ""),
        "files": {n: sha256_file(directory / n) for n in sorted(SET_FILES)},
        "set_sha256": set_sha256(directory),
        "n_items": len(items), "n_base": sum(1 for i in items if i.is_base),
        "counts": counts(items),
        "review": {k: review.get(k) for k in ("status", "n_items", "n_checked", "reviewer", "date", "items_sha256")},
        "leak_check": dict(leak_report),
        "looks": looks, "edited_after_results": edited_after_results,
        "use": "owner acceptance check; never training, few-shot, prompt-design or threshold-tuning data",
    }  # fmt: skip


# ---------------------------------------------------------------- leak check


@dataclass
class ReferenceCorpus:
    """Texts the owner set must not resemble. `questions` and `texts` map "<source>:<id>" to text; `texts` holds the
    passages and the prompt/answer text of the SFT and few-shot files (shingle check). Never printed."""

    questions: dict[str, str] = field(default_factory=dict)
    texts: dict[str, str] = field(default_factory=dict)

    @property
    def empty(self) -> bool:
        return not self.questions or not self.texts


def load_references(root: Path) -> ReferenceCorpus:
    """v1 (both sides, incl. dev extension), the old set, the out-of-corpus files, data/train/*.jsonl (SFT data and
    the few-shot examples `fewshot_examples.v0.jsonl`). Only this code reads them; the drafting agent never does."""
    ref = ReferenceCorpus()
    eval_dir, train_dir = root / "data" / "eval", root / "data" / "train"
    files = sorted(p for d in eval_dir.glob("synthetic_retrieval*") for p in d.rglob("*.jsonl"))
    files += sorted((eval_dir / "out_of_corpus").glob("*.jsonl")) + sorted(train_dir.glob("*.jsonl"))
    for path in files:
        source = path.relative_to(root / "data").as_posix()
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            row = json.loads(line)
            rid = f"{source}:{row.get('id') or row.get('qid') or n}"
            if isinstance(row.get("question"), str):
                ref.questions[rid] = row["question"]
            text = " ".join(str(row[k]) for k in PASSAGE_KEYS if isinstance(row.get(k), str))
            if text:
                ref.texts[rid] = text
    return ref


def _shingles(text: str) -> set[tuple[str, ...]]:
    words = tokenize(text)
    return {tuple(words[i : i + SHINGLE]) for i in range(len(words) - SHINGLE + 1)}


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def check_leaks(
    items: Sequence[Item], passages: Sequence[Passage], refs: ReferenceCorpus, limit: float = JACCARD_LIMIT,
) -> dict[str, Any]:  # fmt: skip
    """Leak report: question Jaccard >= `limit` against any reference question (and across different base items of
    the set itself), and any 8-word shingle shared between an owner passage and a reference text. `findings` name qids,
    reference ids and scores only; `ok` is True when there are none."""
    findings: list[str] = []
    ref_sets = [(rid, frozenset(tokenize(t))) for rid, t in sorted(refs.questions.items())]
    max_score, worst = 0.0, ""
    for it in items:
        a = frozenset(tokenize(it.question))
        best_id, best = max(((rid, _jaccard(a, b)) for rid, b in ref_sets), key=lambda x: x[1], default=("", 0.0))
        if best > max_score:
            max_score, worst = best, it.qid
        if best >= limit:
            findings.append(f"{it.qid}: question Jaccard {best:.2f} with reference {best_id}")
    findings += _self_duplicates(items, max(limit, SELF_JACCARD_LIMIT))
    ref_shingles = {rid: _shingles(t) for rid, t in sorted(refs.texts.items())}
    n_shingle = 0
    for p in passages:
        mine = _shingles(p.text)
        for rid, theirs in ref_shingles.items():
            hit = len(mine & theirs)
            if hit:
                n_shingle += hit
                findings.append(f"{p.pid}: {hit} shared {SHINGLE}-word shingles with reference {rid}")
    return {
        "ok": not findings, "jaccard_limit": limit, "shingle_words": SHINGLE,
        "n_reference_questions": len(refs.questions), "n_reference_texts": len(refs.texts),
        "max_question_jaccard": round(max_score, 3), "max_question_jaccard_qid": worst,
        "n_shared_shingles": n_shingle, "findings": findings,
    }  # fmt: skip


def _self_duplicates(items: Sequence[Item], limit: float) -> list[str]:
    sets = [(i, frozenset(tokenize(i.question))) for i in items]
    out = []
    for n, (a, sa) in enumerate(sets):
        for b, sb in sets[n + 1 :]:
            if a.base_qid != b.base_qid and a.language == b.language:
                score = _jaccard(sa, sb)
                if score >= limit:
                    out.append(f"{a.qid}: question Jaccard {score:.2f} with {b.qid} (another base item of this set)")
    return out


# ---------------------------------------------------------------- loader


@dataclass(frozen=True)
class OwnerSet:
    directory: Path
    passages: tuple[Passage, ...]
    items: tuple[Item, ...]
    manifest: Mapping[str, Any]
    unreviewed: bool

    @property
    def label(self) -> str:
        return LABEL_UNREVIEWED if self.unreviewed else "reviewed"


def is_private_path(directory: Path) -> bool:
    parts = directory.resolve().parts
    return any(parts[i : i + 2] == ("data", "private") for i in range(len(parts) - 1))


def load_set(
    directory: Path, references: ReferenceCorpus, allow_unreviewed: bool = False,
) -> OwnerSet:  # fmt: skip
    """Load and verify a frozen set. Refuses: a missing manifest, a sha mismatch (manifest vs files), unreviewed base
    items (unless `allow_unreviewed`, which labels the set UNREVIEWED), any schema problem, any leak-check finding,
    an `owner-real` row outside data/private/, and an empty reference corpus (the leak check could not run)."""
    manifest = load_manifest(directory)
    for name in SET_FILES:
        if sha256_file(directory / name) != manifest.get("files", {}).get(name):
            raise OwnerSetError(f"{name} differs from the manifest sha256: the set changed after it was frozen")
    if set_sha256(directory) != manifest.get("set_sha256"):
        raise OwnerSetError("set_sha256 differs from the manifest: the set changed after it was frozen")
    passages = tuple(passage_from_row(r) for r in read_jsonl(directory / "passages.jsonl"))
    items = tuple(item_from_row(r) for r in read_jsonl(directory / "items.jsonl"))
    problems = validate(items, passages)
    if problems:
        raise OwnerSetError(f"{len(problems)} schema problems, first: {problems[:3]}")
    unreviewed = not _review_ok(directory, items)
    if unreviewed and not allow_unreviewed:
        raise OwnerSetError("base items are unreviewed (review_status.json / review_verdict); use --allow-unreviewed")
    if any(i.origin == "owner-real" for i in items) and not is_private_path(directory):
        raise OwnerSetError("owner-real rows must live under data/private/")
    if references.empty:
        raise OwnerSetError("no leak-check references found (v1, old set, data/train): the leak check cannot run")
    report = check_leaks(items, passages, references)
    if not report["ok"]:
        raise OwnerSetError(f"leak check failed ({len(report['findings'])} findings): {report['findings'][:5]}")
    return OwnerSet(directory, passages, items, manifest, unreviewed)


def load_manifest(directory: Path) -> dict[str, Any]:
    path = directory / MANIFEST_FILE
    if not path.is_file():
        raise OwnerSetError(f"{MANIFEST_FILE} is missing: the set is not frozen")
    return json.loads(path.read_text(encoding="utf-8"))


def _review_ok(directory: Path, items: Sequence[Item]) -> bool:
    path = directory / REVIEW_STATUS_FILE
    if not path.is_file() or not is_base_review_complete(items):
        return False
    doc = json.loads(path.read_text(encoding="utf-8"))
    return doc.get("status") == "reviewed" and doc.get("items_sha256") == sha256_file(directory / "items.jsonl")
