"""SFT data, part 1 (phase A2a): the dev side of the OLD invented set, its train/val split and the extractive reference
answers with their owner review sheet. Pure: no model, GPU, network or clock; nothing loads at import.

Data rule (docs/plans/PLAN_c4-c5-a1-a6-execution.md): SFT text = `data/eval/synthetic_retrieval` (64 invented passages),
DEV side only. The dev side is `split_clusters(seed 0, 0.6)` on the gold-passage ids and on the out-of-corpus
`topic_group` (the same assignment as the recorded `gate-cal-seed0-dev0.6`); it is then split by passage into
train/val (`split_clusters(seed 1, 0.75)`). Test-side rows are dropped at load time, before anything else sees them.

The loader reads ONLY the files of `ALLOWED_INPUTS` (a unit test pins the list and checks this module's source).

Reference answers are EXTRACTIVE and deterministic: the gold-passage sentence(s) that contain the question's key
facts, each followed by its citation marker `[n]`, then the advice disclaimer when system rule 6 applies. They are
`unreviewed` until the owner has spot-checked at least `MIN_REVIEW_SHARE` of them (`review_status`).
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from edge_llm.eval.answer_metrics import fact_present
from edge_llm.eval.gate_study import split_clusters
from edge_llm.rag.prompt import ADVICE_DISCLAIMER, NOT_FOUND_SENTENCE
from edge_llm.text.normalize import normalize

OLD_DIR = "data/eval/synthetic_retrieval"
OOC_FILE = "data/eval/out_of_corpus/questions.jsonl"
ANSWERS_FILE = "data/train/sft_answers.v0.jsonl"
ALLOWED_INPUTS = (
    f"{OLD_DIR}/passages.jsonl",
    f"{OLD_DIR}/questions.jsonl",
    f"{OLD_DIR}/questions_el_informal.jsonl",
    f"{OLD_DIR}/questions_en.jsonl",
    f"{OLD_DIR}/key_facts.jsonl",
    OOC_FILE,
    ANSWERS_FILE,
)
LANGUAGES = ("el", "el_informal", "en", "greeklish")
DEV_SEED, DEV_FRACTION = 0, 0.6  # = the recorded old-set split (gate-cal-seed0-dev0.6)
TRAIN_SEED, TRAIN_FRACTION = 1, 0.75  # train/val by passage, inside the dev side
ORIGIN = "invented-extractive"
REVIEW_SALT = "sft-review-v0"
REVIEW_SAMPLE_SHARE = 0.25  # share marked for the owner
MIN_REVIEW_SHARE = 0.20  # the owner must check at least this share of all answer rows
VERDICTS = ("ok", "fix", "reject")
REFUSAL_TARGET = NOT_FOUND_SENTENCE  # the app's exact refusal sentence

# Accent-folded stems for system rule 6 (doses, pesticides, spraying, health). A heuristic: the owner sees the flag.
DISCLAIMER_STEMS = (
    "φυτοφαρμακ", "ψεκασ", "ψεκαζ", "δοση", "δοσεις", "δοσολογ", "εντομοκτον", "μυκητοκτον", "ζιζανιοκτον",
    "χαλκ", "θειο", "υγει", "διαλυμα", "θεραπει",
)  # fmt: skip
_DOSE = re.compile(r"\d+(?:[.,]\d+)?\s*(?:kg|κιλ|γρ|ml|μλ|λιτρ|lt|%|τοις εκατο)")
_SENTENCE_END = re.compile(r"(?<=[.;·!?])\s+")


class SftDataError(RuntimeError):
    """The data, the split or a pre-condition of the SFT data builder is not what the protocol requires."""


@dataclass(frozen=True)
class OldDev:
    """The dev side of the old set, split into train/val by passage. Test-side rows are not held here."""

    passages: Mapping[str, str]  # dev passage id -> text
    passage_split: Mapping[str, str]  # dev passage id -> "train" | "val"
    questions: tuple[dict[str, Any], ...]  # dev answerable rows: qid, question, language, gold_id, key_facts, row_index
    ooc: tuple[
        dict[str, Any], ...
    ]  # dev out-of-corpus rows with `split`, `kind` (off_domain/near_domain/chitchat), base_qid
    n_test_passages_dropped: int
    n_test_ooc_groups_dropped: int


def _read_jsonl(root: Path, rel: str) -> list[dict[str, Any]]:
    if rel not in ALLOWED_INPUTS:
        raise SftDataError(f"{rel} is not an allowed input")
    text = (root / rel).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def split_sides(passage_ids: Sequence[str], ooc_groups: Sequence[str]) -> dict[str, dict[str, str]]:
    """{"passages": id -> dev/test, "ooc": topic_group -> dev/test}: the recorded old-set assignment."""
    return {
        "passages": split_clusters(list(passage_ids), DEV_FRACTION, DEV_SEED),
        "ooc": split_clusters(list(ooc_groups), DEV_FRACTION, DEV_SEED),
    }


def _train_val(ids: Sequence[str]) -> dict[str, str]:
    sides = split_clusters(list(ids), TRAIN_FRACTION, TRAIN_SEED)
    return {i: ("train" if s == "dev" else "val") for i, s in sides.items()}


def load_old_dev(root: Path) -> OldDev:
    """Load the allowed old-set files and keep the dev side only, split into train/val by passage / topic group."""
    passages = {p["id"]: p["text"] for p in _read_jsonl(root, f"{OLD_DIR}/passages.jsonl")}
    ooc_all = _read_jsonl(root, OOC_FILE)
    sides = split_sides(list(passages), [r["topic_group"] for r in ooc_all])
    dev_ids = sorted(i for i, s in sides["passages"].items() if s == "dev")
    passage_split = _train_val(dev_ids)
    facts = {r["qid"]: r["key_facts"] for r in _read_jsonl(root, f"{OLD_DIR}/key_facts.jsonl")}
    rows: list[dict[str, Any]] = []
    for name, language in (("questions", "el"), ("questions_el_informal", "el_informal"), ("questions_en", "en")):
        for index, r in enumerate(_read_jsonl(root, f"{OLD_DIR}/{name}.jsonl")):
            gold = r["gold"][0]
            if sides["passages"][gold] != "dev":
                continue
            rows.append({
                "qid": r["qid"], "question": r["question"], "language": language, "gold_id": gold,
                "key_facts": list(facts[r["qid"]]), "base_qid": r.get("base_qid"), "row_index": index,
                "split": passage_split[gold],
            })  # fmt: skip
    dev_groups = sorted({r["topic_group"] for r in ooc_all if sides["ooc"][r["topic_group"]] == "dev"})
    group_split = _train_val(dev_groups)
    ooc = tuple(
        {"qid": r["qid"], "question": r["question"], "language": r["language"], "topic_group": r["topic_group"],
         "kind": r["kind"], "base_qid": r["base_id"], "split": group_split[r["topic_group"]]}
        for r in ooc_all if r["topic_group"] in group_split
    )  # fmt: skip
    return OldDev(
        passages={i: passages[i] for i in dev_ids},
        passage_split=passage_split,
        questions=tuple(sorted(rows, key=lambda r: r["qid"])),
        ooc=ooc,
        n_test_passages_dropped=len(passages) - len(dev_ids),
        n_test_ooc_groups_dropped=len({r["topic_group"] for r in ooc_all}) - len(dev_groups),
    )


# ---------------------------------------------------------------- extractive answers


def split_sentences(text: str) -> list[str]:
    """Sentences of a passage (split after . ; · ! ? followed by whitespace), stripped, in order."""
    return [s.strip() for s in _SENTENCE_END.split(text.strip()) if s.strip()]


def extract_sentences(passage: str, key_facts: Sequence[str]) -> tuple[list[str], str]:
    """The passage sentences that contain a key fact, in passage order, plus the mode ("sentences"). When the facts
    are not all present in those sentences, the whole passage is used (mode "whole_passage"). Raises when a key fact
    is not in the passage at all."""
    sentences = split_sentences(passage)
    chosen = [s for s in sentences if any(fact_present(f, s) for f in key_facts)]
    if chosen and all(any(fact_present(f, s) for s in chosen) for f in key_facts):
        return chosen, "sentences"
    if all(fact_present(f, passage) for f in key_facts):
        return sentences, "whole_passage"
    raise SftDataError(f"key facts {list(key_facts)} are not all present in the passage")


def needs_disclaimer(text: str) -> bool:
    """System rule 6: the answer concerns doses, pesticides, spraying or health (stem and dose-pattern heuristic)."""
    folded = normalize(text)
    return any(stem in folded for stem in DISCLAIMER_STEMS) or bool(_DOSE.search(folded))


def render_answer(sentences: Sequence[str], n: int, disclaimer: bool) -> str:
    """Each sentence followed by its citation marker [n], then the advice disclaimer when `disclaimer` is set."""
    body = " ".join(f"{s.rstrip('.;· ')} [{n}]." for s in sentences)
    return f"{body} {ADVICE_DISCLAIMER}" if disclaimer else body


def build_answer_rows(old: OldDev) -> list[dict[str, Any]]:
    """One reference answer per dev answerable question that has no base question (the Greek base questions and the
    English questions; informal and Greeklish variants reuse the answer of their base). Sorted by id; deterministic."""
    out = []
    for q in old.questions:
        if q["language"] == "el_informal":
            continue
        passage = old.passages[q["gold_id"]]
        sentences, mode = extract_sentences(passage, q["key_facts"])
        flag = needs_disclaimer(" ".join(sentences) + " " + q["question"])
        out.append({
            "id": f"sft-ans-{q['qid']}", "qid": q["qid"], "language": q["language"], "split": q["split"],
            "gold_id": q["gold_id"], "question": q["question"], "key_facts": q["key_facts"],
            "answer_sentences": sentences, "extraction": mode, "needs_disclaimer": flag,
            "answer": render_answer(sentences, 1, flag),
            "passage_sha256": hashlib.sha256(passage.encode("utf-8")).hexdigest(),
            "origin": ORIGIN, "review_status": "unreviewed", "reviewed_by": None,
        })  # fmt: skip
    return sorted(out, key=lambda r: r["id"])


def dump_jsonl(rows: Sequence[Mapping[str, Any]]) -> str:
    """JSONL text, UTF-8 (LF only), one row per line, stable key order."""
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_answers(root: Path) -> dict[str, dict[str, Any]]:
    """The committed answer rows by qid (the Greek base questions and the English questions)."""
    return {r["qid"]: r for r in _read_jsonl(root, ANSWERS_FILE)}


# ---------------------------------------------------------------- owner review


def review_sample_ids(ids: Sequence[str], share: float = REVIEW_SAMPLE_SHARE) -> set[str]:
    """Deterministic sample (ceil(share * n) ids, ordered by sha256(salt|id)) the owner is asked to check first."""
    ranked = sorted(ids, key=lambda i: sha256_text(f"{REVIEW_SALT}|{i}"))
    return set(ranked[: math.ceil(share * len(ids))])


REVIEW_COLUMNS = (
    "id", "sampled", "split", "language", "gold_id", "needs_disclaimer", "question", "key_facts", "answer",
    "passage", "owner_verdict", "owner_note",
)  # fmt: skip


def review_sheet_rows(answers: Sequence[Mapping[str, Any]], passages: Mapping[str, str]) -> list[dict[str, str]]:
    """Every answer row for the review CSV; `sampled`=yes marks the deterministic 25% sample; the owner fills
    `owner_verdict` (ok / fix / reject) and optionally `owner_note`."""
    sample = review_sample_ids([a["id"] for a in answers])
    return [
        {
            "id": a["id"], "sampled": "yes" if a["id"] in sample else "no", "split": a["split"],
            "language": a["language"], "gold_id": a["gold_id"], "needs_disclaimer": str(a["needs_disclaimer"]).lower(),
            "question": a["question"], "key_facts": " | ".join(a["key_facts"]), "answer": a["answer"],
            "passage": passages[a["gold_id"]], "owner_verdict": "", "owner_note": "",
        }
        for a in answers
    ]  # fmt: skip


def write_review_csv(path: Path, rows: Sequence[Mapping[str, str]]) -> None:
    """UTF-8 with BOM (Excel opens Greek correctly), LF line ends."""
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=REVIEW_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_review_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def evaluate_review(rows: Sequence[Mapping[str, str]], answers: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Judge a filled review sheet against the answer rows. status is "spot-checked" only when the sheet lists exactly
    these ids, every sampled row has a verdict, at least MIN_REVIEW_SHARE of all rows have one, all verdicts are valid
    and none is `fix` or `reject`; otherwise "unreviewed" (nothing or too little checked) or "needs-fixes"."""
    ids = [a["id"] for a in answers]
    if sorted(r["id"] for r in rows) != sorted(ids):
        raise SftDataError("the review sheet does not list exactly the ids of the answers file")
    verdicts = {r["id"]: (r.get("owner_verdict") or "").strip().lower() for r in rows}
    bad = sorted(i for i, v in verdicts.items() if v and v not in VERDICTS)
    if bad:
        raise SftDataError(f"owner_verdict must be one of {VERDICTS}; invalid in {bad[:5]}")
    checked = [i for i, v in verdicts.items() if v]
    sampled_open = [r["id"] for r in rows if r["sampled"] == "yes" and not verdicts[r["id"]]]
    share = len(checked) / len(ids) if ids else 0.0
    problems = sorted(i for i in checked if verdicts[i] != "ok")
    if sampled_open or share < MIN_REVIEW_SHARE:
        status = "unreviewed"
    else:
        status = "needs-fixes" if problems else "spot-checked"
    return {
        "status": status, "n_items": len(ids), "n_checked": len(checked), "checked_share": round(share, 4),
        "sampled_without_verdict": len(sampled_open), "ids_fix_or_reject": problems,
    }  # fmt: skip


def review_status(answers_text: str, status_doc: Mapping[str, Any] | None) -> str:
    """ "spot-checked" only when the status document was written for exactly these answer bytes and says so;
    everything else (no document, another hash, too few checks, open fixes) is "unreviewed"."""
    if not status_doc or status_doc.get("answers_sha256") != sha256_text(answers_text):
        return "unreviewed"
    return "spot-checked" if status_doc.get("status") == "spot-checked" else "unreviewed"
