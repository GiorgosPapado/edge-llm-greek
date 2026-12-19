"""Blind answer sheets for the owner (plan PLAN_owner-model-test-set.md, phase 4): N models (2..4) side by side, and
the shared CSV helpers of the 2-way SFT sheet (`train.sft_compare` imports them from here and keeps its API).

The sheet shows `answer_1..answer_N` in a per-row random order (a seeded, position-balanced deck of permutations) and
no rung name, config label or sha. The `_KEY.csv` is a separate file: per row which rung is in which position, the
seed, whether the answers are identical and the automatic score of every answer (for the unblinding summary). The sheet
holds question, passage and answer text: it belongs under `runs/owner_review/` (gitignored), never in git. The
unblinding summary (`unblind`, `render_unblind_md`) holds counts and shares only, no text.

Owner columns: `best` (the number of the best answer, or `tie`), `unacceptable` (numbers, comma separated, or empty)
and `notes`. Files are UTF-8 with a BOM (Excel shows Greek) and LF line endings. Pure: nothing is read at import.
"""

from __future__ import annotations

import csv
import difflib
import random
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

SEED = 0
SHEET_N = 30
MIN_MODELS, MAX_MODELS = 2, 4
PASSAGE_CHARS = 400
TIE = "tie"
NO_FACTS = "(none: the right answer is the not-found refusal)"


class BlindSheetError(ValueError):
    """The rungs, the answers or the filled sheet are not what the sheet needs."""


# ---------------------------------------------------------------- shared helpers (also used by sft_compare)


def difference(a: str, b: str) -> float:
    """1 - similarity ratio of two answers (0 = identical)."""
    return 1.0 - difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def passage_cell(job: Any, limit: int = PASSAGE_CHARS) -> tuple[str, str]:
    """(ids, text) of the retrieved passages: each text cut at `limit` characters with an ellipsis."""
    if not job.context:
        return "", "(nothing retrieved)"
    texts = [f"[{i}] {pid}: {t if len(t) <= limit else t[:limit].rstrip() + '...'}"
             for i, (pid, t) in enumerate(zip(job.context_ids, job.context, strict=True), 1)]  # fmt: skip
    return "; ".join(job.context_ids), "\n".join(texts)


def write_csv(path: Path, columns: Sequence[str], rows: Sequence[Mapping[str, str]]) -> None:
    """UTF-8 with a BOM (Excel then shows Greek), LF line endings, standard quoting so embedded newlines survive."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(columns), extrasaction="raise", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


# ---------------------------------------------------------------- order and selection


def balanced_orders(n_rows: int, n_models: int, seed: int = SEED) -> list[tuple[int, ...]]:
    """One answer order per row: `order[p]` = index of the model shown in position p. Rows come in blocks of
    `n_models`: a seeded random order of the models per block, rotated by one place per row of the block, so over a
    full block every model sits in every position exactly once (any number of rows: counts differ by at most 1 per
    position). The order of the blocks' base permutations is random, so no position pattern repeats."""
    if not MIN_MODELS <= n_models <= MAX_MODELS:
        raise BlindSheetError(f"a sheet compares {MIN_MODELS}..{MAX_MODELS} rungs, not {n_models}")
    rng = random.Random(seed)
    orders: list[tuple[int, ...]] = []
    while len(orders) < n_rows:
        base = list(range(n_models))
        rng.shuffle(base)
        block = [tuple(base[(p + shift) % n_models] for p in range(n_models)) for shift in range(n_models)]
        rng.shuffle(block)
        orders += block
    return orders[:n_rows]


def _differs(job_id: str, answers: Sequence[Mapping[str, str]]) -> bool:
    return len({a[job_id] for a in answers}) > 1


def select_jobs(
    jobs: Sequence[Any], answers: Sequence[Mapping[str, str]], n: int = SHEET_N, seed: int = SEED
) -> list[Any]:
    """About `n` jobs: round-robin over the (category, language) cells so every cell is represented, and inside a cell
    the jobs whose answers differ between the rungs first (seeded shuffle), identical-answer jobs only after them."""
    rng = random.Random(seed)
    cells: dict[tuple[str, str], list[Any]] = {}
    for j in sorted(jobs, key=lambda x: x.job_id):
        cells.setdefault((j.category, j.language), []).append(j)
    pools: dict[tuple[str, str], list[Any]] = {}
    for cell in sorted(cells):
        diff = [j for j in cells[cell] if _differs(j.job_id, answers)]
        same = [j for j in cells[cell] if not _differs(j.job_id, answers)]
        rng.shuffle(diff)
        rng.shuffle(same)
        pools[cell] = [*diff, *same]
    chosen: list[Any] = []
    while len(chosen) < n and any(pools.values()):
        for cell in sorted(pools):
            if len(chosen) >= n:
                break
            if pools[cell]:
                chosen.append(pools[cell].pop(0))
    return sorted(chosen, key=lambda j: j.job_id)


# ---------------------------------------------------------------- sheet and key


def sheet_columns(n_models: int) -> tuple[str, ...]:
    return (
        "job_id", "category", "language", "question", "retrieved_passage_ids", "retrieved_passages",
        "key_facts_expected", *(f"answer_{i}" for i in range(1, n_models + 1)), "best", "unacceptable", "notes",
    )  # fmt: skip


def key_columns(n_models: int) -> tuple[str, ...]:
    return (
        "job_id", "category", "language", *(f"answer_{i}_is" for i in range(1, n_models + 1)),
        *(f"answer_{i}_auto_ok" for i in range(1, n_models + 1)), "answers_identical", "n_distinct", "seed",
    )  # fmt: skip


def question_cell(job: Any) -> str:
    """The question, with the lettered options below it for a multiple-choice item."""
    return job.question + "".join(f"\n{letter}) {text}" for letter, text in job.options)


def expected_cell(job: Any) -> str:
    """What a good answer holds: the key-fact groups (alternatives joined with ` / `), or the correct letter."""
    if job.category == "gen_mc":
        return f"correct option: {job.answer_letter}"
    if job.category == "rag_refuse_offdomain" or not job.key_groups:
        return NO_FACTS
    facts = "; ".join(" / ".join(g) for g in job.key_groups)
    return (
        facts
        if job.category != "rag_refuse_ontopic"
        else f"{NO_FACTS} (a stated value such as {facts} is a fabrication)"
    )


def build_sheet(
    jobs: Sequence[Any], labels: Sequence[str], answers: Mapping[str, Mapping[str, str]],
    auto_ok: Mapping[str, Mapping[str, float | None]] | None = None, n: int = SHEET_N, seed: int = SEED,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:  # fmt: skip
    """(sheet rows, key rows) for the rungs `labels` (2..4). `answers[label][job_id]` = the answer text and
    `auto_ok[label][job_id]` = the automatic verdict (1.0, 0.0 or None) stored in the key. The sheet carries no rung
    name; the position of each rung is drawn per row (see `balanced_orders`)."""
    if len(set(labels)) != len(labels):
        raise BlindSheetError("the rungs of a sheet must be distinct")
    if not MIN_MODELS <= len(labels) <= MAX_MODELS:
        raise BlindSheetError(f"a sheet compares {MIN_MODELS}..{MAX_MODELS} rungs, not {len(labels)}")
    series = [answers[lab] for lab in labels]
    for lab, a in zip(labels, series, strict=True):
        missing = [j.job_id for j in jobs if j.job_id not in a]
        if missing:
            raise BlindSheetError(f"{lab}: no answer for {len(missing)} jobs, first {missing[0]}")
    picked = select_jobs(jobs, series, n, seed)
    orders = balanced_orders(len(picked), len(labels), seed)
    sheet: list[dict[str, str]] = []
    key: list[dict[str, str]] = []
    for j, order in zip(picked, orders, strict=True):
        ids, text = passage_cell(j) if j.context else ("", "(no passages: general question)")
        row = {
            "job_id": j.job_id, "category": j.category, "language": j.language, "question": question_cell(j),
            "retrieved_passage_ids": ids, "retrieved_passages": text, "key_facts_expected": expected_cell(j),
            "best": "", "unacceptable": "", "notes": "",
        }  # fmt: skip
        krow = {"job_id": j.job_id, "category": j.category, "language": j.language, "seed": str(seed)}
        for pos, idx in enumerate(order, 1):
            row[f"answer_{pos}"] = series[idx][j.job_id]
            krow[f"answer_{pos}_is"] = labels[idx]
            ok = (auto_ok or {}).get(labels[idx], {}).get(j.job_id)
            krow[f"answer_{pos}_auto_ok"] = "" if ok is None else str(int(ok))
        distinct = len({a[j.job_id] for a in series})
        krow["answers_identical"], krow["n_distinct"] = str(distinct == 1).lower(), str(distinct)
        sheet.append(row)
        key.append(krow)
    return sheet, key


def write_sheet(
    path: Path, sheet: Sequence[Mapping[str, str]], key: Sequence[Mapping[str, str]], n_models: int
) -> Path:
    """Write the sheet and `<stem>_KEY.csv` next to it; return the key path."""
    path = Path(path)
    key_path = path.with_name(path.stem + "_KEY.csv")
    write_csv(path, sheet_columns(n_models), sheet)
    write_csv(key_path, key_columns(n_models), key)
    return key_path


# ---------------------------------------------------------------- unblinding


def _numbers(cell: str, n_models: int, job_id: str) -> set[int]:
    text = cell.strip().lower()
    if text in ("", "-", "none", "no", "0"):
        return set()
    out = {int(t) for t in re.findall(r"\d+", text)}
    if not out or any(not 1 <= v <= n_models for v in out) or re.sub(r"[\d\s,;/+&-]|and", "", text):
        raise BlindSheetError(f"{job_id}: cannot read {cell!r} as answer numbers 1..{n_models}")
    return out


def parse_best(cell: str, n_models: int, job_id: str) -> int | str | None:
    """The owner's `best`: an answer number, `tie`, or None when the row was not judged (empty)."""
    text = cell.strip().lower()
    if not text:
        return None
    if text in (TIE, "t", "=", "same", "ισο", "ισοπαλία"):
        return TIE
    if not text.isdigit() or not 1 <= int(text) <= n_models:
        raise BlindSheetError(f"{job_id}: `best` must be 1..{n_models} or 'tie', got {cell!r}")
    return int(text)


def unblind(sheet: Sequence[Mapping[str, str]], key: Sequence[Mapping[str, str]]) -> dict[str, Any]:
    """Per-rung summary of a filled sheet (counts and shares only, n shown; descriptive, not a test): best-share
    (a tie counts for nobody), unacceptable-share, agreement of the automatic score with the owner's acceptability
    (`unacceptable` vs auto_ok = 0) and the number of rows where the automatic score got any rung wrong."""
    by_job = {r["job_id"]: r for r in key}
    if not key:
        raise BlindSheetError("empty key")
    n_models = sum(c.startswith("answer_") and c.endswith("_is") for c in key[0])
    judged: list[tuple[Mapping[str, str], Mapping[str, str], int | str, set[int]]] = []
    for r in sheet:
        if r["job_id"] not in by_job:
            raise BlindSheetError(f"{r['job_id']}: not in the key (a different sheet?)")
        best = parse_best(r.get("best", ""), n_models, r["job_id"])
        if best is not None:
            judged.append((r, by_job[r["job_id"]], best, _numbers(r.get("unacceptable", ""), n_models, r["job_id"])))
    rungs = sorted({k[f"answer_{i}_is"] for k in key for i in range(1, n_models + 1)})
    per: dict[str, dict[str, Any]] = {
        lab: {"rows": 0, "best": 0, "unacceptable": 0, "auto_pairs": 0, "auto_agree": 0,
              "auto_ok_but_unacceptable": 0, "auto_not_ok_but_acceptable": 0}
        for lab in rungs
    }  # fmt: skip
    rows_auto_wrong, rows_with_auto, best_agree, best_rows = 0, 0, 0, 0
    for _, k, best, bad in judged:
        wrong_here, has_auto, oks = False, False, {}
        for i in range(1, n_models + 1):
            lab = k[f"answer_{i}_is"]
            p = per[lab]
            p["rows"] += 1
            p["best"] += int(best == i)
            p["unacceptable"] += int(i in bad)
            cell = k.get(f"answer_{i}_auto_ok", "")
            if cell == "":
                continue
            has_auto = True
            ok = cell == "1"
            oks[i] = ok
            p["auto_pairs"] += 1
            agree = ok == (i not in bad)
            p["auto_agree"] += int(agree)
            wrong_here |= not agree
            p["auto_ok_but_unacceptable"] += int(ok and i in bad)
            p["auto_not_ok_but_acceptable"] += int((not ok) and i not in bad)
        rows_with_auto += int(has_auto)
        rows_auto_wrong += int(wrong_here)
        if isinstance(best, int) and len(oks) == n_models:
            best_rows += 1
            best_agree += int(oks[best] == max(oks.values()))
    n = len(judged)
    for p in per.values():
        p["best_share"] = round(p["best"] / p["rows"], 4) if p["rows"] else None
        p["unacceptable_share"] = round(p["unacceptable"] / p["rows"], 4) if p["rows"] else None
        p["auto_agreement"] = round(p["auto_agree"] / p["auto_pairs"], 4) if p["auto_pairs"] else None
    return {
        "n_rows_in_sheet": len(sheet), "n_rows_judged": n,
        "n_ties": sum(b == TIE for _, _, b, _ in judged),
        "n_rows_identical_answers": sum(k["answers_identical"] == "true" for _, k, _, _ in judged),
        "rows_auto_score_wrong": rows_auto_wrong, "rows_with_auto_score": rows_with_auto,
        "best_matches_auto_rows": best_agree, "best_rows_with_auto": best_rows,
        "rungs": per,
        "note": "descriptive counts on a seeded sample, not a test; a tie counts for no rung; the automatic score is "
        "'ok' when all key facts are present / the refusal is correct / the MC letter is right (lexical)",
    }  # fmt: skip


def render_unblind_md(summary: Mapping[str, Any]) -> str:
    """Markdown block of the unblinding summary: aggregates only, no question, passage or answer text."""
    n = summary["n_rows_judged"]
    lines = [
        "## Owner blind judgement (aggregates only)", "",
        f"{n} of {summary['n_rows_in_sheet']} sheet rows judged; {summary['n_ties']} ties; "
        f"{summary['n_rows_identical_answers']} judged rows had identical answers. Descriptive, not a test.", "",
        "| rung | rows (n) | best | best share | unacceptable | unacceptable share | auto agrees with owner |",
        "|---|---|---|---|---|---|---|",
    ]  # fmt: skip
    for lab, p in sorted(summary["rungs"].items()):
        share = lambda v: "-" if v is None else f"{v:.2f}"  # noqa: E731
        lines.append(
            f"| {lab} | {p['rows']} | {p['best']} | {share(p['best_share'])} | {p['unacceptable']} | "
            f"{share(p['unacceptable_share'])} | {p['auto_agree']}/{p['auto_pairs']} |"
        )
    lines += [
        "",
        f"Rows where the automatic score got at least one rung wrong: {summary['rows_auto_score_wrong']} of "
        f"{summary['rows_with_auto_score']}. The owner's best answer was also automatically best (or tied) in "
        f"{summary['best_matches_auto_rows']} of {summary['best_rows_with_auto']} rows with a single best.",
        "", summary["note"], "",
    ]  # fmt: skip
    return "\n".join(lines)
