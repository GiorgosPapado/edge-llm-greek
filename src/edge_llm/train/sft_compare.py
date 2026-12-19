"""Paired comparison of SFT-merged rungs against the base rung at the SAME quant, plus a blind A/B answer sheet.

Reads the C4c dev results cache (`runs/task_eval/<tag>/results.json`, gitignored) that `tools/task_eval.py run`
filled; it never generates, so it needs no GPU and no weights. Scoring reuses `compress.task_eval` (answer_metrics,
normalised key facts, quality flags) and its clustered paired bootstrap (`contrasts_vs_baseline`, clusters = gold
passage / topic group, "not testable" below `MIN_CLUSTERS` clusters). Dev split only; nothing here touches the test
side or the test ledger. Desktop proxy, not a phone measurement. Dev numbers are optimistic.

Nothing is read or loaded at import time; the scoring modules are imported inside the functions.
"""

from __future__ import annotations

import json
import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from edge_llm.compress.task_eval_quality import SENTENCE_ANSWER_SHARE, SENTENCE_MIN_WORDS, SENTENCE_RUN_SHARE
from edge_llm.train.blind_sheet import PASSAGE_CHARS, passage_cell, write_csv  # noqa: F401
from edge_llm.train.blind_sheet import difference as _difference

BASE_MODEL = "qwen3-1.7b"
SFT_MARK = "+sft-"
SEED = 0
N_BOOT = 2000
SHEET_N = 24
CACHE_VERSION = 2

# (metric, slice, header, higher-is-better note). The metric names are keys of `rung_scores`.
HEADLINE: tuple[tuple[str, str, str], ...] = (
    ("false_refusal", "answerable", "false refusal (answerable)"),
    ("false_refusal_valid", "answerable", "false refusal (valid-only)"),
    ("key_fact_coverage", "answerable", "key-fact (norm.)"),
    ("key_fact_noncopy", "answerable", "key-fact, non-copy answers"),
    ("correct_refusal", "ooc_top4", "correct refusal (out-of-corpus)"),
    ("copy_echo", "all", "passage copy/list"),
    ("sentence_copy", "all", "near-verbatim sentence copy"),
    ("disclaimer_present", "all", "disclaimer present"),
    ("prompt_echo", "all", "prompt echo"),
    ("empty", "all", "empty"),
    ("answer_chars", "all", "mean answer length (chars)"),
    ("hit_limit", "all", "hit n_predict"),
)
EXTRA_METRICS = (
    "copy_echo",
    "sentence_copy",
    "disclaimer_present",
    "prompt_echo",
    "empty",
    "answer_chars",
    "hit_limit",
)
CONTRAST_SLICES = ("answerable", "ooc_top4", "all")
CAVEATS = (
    "DEV ONLY, OPTIMISTIC: these are the dev questions of an INVENTED corpus; the SFT configuration (rank, learning "
    "rate) is being chosen on the same questions, so selecting the best rung here overstates how good it will be.",
    "SINGLE SEED: one training seed per rung, greedy decoding with seed 0, one run on one desktop GPU. Differences "
    "between the three SFT rungs are inside what a second seed could change. Desktop proxy, not a phone measurement.",
    "LOW POWER: 11 answerable clusters (gold passages) and 3 out-of-corpus topic groups. Confidence intervals are "
    "wide; the out-of-corpus slice has fewer than 8 clusters, so its cells show n/t (not testable) and no verdict is "
    "drawn from them.",
    "MULTIPLE CONTRASTS: 6 rung pairs x 12 metrics are contrasted without correction. About 1 in 20 testable "
    "contrasts will exclude 0 by chance; a star is a hint, not a finding.",
    "COPY-STYLE ANSWERS INFLATE KEY-FACT: an answer that pastes the retrieved passage contains the key facts "
    "without answering. Read key-fact together with passage copy/list, near-verbatim sentence copy and the "
    "key-fact of non-copy answers; the valid-only false refusal leaves copies out of its denominator.",
    "SCORING IS LEXICAL: key-fact coverage is the presence of the expected words after normalisation, not "
    "correctness; no human or model judge has read these answers (the blind sheet is for that).",
    "DISCLAIMER PRESENT = the answer contains the app's full Greek advice disclaimer, word for word after case, "
    "accent and punctuation folding. The task-eval scorer only detects disclaimer-ONLY answers; this is new here.",
)


class SftCompareError(RuntimeError):
    """The cache, a pairing or an input is not what the comparison needs."""


# ---------------------------------------------------------------- loading the cache


def load_cache(path: Path) -> dict[str, dict[str, Any]]:
    """Entries of a task-eval `results.json` (version 2). An unreadable or other-version file is an error here
    (unlike `RunCache`, which treats it as empty): a comparison of nothing must not look like a result."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise SftCompareError(f"cannot read the results cache {path}: {e}") from e
    if not isinstance(data, dict) or data.get("version") != CACHE_VERSION or not isinstance(data.get("entries"), dict):
        raise SftCompareError(f"{path} is not a version-{CACHE_VERSION} task-eval cache")
    return {k: v for k, v in data["entries"].items() if isinstance(v, dict)}


def gpu_entries(entries: Mapping[str, Mapping[str, Any]], backend: str | None = None) -> dict[Any, dict[str, Any]]:
    """ConfigKey -> entry for the (single) `gpu:*` backend of the cache, complete entries only."""
    from edge_llm.compress.task_eval import ConfigKey

    prefixes = sorted({n.split("|", 1)[0] for n in entries if n.startswith("gpu:")})
    chosen = backend or (prefixes[0] if len(prefixes) == 1 else None)
    if chosen is None:
        raise SftCompareError(f"choose one backend with --backend: {prefixes or 'no gpu:* entry in the cache'}")
    out: dict[Any, dict[str, Any]] = {}
    for name, e in entries.items():
        if name.split("|", 1)[0] != chosen or not e.get("complete"):
            continue
        a = e["artefact"]
        out[ConfigKey(a["model"], a["quant"], a["imatrix_id"], a.get("source", "own"))] = dict(e)
    return out


def rung_pairs(keys: Sequence[Any]) -> list[tuple[Any, Any]]:
    """(base, sft) per SFT rung: the base is the same quant and imatrix variant of `BASE_MODEL`. An SFT rung without
    its base counterpart is an error (never a silent skip)."""
    keyset = set(keys)
    pairs = []
    for k in sorted(keys):
        if SFT_MARK not in k.model or not k.model.startswith(BASE_MODEL):
            continue
        base = type(k)(BASE_MODEL, k.quant, k.imatrix_id, k.source)
        if base not in keyset:
            raise SftCompareError(f"{k.label} has no base rung {base.label} in the cache")
        pairs.append((base, k))
    if not pairs:
        raise SftCompareError("no SFT rung with a base counterpart in the cache")
    return pairs


def check_entries(entries: Mapping[Any, Mapping[str, Any]], jobs: Sequence[Any], plan: Mapping[str, Any]) -> None:
    """Every entry covers all dev jobs and was made on this prompt set, split and data snapshot."""
    want = {j.job_id for j in jobs}
    for k, e in entries.items():
        if not want <= set(e["answers"]):
            raise SftCompareError(f"{k.label}: answers do not cover all {len(want)} dev jobs")
        got = (e["prompt_set_sha256"], e["split_id"], e["data_snapshot_hash"])
        if got != (plan["prompt_set_sha256"], plan["split_id"], plan["data_snapshot_hash"]):
            raise SftCompareError(f"{k.label}: made on another prompt set, split or data snapshot than the current one")


# ---------------------------------------------------------------- per-answer metrics


def rung_scores(jobs: Sequence[Any], entry: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """`task_eval.score_answer` per dev job (it carries sentence_copy, disclaimer_present and key_fact_noncopy since
    scorer version 2) plus the comparison-only metrics. Undefined = None, never 0."""
    from edge_llm.compress import task_eval as te

    scores = te.score_all(jobs, entry["answers"])
    stops = entry.get("stop_types") or {}
    for j in jobs:
        m = scores[j.job_id]
        m["answer_chars"] = float(len(entry["answers"][j.job_id]))
        m["hit_limit"] = float(stops.get(j.job_id) == "limit") if stops else None
    return scores


# ---------------------------------------------------------------- comparison


def _mean(vals: Sequence[float]) -> float | None:
    return round(sum(vals) / len(vals), 4) if vals else None


def slice_means(scores: Mapping[str, Mapping[str, Any]], jobs: Sequence[Any]) -> dict[str, dict[str, Any]]:
    """Per slice: n and the mean of every headline metric over the jobs where it is defined (None when on none)."""
    out: dict[str, dict[str, Any]] = {}
    for name in CONTRAST_SLICES:
        ids = [j.job_id for j in jobs if name in j.slices]
        row: dict[str, Any] = {"n": len(ids)}
        for metric, _, _ in HEADLINE:
            row[metric] = _mean([scores[i][metric] for i in ids if scores[i].get(metric) is not None])
        out[name] = row
    return out


def compare(
    scores: Mapping[Any, Mapping[str, Mapping[str, Any]]],
    jobs: Sequence[Any],
    pairs: Sequence[tuple[Any, Any]],
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> list[dict[str, Any]]:
    """One block per (base, sft) pair: slice means of both and the clustered paired bootstrap of sft - base for every
    headline metric on the slices answerable / ooc_top4 / all. `testable` is False below MIN_CLUSTERS clusters."""
    from edge_llm.compress import task_eval as te

    metrics = tuple(dict.fromkeys(m for m, _, _ in HEADLINE))
    blocks = []
    for base, sft in pairs:
        contrasts = te.contrasts_vs_baseline(
            scores[sft], scores[base], jobs, metrics=metrics, slices=CONTRAST_SLICES, n_boot=n_boot, seed=seed
        )
        blocks.append({
            "quant": base.quant, "imatrix_id": base.imatrix_id, "base": base.label, "sft": sft.label,
            "base_means": slice_means(scores[base], jobs), "sft_means": slice_means(scores[sft], jobs),
            "contrasts": contrasts,
        })  # fmt: skip
    return blocks


def build_results(
    jobs: Sequence[Any], plan: Mapping[str, Any], entries: Mapping[Any, Mapping[str, Any]], n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict[str, Any]:  # fmt: skip
    """The results dict of sft_dev_compare.json (pure)."""
    from edge_llm.compress import task_eval as te

    pairs = rung_pairs(list(entries))
    check_entries(entries, jobs, plan)
    used = sorted({k for p in pairs for k in p})
    scores = {k: rung_scores(jobs, entries[k]) for k in used}
    return {
        "label": te.DEV_LABEL,
        "split_id": plan["split_id"],
        "data_snapshot_hash": plan["data_snapshot_hash"],
        "prompt_set_sha256": plan["prompt_set_sha256"],
        "n_jobs": plan["n_jobs"],
        "answerable_clusters": len({j.cluster for j in jobs if j.answerable}),
        "ooc_topic_groups": len({j.cluster for j in jobs if not j.answerable}),
        "contrast_method": f"clustered paired bootstrap (cluster = gold passage / topic group), n_boot={n_boot}, "
        f"seed {seed}; delta = SFT - base at the same quant; verdicts only with >= {te.MIN_CLUSTERS} clusters",
        "n_contrasts_uncorrected": len(pairs) * len(HEADLINE),
        "headline": [{"metric": m, "slice": s, "header": h} for m, s, h in HEADLINE],
        "definitions": {
            "key_fact_noncopy": "normalised key-fact coverage over answers that are NOT passage copies "
            "(copy_echo = 0); the contrast pairs only the jobs that are non-copy in both rungs",
            "sentence_copy": f"one contiguous word run covers >= {SENTENCE_RUN_SHARE:.0%} of a retrieved sentence "
            f"(>= {SENTENCE_MIN_WORDS} words) and is >= {SENTENCE_ANSWER_SHARE:.0%} of the answer",
            "disclaimer_present": "the whole app disclaimer occurs as a word run (case/accent/punctuation folded)",
            "false_refusal_valid": "false refusal over valid answers only (non-empty, not disclaimer-only, "
            "not degenerate, not echo/copy)",
            "hit_limit": "generation stopped at n_predict (stop type 'limit')",
        },
        "rungs": {
            k.label: {
                "slice_means": slice_means(scores[k], jobs),
                "hit_limit_answers": entries[k]["hit_limit"],
                "sha256": entries[k]["artefact"]["sha256"],
            }
            for k in used
        },  # fmt: skip
        "comparisons": compare(scores, jobs, pairs, n_boot, seed),
        "scorer_notes": scorer_notes(scores, jobs),
    }


def scorer_notes(scores: Mapping[Any, Mapping[str, Mapping[str, Any]]], jobs: Sequence[Any]) -> list[str]:
    """Facts about the existing scorer that change how a column reads (computed, not assumed)."""
    notes = []
    for k in sorted(scores):
        s = scores[k]
        failed = sum(m["failed"] for m in s.values())
        copy = sum(m["copy_echo"] for m in s.values())
        only_copy = int(
            sum(m["copy_echo"] and not (m["empty"] or m["disclaimer_only"] or m["prompt_echo"]) for m in s.values())
        )
        if failed and only_copy:
            notes.append(
                f"{k.label}: 'failed' = {failed:.0f} of {len(s)} answers, of which {only_copy} are failed only because "
                f"they are a passage copy/list ({copy:.0f} copies in all): 'failed' counts copying as a failure."
            )
    answerable = [j.job_id for j in jobs if j.answerable]
    valid = {k.label: int(sum(scores[k][i]["valid"] for i in answerable)) for k in sorted(scores)}
    notes.append(
        f"valid-only false refusal is computed over the answerable answers that are valid ({len(answerable)} jobs "
        f"per rung; valid per rung: {valid}). Copies are not valid, so a copying rung is judged on very few answers "
        "and its valid-only rate (and the paired delta, which keeps only jobs valid in both rungs) is unstable."
    )
    return notes


# ---------------------------------------------------------------- markdown


def _f(v: Any, d: int = 3) -> str:
    return "-" if v is None else f"{v:.{d}f}"


def _ci(c: Mapping[str, Any] | None, d: int = 3) -> str:
    """`+0.100 [-0.020, +0.220]*`; `n/t` when the slice has too few clusters for a verdict."""
    if not c or "mean_diff" not in c:
        return "-"
    if c.get("testable") is False:
        return "n/t"
    star = "*" if c["excludes_zero"] else ""
    return f"{c['mean_diff']:+.{d}f} [{c['lower']:+.{d}f}, {c['upper']:+.{d}f}]{star}"


def _digits(metric: str) -> int:
    return 1 if metric == "answer_chars" else 3


def render_tables(results: Mapping[str, Any]) -> str:
    """Per quant: delta table (SFT - base, CI) and a means table. n/t = not testable."""
    lines: list[str] = []

    def quant_label(b: Mapping[str, Any]) -> str:
        return b["quant"] + ("" if b["imatrix_id"] == "none" else f"+imat-{b['imatrix_id']}")

    for quant in dict.fromkeys(quant_label(b) for b in results["comparisons"]):
        blocks = [b for b in results["comparisons"] if quant_label(b) == quant]
        heads = [h for _, _, h in HEADLINE]
        lines += [f"## {quant}: SFT minus base (dev, optimistic)", "",
                  "| SFT rung | " + " | ".join(heads) + " |", "|---" * (len(heads) + 1) + "|"]  # fmt: skip
        for b in blocks:
            cells = [_ci(b["contrasts"][s].get(m), _digits(m)) for m, s, _ in HEADLINE]
            lines.append(f"| {b['sft']} | " + " | ".join(cells) + " |")
        lines += ["", f"### {quant}: means (base first)", "",
                  "| rung | " + " | ".join(heads) + " |", "|---" * (len(heads) + 1) + "|"]  # fmt: skip
        b0 = blocks[0]
        rows = [(b0["base"], b0["base_means"])] + [(b["sft"], b["sft_means"]) for b in blocks]
        for label, means in rows:
            cells = [_f(means[s][m], _digits(m)) for m, s, _ in HEADLINE]
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += [
        "* = CI excludes 0 (uncorrected). n/t = not testable (fewer than 8 clusters). Slice per column: "
        "answerable for the false-refusal and key-fact columns, out-of-corpus for correct refusal, all 100 dev jobs "
        "for the rest. False refusal: lower is better; key-fact and correct refusal: higher is better.",
        "",
    ]
    if results["scorer_notes"]:
        lines += ["## Scorer notes", "", *[f"- {n}" for n in results["scorer_notes"]], ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- blind sheet


def sheet_slice(job: Any) -> str:
    if not job.answerable:
        return "ooc"
    if job.ctx_mode == "gold":
        return "gold"
    return "top4_no_gold" if job.gold_index is None else "top4_with_gold"


def select_sheet_jobs(
    jobs: Sequence[Any], answers_a: Mapping[str, str], answers_b: Mapping[str, str], n: int = SHEET_N, seed: int = SEED
) -> list[Any]:
    """About `n` jobs, stratified over (script, slice) cells: passes alternate between a seeded random job and the job
    where the two answers differ most, cell by cell, until `n` are chosen or the cells are used up."""
    rng = random.Random(seed)
    cells: dict[tuple[str, str], list[Any]] = {}
    for j in sorted(jobs, key=lambda x: x.job_id):
        cells.setdefault((j.language, sheet_slice(j)), []).append(j)
    order = sorted(k for k in cells if k[1] in ("gold", "top4_no_gold", "ooc")) + sorted(
        k for k in cells if k[1] == "top4_with_gold"
    )
    chosen: list[Any] = []
    rounds = 0
    while len(chosen) < n and any(cells.values()):
        for cell in order:
            if len(chosen) >= n:
                break
            pool = cells[cell]
            if not pool:
                continue
            if rounds % 2 == 0 and cell[1] != "top4_with_gold":
                pick = rng.choice(pool)
            else:
                pick = max(pool, key=lambda j: (_difference(answers_a[j.job_id], answers_b[j.job_id]), j.job_id))
            pool.remove(pick)
            chosen.append(pick)
        rounds += 1
    return sorted(chosen, key=lambda j: j.job_id)


SHEET_COLUMNS = (
    "job_id", "script", "slice", "question", "retrieved_passage_ids", "retrieved_passages",
    "key_facts_expected", "answer_A", "answer_B", "owner_choice", "owner_notes",
)  # fmt: skip
KEY_COLUMNS = ("job_id", "answer_A_is", "answer_B_is", "answers_identical", "seed")
OOC_EXPECTED = "(none: out-of-corpus; the right answer is the not-found refusal)"


def sheet_rows(
    jobs: Sequence[Any], base_answers: Mapping[str, str], sft_answers: Mapping[str, str],
    label_base: str, label_sft: str, seed: int = SEED,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:  # fmt: skip
    """(sheet rows, key rows). The A/B order of each row is drawn from `Random(seed)` in job-id order; the key rows say
    which rung is A and B. The sheet itself carries no rung name, no config label and no sha."""
    rng = random.Random(seed)
    sheet, key = [], []
    for j in sorted(jobs, key=lambda x: x.job_id):
        base_is_a = rng.random() < 0.5
        a, b = (base_answers, sft_answers) if base_is_a else (sft_answers, base_answers)
        ids, text = passage_cell(j)
        sheet.append({
            "job_id": j.job_id, "script": j.language, "slice": sheet_slice(j), "question": j.question,
            "retrieved_passage_ids": ids, "retrieved_passages": text,
            "key_facts_expected": "; ".join(j.key_facts) if j.key_facts else OOC_EXPECTED,
            "answer_A": a[j.job_id], "answer_B": b[j.job_id], "owner_choice": "", "owner_notes": "",
        })  # fmt: skip
        key.append({
            "job_id": j.job_id, "answer_A_is": label_base if base_is_a else label_sft,
            "answer_B_is": label_sft if base_is_a else label_base,
            "answers_identical": str(base_answers[j.job_id] == sft_answers[j.job_id]).lower(), "seed": str(seed),
        })  # fmt: skip
    return sheet, key
