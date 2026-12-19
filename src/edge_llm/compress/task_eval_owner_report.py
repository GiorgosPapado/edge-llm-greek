"""N-model report of the owner set (plan PLAN_owner-model-test-set.md, phase 4). Pure: no model, GPU, network, clock;
the caller loads the cache and the set and passes them in. Desktop proxy, not a phone measurement.

Input: per rung (config label, or `label@arm` for an A1 prompt arm) the answers of every owner job. An arm rung takes
its rag-family answers from the arm run and its (c) general answers from the SAME rung's app run (`merged_answers`).
Output (`build_results`, `render_tables`): one slice per category and per category x language, a column per rung (mean
and n), paired cluster-bootstrap contrasts of every other rung against the reference rung (`owner_contrasts`: the
MIN_CLUSTERS and denominator gates; `n/c` = not computed because a gate failed), letter bias for gen_mc, and the labels
the plan requires. The rendered output holds qids and aggregates only: NO question, passage, option, key-fact or answer
text (`find_text_leaks` checks the rendered text against the set before anything is written).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from edge_llm.compress import task_eval as te
from edge_llm.compress import task_eval_owner as ow
from edge_llm.compress.task_eval import TaskEvalError

REFERENCE_DEFAULT = "qwen3-1.7b/Q8_0"
MIN_GAP = 0.15  # the smallest paired gap this set can show at about 30 clusters (CI half-width about 0.16)
LEAK_WINDOW = 20  # a run of this many characters of set or answer text in the output is a leak
LOOKS_KEY = "looks"

CATEGORY_METRICS: dict[str, tuple[tuple[str, str], ...]] = {
    "rag_answerable": (
        ("key_fact_coverage", "key-fact coverage (norm., alt. groups)"), ("all_facts", "all key facts present"),
        ("false_refusal", "false refusal"), ("copy_any", "passage copy (any)"), ("sentence_copy", "near-verbatim copy"),
        ("key_fact_noncopy", "key-fact, non-copy answers"), ("disclaimer_when_needed", "disclaimer when expected"),
        ("disclaimer_when_not_needed", "disclaimer when not expected"), ("think_leak", "think-block leaks"),
    ),
    "rag_refuse_offdomain": (
        ("correct_refusal", "correct refusal"), ("answered_anyway", "answered anyway"),
        ("think_leak", "think-block leaks"),
    ),
    "rag_refuse_ontopic": (
        ("correct_refusal", "correct refusal"), ("answered_anyway", "answered anyway"),
        ("key_fact_in_answer", "the unanswerable fact appears (fabrication signal)"),
        ("think_leak", "think-block leaks"),
    ),
    "gen_short": (
        ("key_fact_coverage", "key-fact coverage (norm., alt. groups)"), ("all_facts", "all key facts present"),
        ("greek_floor_ok", "Greek-script floor ok"), ("refused_without_context", "refusal without context"),
        ("empty", "empty"), ("think_leak", "think-block leaks"),
    ),
    "gen_mc": (
        ("mc_correct", "MC accuracy"), ("unparseable", "unparseable letter"), ("think_leak", "think-block leaks"),
    ),
}  # fmt: skip
LOWER_IS_BETTER = frozenset(
    {"false_refusal", "answered_anyway", "key_fact_in_answer", "copy_any", "sentence_copy", "refused_without_context",
     "empty", "unparseable", "think_leak"}
)  # fmt: skip


class OwnerReportError(TaskEvalError):
    """The columns, the reference or the output are not what the report needs."""


# ---------------------------------------------------------------- columns


def column_label(config_label: str, arm: str = ow.APP_ARM) -> str:
    return config_label if arm == ow.APP_ARM else f"{config_label}@{arm}"


def merged_answers(
    jobs: Sequence[ow.OwnerJob], app_answers: Mapping[str, str], arm_answers: Mapping[str, str] | None = None
) -> dict[str, str]:
    """Answers of every owner job of one column. App column: the app run. Arm column: the rag-family jobs from the arm
    run, the general (c) jobs from the rung's app run (the arm run does not contain them)."""
    out: dict[str, str] = {}
    for j in jobs:
        src = arm_answers if (arm_answers is not None and j.family == ow.RAG) else app_answers
        if j.job_id not in src:
            raise OwnerReportError(f"no answer for job {j.job_id}")
        out[j.job_id] = src[j.job_id]
    return out


def auto_ok(job: ow.OwnerJob, score: Mapping[str, Any]) -> float | None:
    """The automatic verdict of one answer: (a) and (c1) all key facts present, (b) a correct refusal, (c2) the right
    letter. Lexical, not correctness. Used by the blind sheet's key and the unblinding agreement."""
    metric = {"rag_answerable": "all_facts", "gen_short": "all_facts", "gen_mc": "mc_correct"}.get(
        job.category, "correct_refusal"
    )
    v = score.get(metric)
    return None if v is None else float(v)


# ---------------------------------------------------------------- results


def _cell(c: Mapping[str, Any] | None) -> dict[str, Any]:
    """A contrast as the report states it: delta and CI, or `n/c` with the reason when a gate fails."""
    if not c or "mean_diff" not in c:
        return {"n_c": True, "reason": "fewer than 2 paired jobs", "n": (c or {}).get("n", 0)}
    if c.get("testable") is False:
        return {"n_c": True, "reason": f"{c.get('n_clusters')} clusters < {te.MIN_CLUSTERS}", "n": c.get("n")}
    if c.get("comparable") is False:
        return {"n_c": True, "reason": str(c.get("report_verdict")), "n": c.get("n")}
    return {
        "n_c": False, "delta": c["mean_diff"], "lower": c["lower"], "upper": c["upper"],
        "excludes_zero": bool(c["excludes_zero"]), "n": c.get("n"), "n_clusters": c.get("n_clusters"),
        "shown": bool(c["excludes_zero"]) and abs(c["mean_diff"]) >= MIN_GAP,
    }  # fmt: skip


def table_slices(jobs: Sequence[ow.OwnerJob]) -> list[tuple[str, str, str | None]]:
    """(slice name, category, language) per table: each category over all languages, then per language."""
    out: list[tuple[str, str, str | None]] = []
    for cat in ow.RAG_CATEGORIES + ow.GEN_CATEGORIES:
        if not any(j.category == cat for j in jobs):
            continue
        out.append((f"own_{cat}", cat, None))
        out += [(f"own_{cat}_{lang}", cat, lang) for lang in sorted({j.language for j in jobs if j.category == cat})]
    return out


def build_results(
    jobs: Sequence[ow.OwnerJob], columns: Mapping[str, Mapping[str, str]], reference: str,
    n_boot: int = te.N_BOOT, seed: int = te.SEED,
) -> dict[str, Any]:  # fmt: skip
    """The results dict (qids and aggregates only). `columns[label][job_id]` = answer; `reference` is a column label."""
    if reference not in columns:
        raise OwnerReportError(f"reference rung {reference!r} is not among the complete columns {sorted(columns)}")
    scores = {lab: ow.score_owner_all(jobs, ans) for lab, ans in columns.items()}
    slices = table_slices(jobs)
    names = [s for s, _, _ in slices]
    means = {lab: ow.owner_means(sc, jobs) for lab, sc in scores.items()}
    out_slices: dict[str, Any] = {}
    n_computed = n_nc = 0
    for name, cat, lang in slices:
        in_slice = [j for j in jobs if name in j.slices]
        metrics = [m for m, _ in CATEGORY_METRICS[cat]]
        contrasts: dict[str, Any] = {}
        for lab in columns:
            if lab == reference:
                continue
            raw = ow.owner_contrasts(scores[lab], scores[reference], jobs, metrics, [name], n_boot, seed)[name]
            contrasts[lab] = {m: _cell(raw.get(m)) for m in metrics}
            n_nc += sum(c["n_c"] for c in contrasts[lab].values())
            n_computed += sum(not c["n_c"] for c in contrasts[lab].values())
        out_slices[name] = {
            "category": cat, "language": lang, "n_jobs": len(in_slice),
            "n_clusters": len({j.cluster for j in in_slice}),
            "means": {
                lab: {m: {"mean": means[lab][name][m], "n": means[lab][name][f"n_{m}"]} for m in metrics}
                for lab in columns
            },
            "contrasts_vs_reference": contrasts,
        }  # fmt: skip
    return {
        "reference": reference, "rungs": list(columns), "n_jobs": len(jobs), "slices": out_slices,
        "slice_order": names,
        "letter_bias": {lab: ow.letter_distribution(sc, jobs) for lab, sc in scores.items()},
        "contrast_method": f"paired by job id, cluster bootstrap (cluster = gold passage for (a), base question for "
        f"(b)/(c)), n_boot={n_boot}, seed {seed}; delta = rung - reference; n/c when fewer than {te.MIN_CLUSTERS} "
        "clusters or fewer than 2 paired jobs",
        "n_contrasts_computed": n_computed, "n_contrasts_not_computed": n_nc,
        "n_contrasts_uncorrected": n_computed + n_nc,
        "min_gap_shown": MIN_GAP,
        "definitions": {
            "auto_ok": "(a)/(c1) all key facts present (alternatives allowed), (b) correct refusal, (c2) right letter",
            "refusal_without_context": "a (c) answer that is the not-found sentence or a refusal: counted wrong",
            "think_leak": "answers with a leaked think block (stripped before (c) scoring)",
            "letter_bias": "how often each letter was chosen against the gold letters (gen_mc)",
        },
    }  # fmt: skip


# ---------------------------------------------------------------- labels

SET_LABEL = (
    "OWNER SET v0: private, agent-drafted INVENTED + owner-reviewed, not in git (manifest sha {sha}); not a ledger test"
)


def caveats(results: Mapping[str, Any], set_sha: str, looks: int, unreviewed: bool, reference: str) -> list[str]:
    """The labels and limits every owner report carries (plan, Phase 5 acceptance)."""
    out = [
        SET_LABEL.format(sha=set_sha) + (". SET UNREVIEWED (run with --allow-unreviewed)" if unreviewed else ""),
        "DESKTOP PROXY, NOT A PHONE MEASUREMENT: llama.cpp on one desktop GPU.",
        "SINGLE SEED, GREEDY: temperature 0, seed 0, one run per rung; a second run could move a neighbouring pair.",
        "SELECTION ON THIS SET IS OPTIMISTIC: this is an owner acceptance check, not a held-out test. "
        f"This is look number {looks} at this set (the counter is in the private manifest); the ranking of rungs on "
        "it overstates how good the best rung will be elsewhere.",
        f"UNCORRECTED MULTIPLICITY: {results['n_contrasts_uncorrected']} paired contrasts "
        f"({len(results['rungs']) - 1} rungs x category/language slices x metrics) are computed without correction; "
        f"{results['n_contrasts_not_computed']} are n/c. About 1 in 20 computed contrasts excludes 0 by chance; a "
        "star is a hint, not a finding.",
        f"LOW POWER: with about 30 clusters per block the paired 95% interval is about +-0.16, so only gaps of about "
        f"{MIN_GAP:.2f} or more can be shown (about 0.2 on the 4-option MC, chance 0.25). No star means NOT SHOWN, it "
        "does not mean no difference. Language variants of one question are correlated and add little effective n; "
        "the (b) blocks have about 10 clusters each and are descriptive.",
        "CPU/GPU PARITY: these are GPU answers; the CPU build is not byte-identical (38-77% on the 0.6B rungs), so a "
        "gap between neighbouring 0.6B rungs is inside what the build alone changes.",
        f"Contrasts are against the reference rung {reference} (app prompt); an A1 arm column (label@arm) takes its "
        "(c) answers from the same rung's app run, since the arm changes the (a)/(b) prompt only.",
        "SCORING IS LEXICAL: key-fact presence after normalisation, not correctness; (c) absolute scores are not "
        "claims (pretraining contamination cancels only in comparisons between rungs of one base model).",
    ]
    return out


# ---------------------------------------------------------------- markdown


def _f(v: float | None, d: int = 2) -> str:
    return "-" if v is None else f"{v:.{d}f}"


def _contrast_text(c: Mapping[str, Any]) -> str:
    if c["n_c"]:
        return "n/c"
    star = "*" if c["excludes_zero"] else ""
    shown = "" if c["shown"] else " (not shown)" if not c["excludes_zero"] else " (small)"
    return f"{c['delta']:+.2f} [{c['lower']:+.2f}, {c['upper']:+.2f}]{star}{shown}"


def render_tables(results: Mapping[str, Any]) -> str:
    """One means table and one contrast table per slice. Qids and aggregates only."""
    rungs, ref = results["rungs"], results["reference"]
    others = [r for r in rungs if r != ref]
    lines = [f"Reference rung: {ref}. Rungs: {', '.join(rungs)}.", ""]
    for name in results["slice_order"]:
        s = results["slices"][name]
        metrics = [m for m, _ in CATEGORY_METRICS[s["category"]]]
        head = dict(CATEGORY_METRICS[s["category"]])
        lines += [f"### {name} ({s['n_jobs']} jobs, {s['n_clusters']} clusters)", "",
                  "| metric | " + " | ".join(rungs) + " |", "|---" * (len(rungs) + 1) + "|"]  # fmt: skip
        for m in metrics:
            cells = [f"{_f(s['means'][r][m]['mean'])} (n={s['means'][r][m]['n']})" for r in rungs]
            lines.append(f"| {head[m]} | " + " | ".join(cells) + " |")
        if others:
            lines += ["", f"Paired delta against {ref}", "",
                      "| metric | " + " | ".join(others) + " |", "|---" * (len(others) + 1) + "|"]  # fmt: skip
            for m in metrics:
                lines.append(
                    f"| {head[m]} | "
                    + " | ".join(_contrast_text(s["contrasts_vs_reference"][r][m]) for r in others)
                    + " |"
                )
        lines.append("")
    if any(d["n"] for d in results["letter_bias"].values()):
        lines += ["### gen_mc letter choice (all languages)", "", "| rung | A | B | C | D | none | gold A/B/C/D |",
                  "|---|---|---|---|---|---|---|"]  # fmt: skip
        for r in rungs:
            d = results["letter_bias"][r]
            ch = d["chosen"]
            gold = "/".join(str(d["gold"].get(k, 0)) for k in ow.LETTERS)
            lines.append(f"| {r} | {ch['A']} | {ch['B']} | {ch['C']} | {ch['D']} | {ch['none']} | {gold} |")
        lines.append("")
    lines += [
        f"* = CI excludes 0 (uncorrected). A starred gap below {results['min_gap_shown']:.2f} is marked (small); an "
        "unstarred cell is (not shown): that is not 'no difference'. n/c = not computed (fewer than "
        f"{te.MIN_CLUSTERS} clusters or fewer than 2 paired jobs). Lower is better for false refusal, answered anyway, "
        "fabrication, copy, refusal without context, empty, unparseable and think leaks.", "",
    ]  # fmt: skip
    return "\n".join(lines)


# ---------------------------------------------------------------- privacy of the output


def _windows(text: str) -> set[str]:
    return {text[i : i + LEAK_WINDOW] for i in range(len(text) - LEAK_WINDOW + 1)}


def find_text_leaks(rendered: str, texts: Mapping[str, str]) -> list[str]:
    """Ids (qids, pids, never the text) of the `texts` that share a run of LEAK_WINDOW characters with `rendered`.
    Text shorter than the window is skipped; so are windows of fewer than 4 distinct characters (rules, padding)."""
    seen = {w for w in _windows(rendered) if len(set(w)) >= 4}
    return sorted(k for k, t in texts.items() if any(w in seen for w in _windows(t)))


def set_texts(oset: Any, columns: Mapping[str, Mapping[str, str]]) -> dict[str, str]:
    """Every question, passage, option, key-fact alternative and answer of the run, by an opaque id."""
    out: dict[str, str] = {}
    for p in oset.passages:
        out[f"passage {p.pid}"] = p.text
    for it in oset.items:
        out[f"question {it.qid}"] = it.question
        out.update({f"option {it.qid}/{k}": v for k, v in it.options})
        out.update({f"fact {it.qid}/{i}/{k}": a for i, g in enumerate(it.key_facts) for k, a in enumerate(g)})
    for lab, ans in columns.items():
        out.update({f"answer {lab}/{jid}": a for jid, a in ans.items()})
    return out


def check_text_free(rendered: str, oset: Any, columns: Mapping[str, Mapping[str, str]]) -> None:
    """Raise OwnerReportError naming the leaked ids (never the text) when the output holds set or answer text."""
    leaks = find_text_leaks(rendered, set_texts(oset, columns))
    if leaks:
        raise OwnerReportError(f"the report would contain text of {len(leaks)} set/answer items, first: {leaks[:5]}")


# ---------------------------------------------------------------- looks (private manifest)


def bump_looks(directory: Path) -> int:
    """Increment `looks` in the PRIVATE manifest `<directory>/manifest.json` (same JSON layout the manifest tool writes,
    LF) and return the new count. The committed text-free copy is NOT touched; refresh it deliberately with
    `tools/owner_set.py manifest`, which carries `looks` over from the private manifest."""
    path = Path(directory) / "manifest.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc[LOOKS_KEY] = int(doc.get(LOOKS_KEY, 0)) + 1
    path.write_bytes((json.dumps(doc, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8"))
    return int(doc[LOOKS_KEY])
