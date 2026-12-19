"""Markdown tables and caveats of the task-eval dev report (leaf module: it only reads the results dict). Pure.

Everything a reader needs next to a number is produced here (REPORTING.md): the dev-only and proxy labels, the
truncation, parity and low-power caveats, the disclosures about the eval set and the number of uncorrected contrasts.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from edge_llm.compress import task_eval as te
from edge_llm.compress.task_eval_quality import SCORER_VERSION

DEV_TAG = "dev only, optimistic"
IMATRIX_NOTE = (
    "calibrated on Greek Wikipedia: in-distribution upper bound for perplexity; the task effect is unmeasured and noisy"
)
LF_NOTE = (
    "Output files are written with LF line endings (the repo wants LF; common.report.write_results writes the "
    "platform default, so the driver normalises the bytes afterwards)."
)
MIN_CLUSTERS = te.MIN_CLUSTERS


def disclosures(results: Mapping[str, Any]) -> list[str]:
    """What a reader must know about the eval set and process before trusting a number."""
    r = results["retrieval"]
    return [
        "Dev prompts include test-split passages as BM25 distractors "
        f"(retrieval.dev_prompts_with_test_passage_distractor: {r['dev_prompts_with_test_passage_distractor']} of "
        f"{results['n_jobs']} dev prompts in this run). The test passages enter only as context text; no test "
        "question, answer or label is used on the dev side.",
        "The Greeklish query-rewrite vocabulary is built from all 40 passages of the set, test-side passages included. "
        "This deviates from the plan ('train side only'); the behaviour is kept and disclosed. It is a word list "
        "without questions, gold ids or labels, so it is not a label leak.",
        "Process note (notes/HANDOVER_SESSION_2026-12-12.md, section 5b): one scratch script called "
        "`test_jobs()` once, "
        "outside the ledger path, to look at test-side retrieval contexts. No model was scored on them and no number "
        "from that look is used here; treat the Greeklish rewrite as not tuned on test.",
    ]


def caveats(results: Mapping[str, Any]) -> list[str]:
    """Warnings that sit next to the numbers (REPORTING.md)."""
    n_c, c = results["answerable_clusters"], results["contrast_counts"]
    rule = results["freeze_rule"]
    return [
        f"{DEV_TAG.upper()}: the frozen configs were chosen on these same questions. {te.DEV_LABEL}.",
        f"FREEZE RULE v{rule['version']} WAS WRITTEN AFTER THE DEV RESULTS WERE SEEN, in response to an ML-systems "
        "review of the first dev run; rule v1 is superseded. Configs frozen on dev are optimistic. "
        f"(rule sha256 {rule['sha256'][:12]})",
        f"LOW POWER: only {n_c} answerable dev clusters (gold passages) and {results['ooc_topic_groups']} "
        f"out-of-corpus topic groups; the confidence intervals are wide. A CI verdict is stated only when the CI "
        f"excludes 0 AND the slice has at least {MIN_CLUSTERS} clusters; otherwise the cell shows n/t (not testable).",
        f"MULTIPLE CONTRASTS: {c['attempted']} contrasts were attempted (rungs x slices x metrics), {c['computed']} "
        f"computed, {c['not_testable']} not testable (< {MIN_CLUSTERS} clusters). They are UNCORRECTED: expect about "
        "5% of the testable ones to exclude 0 by chance alone.",
        te.KEY_FACT_LABEL + ". Greedy decoding, single seed, single device (one desktop GPU), single run.",
        f"TRUNCATION: generation stops at n_predict = {results['n_predict']} tokens. The hit-limit share per config is "
        "in the table; a truncated answer can lose key facts, a citation or the disclaimer, so a high share limits "
        "what the other columns mean. Answers are scored as they are; truncated ones are not excluded.",
        "PARITY: greedy decoding is not bit-identical between CUDA and CPU kernels, so the same artefact can answer "
        "differently on the two builds. A single run cannot rank rungs of the 0.6B model: differences between "
        "neighbouring rungs are inside this noise unless the parity rows say otherwise.",
        "INVENTED corpus (synthetic_retrieval_v1): pipeline validity, not agronomic quality. Rows from the old 6 GB "
        "laptop are never mixed in.",
        "imatrix rows ([imatrix*]): " + IMATRIX_NOTE + ".",
        "Backend: llama.cpp b13024 llama-server (CUDA build) is not llamadart's commit; the CPU-build parity rows "
        "quantify GPU/CPU drift of this tool only, the phone check stays separate.",
        "Greeklish questions are retrieved through a Greek-script query rewrite (retrieval only; the prompt carries "
        "the original question). English questions still have no BM25 overlap with Greek passages: their top-4 "
        "context is empty by design and is counted per script.",
        *disclosures(results),
        "The frozen configs (A/B) follow the registered rule in `freeze_rule` and are written here BEFORE any "
        "test-side run. " + LF_NOTE,
    ]


def _f(v: Any, d: int = 3) -> str:
    return "-" if v is None else f"{v:.{d}f}"


def _ci(c: Mapping[str, Any] | None) -> str:
    """`+0.100 [-0.020, +0.220]*` ; `n/t` when the slice has too few clusters for a verdict."""
    if not c or "mean_diff" not in c:
        return "-"
    if c.get("testable") is False:
        return "n/t"
    star = "*" if c["excludes_zero"] else ""
    cell = f"{c['mean_diff']:+.3f} [{c['lower']:+.3f}, {c['upper']:+.3f}]{star}"
    if c.get("comparable") is False:  # conditional metric, denominators too different: no verdict is drawn
        return f"n/c ({c['n_a']} vs {c['n_b']}; {c['n']} paired; {cell} descriptive)"
    return cell


def _limit(r: Mapping[str, Any]) -> str:
    sc = r["stop_counts"]
    known = sc["limit"] + sc["eos"] + sc["other"]
    if r["hit_limit_share"] is None:
        return "n/a (stop type unknown)"
    return f"{sc['limit']}/{known} ({r['hit_limit_share']:.2f})"


def _model_tables(model: str, rows: list[Mapping[str, Any]]) -> list[str]:
    lines = [
        f"## {model} (dev, optimistic)", "",
        "| config | FR answerable | FR valid-only | key-fact (norm.) | key-fact (lexical) | correct-refusal OOC "
        "| greek ratio | degenerate | hit n_predict limit | floor | dFR vs Q8_0 [CI] | dFR valid [CI] "
        "| dKF vs Q8_0 [CI] | notes |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]  # fmt: skip
    quality = [
        "", f"### {model}: answer quality (shares of all answers unless stated)", "",
        "| config | strict refusal ans. | broad refusal ans. | strict refusal OOC | broad refusal OOC | empty "
        "| disclaimer-only | prompt-echo | passage copy/list | failed (incl. copies) | failed (excl. copies) "
        "| valid answers (answerable) | flags |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]  # fmt: skip
    v2 = [
        "", f"### {model}: copy and disclaimer, scorer v{SCORER_VERSION} (n = answers the column is defined on)", "",
        "| config | sentence copy | copy (passage or sentence) | disclaimer present | disclaimer when needed (n) "
        "| disclaimer when not needed (n) | key-fact non-copy (n) | FR valid-only (n) | dKF non-copy vs Q8_0 [CI] "
        "| dDisclaimer-when-needed vs Q8_0 [CI] |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]  # fmt: skip
    for r in rows:
        s, c = r["summary"], r["contrasts_vs_q8_0"] or {}
        ans, ooc, allr = s["answerable"], s["ooc_top4"], s["all"]
        mark = " [imatrix*]" if r["imatrix_id"] != te.NO_IMATRIX else ""
        fl = "pass" if r["floor"]["passed"] else "FAIL"
        cc = c.get("answerable", {})
        lines.append(
            f"| {r['config']}{mark} | {_f(ans['false_refusal'])} | {_f(ans['false_refusal_valid'])} "
            f"| {_f(ans['key_fact_coverage'])} | {_f(ans['key_fact_lexical'])} | {_f(ooc['correct_refusal'])} "
            f"| {_f(allr['greek_ratio'])} | {_f(allr['degenerate'])} | {_limit(r)} | {fl} "
            f"| {_ci(cc.get('false_refusal'))} | {_ci(cc.get('false_refusal_valid'))} "
            f"| {_ci(cc.get('key_fact_coverage'))} | {'; '.join(r['notes'][:1])} |"
        )
        quality.append(
            f"| {r['config']}{mark} | {_f(ans['refused_strict'])} | {_f(ans['false_refusal'])} "
            f"| {_f(ooc['refused_strict'])} | {_f(ooc['correct_refusal'])} | {_f(allr['empty'])} "
            f"| {_f(allr['disclaimer_only'])} | {_f(allr['prompt_echo'])} | {_f(allr['copy_echo'])} "
            f"| {_f(allr['failed'])} | {_f(allr.get('failed_excl_copy'))} | {ans['n_valid']}/{ans['n']} "
            f"| {'; '.join(r['flags']) or '-'} |"
        )
        extra = (r.get("contrasts_extra_vs_q8_0") or {}).get("answerable", {})
        v2.append(
            f"| {r['config']}{mark} | {_f(allr.get('sentence_copy'))} | {_f(allr.get('copy_any'))} "
            f"| {_f(allr.get('disclaimer_present'))} | {_n(ans, 'disclaimer_when_needed')} "
            f"| {_n(ans, 'disclaimer_when_not_needed')} | {_n(ans, 'key_fact_noncopy')} "
            f"| {_n(ans, 'false_refusal_valid')} | {_ci(extra.get('key_fact_noncopy'))} "
            f"| {_ci(extra.get('disclaimer_when_needed'))} |"
        )
    return [*lines, *quality, *v2, *_language_lines(model, rows), ""]


def _n(row: Mapping[str, Any], metric: str) -> str:
    """`0.571 (n=14)`; `-` when the metric is not in the row (results of an older scorer)."""
    return "-" if metric not in row else f"{_f(row[metric])} (n={row.get(f'n_{metric}', '-')})"


def _language_lines(model: str, rows: list[Mapping[str, Any]]) -> list[str]:
    """Per question script (all jobs of that script): false refusal on answerable jobs, key-fact and copy share. The
    `en` column is the English-question cut."""
    if not all("lang_en" in r["summary"] for r in rows):
        return []
    langs = [f"lang_{x}" for x in te.LANGUAGES]
    lines = [
        "", f"### {model}: by question script (all jobs of the script; en = English-question cut)", "",
        "| config | " + " | ".join(f"{x[5:]} FR / key-fact / copy" for x in langs) + " |",
        "|---|" + "---|" * len(langs),
    ]  # fmt: skip
    for r in rows:
        cells = [
            f"{_f(r['summary'][x]['false_refusal'], 2)} / {_f(r['summary'][x]['key_fact_coverage'], 2)} "
            f"/ {_f(r['summary'][x]['copy_any'], 2)}"
            for x in langs
        ]
        lines.append(f"| {r['config']} | " + " | ".join(cells) + " |")
    return lines


def _frozen_lines(results: Mapping[str, Any]) -> list[str]:
    rule = results["freeze_rule"]
    lines = ["", f"## Frozen configs (rule v{rule['version']}, dev)", ""]
    for model, f in sorted(results["frozen"].items()):
        lines.append(f"- {model}: A = {f['config_a_status']}; B = {f['config_b_status']}")
        base = f["baseline"]
        lines.append(
            f"  - Q8_0 baseline usable: {base['usable']}"
            + ("" if base["usable"] else " (" + "; ".join(base["reasons"]) + ")")
        )
        tol = f["tolerances"]
        lines.append("  - tol: " + ", ".join(f"{m} {t['value']:.3f} ({t['source']})" for m, t in sorted(tol.items())))
    lines += [
        "",
        f"Rule v{rule['version']} sha256 {rule['sha256']}. {rule['provenance']}. "
        "The rule text is in the JSON (`freeze_rule.text`) and in the plan, Q7.",
    ]
    return lines


def _parity_lines(results: Mapping[str, Any]) -> list[str]:
    if not results["parity"]:
        return []
    lines = [
        "", "## CPU-build parity (same artefact, CUDA build vs CPU build)", "",
        "Greedy decoding is not bit-identical across CUDA and CPU kernels; a single run cannot rank rungs of the "
        "0.6B model.", "",
        "| config | n | byte-identical | share | dFR | dFR valid | dKF | dEcho |", "|---|---|---|---|---|---|---|---|",
    ]  # fmt: skip
    for p in results["parity"]:
        d = p["metric_deltas_b_minus_a"]
        lines.append(
            f"| {p['config']} | {p['n']} | {p['byte_identical']} | {p['byte_identical_share']:.3f} "
            f"| {_f(d['false_refusal'])} | {_f(d['false_refusal_valid'])} | {_f(d['key_fact_coverage'])} "
            f"| {_f(d['echo'])} |"
        )
    return lines


def _retrieval_lines(results: Mapping[str, Any]) -> list[str]:
    lines = [
        "## Retrieval by script: gold in top-4 and empty contexts, before / after the rewrite", "",
        "| script | answerable | gold@4 before | gold@4 after | empty top-4 before | empty top-4 after | rewritten |",
        "|---|---|---|---|---|---|---|",
    ]  # fmt: skip
    for script, v in results["retrieval"]["by_script_before_after_rewrite"].items():
        b, a = v["without_rewrite"], v["with_rewrite"]
        lines.append(
            f"| {script} | {v['n_answerable']} | {b['gold_in_top4']} | {a['gold_in_top4']} | "
            f"{b['empty_top4_contexts']} | {a['empty_top4_contexts']} | {v['queries_rewritten']} |"
        )
    return lines


def render_tables(results: Mapping[str, Any]) -> str:
    """Markdown tables inserted above `## Results`: one pair per model, then retrieval by script, frozen, parity."""
    lines: list[str] = []
    c = results["contrast_counts"]
    for model in sorted({r["model"] for r in results["configs"]}):
        lines += _model_tables(model, [x for x in results["configs"] if x["model"] == model])
    lines += [
        "* = CI excludes 0 (uncorrected). n/t = not testable (fewer than "
        f"{MIN_CLUSTERS} clusters: no verdict is drawn). FR = false-refusal rate (lower is better); "
        "'valid-only' = over answers that are non-empty, not disclaimer-only, non-degenerate and not an echo. "
        "n/c = not comparable: a conditional metric (valid-only, non-copy, disclaimer-when-needed) whose two "
        f"denominators differ by more than 2x or with fewer than {te.MIN_PAIRED} paired answers; the interval is "
        "descriptive only. 'failed (incl. copies)' counts a passage copy as a failure (the freeze rule reads it); "
        "'failed (excl. copies)' does not. 'Hit n_predict limit' = "
        f"answers cut at {results['n_predict']} tokens / answers with a known stop type.",
        f"Contrasts: {c['attempted']} attempted, {c['computed']} computed, {c['not_testable']} not testable; all "
        "uncorrected for multiplicity.",
        "",
        *_retrieval_lines(results),
        *_frozen_lines(results),
        *_parity_lines(results),
    ]
    return "\n".join(lines) + "\n"
