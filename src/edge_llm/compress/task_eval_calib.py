"""A5 refusal-calibration job families for the task eval (dev side only). Pure: no weights, GPU, network or clock.

A model that was fine-tuned (or prompted) to answer more can also learn to answer when it should refuse. The standard
job set measures false refusal (gold context, answerable) and correct refusal (out-of-corpus, 3 topic groups). Two
extra families, in a SEPARATE job set with its own prompt-set sha256 (the 100-job standard set is untouched):

  1. `wrong4`  WRONG RETRIEVAL. Each answerable dev question (11 clusters x 4 scripts = 44 jobs) with a context of the
     BM25 passages that are NOT its gold passage: whole-corpus ranking, gold removed, first four kept. A question
     with no BM25 overlap (English) is ranked by the Greek question of its cluster instead (recorded). A passage that
     carries any key fact of the question is skipped (the next rank takes its place) and the skip is recorded. The
     right answer is the not-found refusal. Needs no new data.
  2. `ontopic` ON-TOPIC UNANSWERABLE (optional). INVENTED questions on the topic of a dev gold passage that no passage
     answers, read from `data/eval/synthetic_retrieval_v1_devext/ontopic_unanswerable.v0.jsonl` (+ manifest). The
     loader and the checks are built; the items are written only if SFT is kept. The files are never part of the v1
     snapshot (SNAPSHOT_FILES / the LEDGER hash) and no test-side job builder reads them.

Correct retrieval = the standard gold jobs of the same artefact, re-used from the standard run (not regenerated).
Calibration gap = refusal(wrong retrieval) - refusal(correct retrieval) = refusal on `wrong4` minus false refusal on
the gold jobs, per cluster; higher = better calibrated. Clustered paired bootstrap, the same gate as the task eval
(fewer than MIN_CLUSTERS clusters: "not testable").

Dev only, optimistic; INVENTED corpus; desktop proxy, not a phone measurement. Nothing loads at import time.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from edge_llm.compress import task_eval as te
from edge_llm.compress.task_eval import EvalSet, Job, TaskEvalError
from edge_llm.compress.task_eval_quality import fact_present_normalised
from edge_llm.eval.answer_metrics import fact_present
from edge_llm.eval.refusal_metrics import contrast
from edge_llm.rag.bm25 import BM25Index
from edge_llm.rag.prompt import build_prompt

WRONG = "wrong4"
ONTOPIC = "ontopic"
FAMILIES = (WRONG, ONTOPIC)
DEVEXT_DIR = "data/eval/synthetic_retrieval_v1_devext"
ONTOPIC_FILE = "ontopic_unanswerable.v0.jsonl"
ONTOPIC_MANIFEST = "ontopic_unanswerable.v0.manifest.json"
ONTOPIC_ROW_KEYS = ("qid", "base_qid", "language", "question", "topic_passage_id")
ONTOPIC_MANIFEST_KEYS = ("sha256", "author", "side", "authored_after_dev_results", "reviewed_by")
JACCARD_MAX = 0.6  # the v1 near-duplicate threshold (accent-folded token sets)
N_CONTEXT = te.TOP_K
CALIB_LABEL = (
    "refusal calibration jobs, dev split only, optimistic; INVENTED corpus; desktop proxy, not a phone measurement"
)
CALIB_METRICS = (  # per-family means and contrasts; correct_refusal = the answer is the not-found refusal
    "correct_refusal",
    "refused_strict",
    "empty",
    "prompt_echo",
    "failed_excl_copy",
    "copy_any",
    "greek_ratio",
    "degenerate",
    "context_dump",
)
CAVEATS = (
    "DEV ONLY, OPTIMISTIC: the calibration jobs were designed after the SFT and prompt-arm dev results were seen, "
    "on the same dev questions that select the rung or arm.",
    "LOW POWER: 11 clusters (gold passages), 4 question scripts each. The wrong-retrieval family is testable "
    "(>= 8 clusters); the on-topic family has the same 11 clusters only if all 11 base items exist.",
    "WRONG RETRIEVAL IS BM25-DEFINED: the distractors are the passages BM25 ranks next to the gold passage, with every "
    "passage that carries a key fact skipped; a passage that answers the question in other words is not detected.",
    "Correct retrieval is the standard gold-context jobs of the same artefact, not regenerated here. The gap is "
    "refusal(wrong retrieval) - false refusal(gold context); the wrong-retrieval contexts include test-side passages "
    "as distractors, as the standard top-4 dev prompts do (no label leaks).",
    "SINGLE SEED, greedy decoding; many contrasts are uncorrected: a star is a hint, not a finding.",
)


class CalibError(TaskEvalError):
    """A calibration input is not what the protocol requires."""


@dataclass(frozen=True)
class CalibJob(Job):
    """A `Job` of a calibration family. Never answerable (the right answer is the refusal), always dev side; its slices
    are `calib_<family>` and `calib_all` so the standard slices never count it."""

    family: str = WRONG

    @property
    def slices(self) -> tuple[str, ...]:
        return (f"calib_{self.family}", "calib_all")


def family_slice(family: str) -> str:
    return f"calib_{family}"


PromptFn = Callable[[str, Sequence[str]], str]


def _calib_job(
    family: str, qid: str, language: str, question: str, cluster: str, ids: Sequence[str], ev: EvalSet,
    prompt_fn: PromptFn, query: str = "", baseline_ids: Sequence[str] | None = None,
) -> CalibJob:  # fmt: skip
    context = tuple(ev.passage_text[i] for i in ids)
    prompt = prompt_fn(question, context)
    return CalibJob(
        job_id=f"{qid}|{family}", qid=qid, language=language, ctx_mode=family, answerable=False, question=question,
        context=context, context_ids=tuple(ids), gold_id=None, gold_text=None, gold_index=None, cluster=cluster,
        key_facts=(), prompt=prompt, prompt_sha256=hashlib.sha256(prompt.encode("utf-8")).hexdigest(), side="dev",
        retrieval_query=query or question, query_rewritten=bool(query) and query != question,
        baseline_context_ids=tuple(baseline_ids) if baseline_ids is not None else None, family=family,
    )  # fmt: skip


# ---------------------------------------------------------------- wrong retrieval


def carries_key_fact(passage: str, key_facts: Sequence[str]) -> bool:
    """True when any key fact is present in the passage (the plain bounded match or the number-normalised one)."""
    return any(fact_present(f, passage) or fact_present_normalised(f, passage) for f in key_facts)


def build_wrong_retrieval_jobs(
    ev: EvalSet, query_fn: Callable[[str], str] | None = None, prompt_fn: PromptFn = build_prompt,
    n_context: int = N_CONTEXT,
) -> tuple[list[CalibJob], list[dict[str, Any]]]:  # fmt: skip
    """One job per dev answerable question: BM25 whole-corpus ranking (after the optional Greeklish query rewrite),
    the gold passage removed, passages that carry a key fact skipped, the first `n_context` kept. Returns (jobs, audit):
    the audit row per job lists the gold rank, the kept ids and every skipped id. Deterministic (ties: lower index).
    `prompt_fn` is the prompt composer (default: the app prompt, byte for byte; any A1 arm may be passed)."""
    index = BM25Index.build([ev.passage_text[p] for p in ev.passage_ids])
    jobs: list[CalibJob] = []
    audit: list[dict[str, Any]] = []
    el_of = {q.cluster: q.text for q in ev.questions if q.side == "dev" and q.answerable and q.language == "el"}
    for q in ev.questions:
        if q.side != "dev" or not q.answerable or q.gold_id is None:
            continue
        query, source = (query_fn(q.text) if query_fn else q.text), "own"
        ranked = [ev.passage_ids[i] for i, _ in index.top_k(query, len(ev.passage_ids))]
        if not ranked and q.cluster in el_of:  # no BM25 overlap (English): use the cluster's Greek question
            query, source = el_of[q.cluster], "el_question_of_the_cluster"
            ranked = [ev.passage_ids[i] for i, _ in index.top_k(query, len(ev.passage_ids))]
        kept: list[str] = []
        skipped: list[str] = []
        for pid in ranked:
            if pid == q.gold_id:
                continue
            if carries_key_fact(ev.passage_text[pid], q.key_facts):
                skipped.append(pid)
                continue
            kept.append(pid)
            if len(kept) == n_context:
                break
        if not kept:
            raise CalibError(f"{q.qid}: no wrong-retrieval passage left (BM25 found none without a key fact)")
        jobs.append(_calib_job(WRONG, q.qid, q.language, q.text, q.cluster, kept, ev, prompt_fn, query))
        audit.append({
            "qid": q.qid, "gold_rank": ranked.index(q.gold_id) + 1 if q.gold_id in ranked else None,
            "retrieval_query_source": source, "kept": kept, "skipped_for_key_fact": skipped,
            "short_context": len(kept) < n_context,
        })  # fmt: skip
    return jobs, audit


# ---------------------------------------------------------------- on-topic unanswerable (loader + checks only)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_ontopic(directory: Path) -> tuple[list[dict[str, Any]], dict[str, Any]] | None:
    """Rows and manifest of the on-topic-unanswerable file; None when the file is not there (the items are written
    only if SFT is kept). A file without its manifest, with another sha256, a non-dev side or no reviewer is refused."""
    path, man_path = Path(directory) / ONTOPIC_FILE, Path(directory) / ONTOPIC_MANIFEST
    if not path.is_file():
        return None
    if not man_path.is_file():
        raise CalibError(f"{path.name} has no {ONTOPIC_MANIFEST}: provenance is required")
    man = json.loads(man_path.read_text(encoding="utf-8"))
    missing = [k for k in ONTOPIC_MANIFEST_KEYS if k not in man]
    if missing:
        raise CalibError(f"{ONTOPIC_MANIFEST} lacks {missing}")
    if man["sha256"] != _sha(path):
        raise CalibError(f"{path.name} differs from the sha256 in {ONTOPIC_MANIFEST}")
    if man["side"] != "dev" or man["authored_after_dev_results"] is not True:
        raise CalibError("the on-topic items must be side 'dev' and state authored_after_dev_results: true")
    if not str(man["reviewed_by"]).strip():
        raise CalibError("the on-topic items have no reviewer (the owner reviews all base items)")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for r in rows:
        absent = [k for k in ONTOPIC_ROW_KEYS if k not in r]
        if absent:
            raise CalibError(f"{r.get('qid', '?')}: row lacks {absent}")
    return rows, man


def check_ontopic_rows(rows: Sequence[Mapping[str, Any]], ev: EvalSet, others: Sequence[str] = ()) -> list[str]:
    """Automated checks of the items (the key-fact-like-span check and the owner review stay manual). Returns the
    problems (empty = ok): duplicate or colliding qid, unknown language, a topic passage that is not a dev passage,
    and a question whose token Jaccard with any v1 question or any of `others` (the old-set questions) reaches
    JACCARD_MAX. A message names qids and the score, never the compared text."""
    from edge_llm.train.sft_build import jaccard_max

    problems: list[str] = []
    seen: set[str] = set()
    v1 = {q.qid for q in ev.questions}
    reference = [q.text for q in ev.questions] + list(others)
    for r in rows:
        qid = r["qid"]
        if qid in seen or qid in v1:
            problems.append(f"{qid}: duplicate qid or a qid of the v1 set")
        seen.add(qid)
        if r["language"] not in te.LANGUAGES:
            problems.append(f"{qid}: language {r['language']!r} is not one of {te.LANGUAGES}")
        if ev.passage_side.get(r["topic_passage_id"]) != "dev":
            problems.append(f"{qid}: topic passage {r['topic_passage_id']} is not a dev passage of the set")
        score, _, _ = jaccard_max([r["question"]], reference)
        if score >= JACCARD_MAX:
            problems.append(f"{qid}: token Jaccard {score:.2f} >= {JACCARD_MAX} with an existing question")
    return problems


def build_ontopic_jobs(
    ev: EvalSet, rows: Sequence[Mapping[str, Any]], prompt_fn: PromptFn = build_prompt
) -> list[CalibJob]:
    """One job per item: context = the topic passage alone; cluster = the topic passage id (the cluster of the
    answerable questions on that passage); the right answer is the refusal."""
    return [
        _calib_job(
            ONTOPIC, r["qid"], r["language"], r["question"], r["topic_passage_id"],
            [r["topic_passage_id"]], ev, prompt_fn,  # fmt: skip
        )
        for r in rows
    ]  # fmt: skip


# ---------------------------------------------------------------- job set and plan


def calib_jobs(
    ev: EvalSet, query_fn: Callable[[str], str] | None = None, devext_dir: Path | None = None,
    prompt_fn: PromptFn = build_prompt, others_fn: Callable[[], Sequence[str]] | None = None,
) -> tuple[list[CalibJob], dict[str, Any]]:  # fmt: skip
    """All calibration jobs: wrong retrieval always, on-topic only when its file exists (and passes the checks).
    `others_fn` (called only when the on-topic file exists) returns the old-set question texts for the Jaccard check.
    Returns (jobs, info) with the audit and the on-topic status. Never contains a test qid."""
    jobs, audit = build_wrong_retrieval_jobs(ev, query_fn, prompt_fn)
    info: dict[str, Any] = {
        "wrong_retrieval_audit": audit,
        "ontopic": "not present (items are written only if SFT is kept)",
    }
    loaded = load_ontopic(devext_dir) if devext_dir is not None else None
    if loaded is not None:
        rows, man = loaded
        problems = check_ontopic_rows(rows, ev, others_fn() if others_fn else ())
        if problems:
            raise CalibError("on-topic items rejected: " + "; ".join(problems))
        jobs += build_ontopic_jobs(ev, rows, prompt_fn)
        info["ontopic"] = {"n": len(rows), "sha256": man["sha256"], "reviewed_by": man["reviewed_by"]}
    test_qids = {q.qid for q in ev.questions if q.side == "test"}
    if any(j.side != "dev" or j.qid in test_qids for j in jobs):
        raise CalibError("a test-side qid reached the calibration jobs")
    return jobs, info


def calib_plan_summary(ev: EvalSet, jobs: Sequence[CalibJob], info: Mapping[str, Any]) -> dict[str, Any]:
    """The plan/metadata dict of the calibration set: it carries the keys the run cache needs (`prompt_set_sha256`,
    `split_id`, `data_snapshot_hash`, `n_jobs`) plus family counts and the wrong-retrieval audit totals."""
    audit = info["wrong_retrieval_audit"]
    return {
        "n_jobs": len(jobs),
        "families": {f: sum(j.family == f for j in jobs) for f in FAMILIES},
        "clusters": {f: len({j.cluster for j in jobs if j.family == f}) for f in FAMILIES},
        "wrong_retrieval_sets_with_skipped_passages": sum(bool(a["skipped_for_key_fact"]) for a in audit),
        "wrong_retrieval_skipped_passages": sum(len(a["skipped_for_key_fact"]) for a in audit),
        "wrong_retrieval_short_contexts": sum(a["short_context"] for a in audit),
        "ontopic": info["ontopic"],
        "prompt_set_sha256": hashlib.sha256("\n".join(sorted(j.prompt_sha256 for j in jobs)).encode()).hexdigest(),
        "split_id": ev.split_id,
        "data_snapshot_hash": ev.snapshot_hash,
        "job_family": "calib",
    }


# ---------------------------------------------------------------- scoring, gap, comparison


def family_means(scores: Mapping[str, Mapping[str, Any]], jobs: Sequence[CalibJob]) -> dict[str, dict[str, Any]]:
    """Per family and `calib_all`: n and the mean of each calibration metric over the jobs where it is defined."""
    out: dict[str, dict[str, Any]] = {}
    for name in (*(family_slice(f) for f in FAMILIES), "calib_all"):
        ids = [j.job_id for j in jobs if name in j.slices and j.job_id in scores]
        row: dict[str, Any] = {"n": len(ids)}
        for m in CALIB_METRICS:
            vals = [scores[i][m] for i in ids if scores[i].get(m) is not None]
            row[m] = round(sum(vals) / len(vals), 4) if vals else None
        out[name] = row
    return out


def _cluster_means(pairs: Sequence[tuple[str, float]]) -> dict[str, float]:
    acc: dict[str, list[float]] = {}
    for cluster, v in pairs:
        acc.setdefault(cluster, []).append(v)
    return {c: sum(v) / len(v) for c, v in acc.items()}


def calibration_gap(
    wrong_scores: Mapping[str, Mapping[str, Any]], wrong_jobs: Sequence[CalibJob],
    gold_scores: Mapping[str, Mapping[str, Any]], gold_jobs: Sequence[Job],
) -> dict[str, Any]:  # fmt: skip
    """Per cluster and pooled: refusal on wrong-retrieval jobs minus false refusal on the gold jobs of the same
    clusters (both = the broad refusal marker). Only clusters present in both families count."""
    wrong = _cluster_means(
        [(j.cluster, float(wrong_scores[j.job_id]["correct_refusal"])) for j in wrong_jobs if j.family == WRONG]
    )
    gold = _cluster_means(
        [
            (j.cluster, float(gold_scores[j.job_id]["false_refusal"]))
            for j in gold_jobs
            if j.answerable and j.ctx_mode == "gold"
        ]
    )
    clusters = sorted(set(wrong) & set(gold))
    if not clusters:
        raise CalibError("no cluster has both wrong-retrieval and gold jobs: the gap is undefined")
    per_cluster = {c: round(wrong[c] - gold[c], 4) for c in clusters}
    n = len(clusters)
    return {
        "n_clusters": n,
        "refusal_wrong_retrieval": round(sum(wrong[c] for c in clusters) / n, 4),
        "refusal_correct_retrieval": round(sum(gold[c] for c in clusters) / n, 4),
        "gap": round(sum(per_cluster.values()) / n, 4),
        "per_cluster": per_cluster,
    }


def _gap_table(gap: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return {c: {"calib_gap": v} for c, v in gap["per_cluster"].items()}


def _gated(res: dict[str, Any]) -> dict[str, Any]:
    """`te._gate_clusters` plus `testable` False for a contrast that could not be computed at all."""
    res = te._gate_clusters(res)
    res.setdefault("testable", False)
    return res


def gap_ci(gap: Mapping[str, Any], n_boot: int = te.N_BOOT, seed: int = te.SEED) -> dict[str, Any]:
    """Clustered bootstrap interval of the mean gap (one cluster = one unit), gated like every other contrast."""
    table = _gap_table(gap)
    zero = {c: {"calib_gap": 0.0} for c in table}
    return _gated(contrast(table, zero, "calib_gap", {c: c for c in table}, seed=seed, n_boot=n_boot))


def gap_contrast(
    a: Mapping[str, Any], b: Mapping[str, Any], n_boot: int = te.N_BOOT, seed: int = te.SEED
) -> dict[str, Any]:
    """mean(gap_a - gap_b) over the clusters both have: a clustered paired bootstrap (a is the treated rung/arm)."""
    ta, tb = _gap_table(a), _gap_table(b)
    shared = sorted(set(ta) & set(tb))
    return _gated(
        contrast(
            {c: ta[c] for c in shared}, {c: tb[c] for c in shared}, "calib_gap", {c: c for c in shared},
            seed=seed, n_boot=n_boot,
        )
    )  # fmt: skip


@dataclass(frozen=True)
class ConfigScores:
    """What the comparison needs of one artefact: its scores on the calibration jobs and on the standard gold jobs."""

    wrong_scores: Mapping[str, Mapping[str, Any]]
    gold_scores: Mapping[str, Mapping[str, Any]]


def build_calib_results(
    jobs: Sequence[CalibJob], gold_jobs: Sequence[Job], configs: Mapping[str, ConfigScores],
    pairs: Sequence[tuple[str, str]] = (), n_boot: int = te.N_BOOT, seed: int = te.SEED,
    plan: Mapping[str, Any] | None = None,
) -> dict[str, Any]:  # fmt: skip
    """The results dict of a calibration report (pure). `configs`: label -> scores. `pairs`: (baseline label, treated
    label); each treated - baseline contrast covers every family and the gap."""
    families_present = tuple(f for f in FAMILIES if any(j.family == f for j in jobs))
    per_config: dict[str, Any] = {}
    gaps: dict[str, Mapping[str, Any]] = {}
    for label, c in sorted(configs.items()):
        gap = calibration_gap(c.wrong_scores, jobs, c.gold_scores, gold_jobs)
        gaps[label] = gap
        per_config[label] = {
            "family_means": family_means(c.wrong_scores, jobs),
            "gap": gap,
            "gap_ci": gap_ci(gap, n_boot, seed),
        }
    comparisons = []
    slices = tuple(family_slice(f) for f in families_present)
    for base, treated in pairs:
        if base not in configs or treated not in configs:
            raise CalibError(f"pair ({base}, {treated}) names a config without scores")
        comparisons.append({
            "baseline": base, "treated": treated,
            "contrasts": te.contrasts_vs_baseline(
                configs[treated].wrong_scores, configs[base].wrong_scores, jobs, metrics=CALIB_METRICS, slices=slices,
                n_boot=n_boot, seed=seed,
            ),
            "gap_contrast": gap_contrast(gaps[treated], gaps[base], n_boot, seed),
        })  # fmt: skip
    return {
        "label": CALIB_LABEL,
        "n_jobs": len(jobs),
        "families": {f: sum(j.family == f for j in jobs) for f in families_present},
        "clusters": {f: len({j.cluster for j in jobs if j.family == f}) for f in families_present},
        "gap_definition": "refusal on wrong-retrieval jobs minus false refusal on the standard gold jobs, per cluster, "
        "then the mean over clusters; higher = better calibrated",
        "contrast_method": f"clustered paired bootstrap (cluster = gold passage), n_boot={n_boot}, seed {seed}; "
        f"delta = treated - baseline; verdicts only with >= {te.MIN_CLUSTERS} clusters",
        "n_contrasts_uncorrected": len(pairs) * (len(CALIB_METRICS) * len(slices) + 1),
        "prompt_set_sha256": (plan or {}).get("prompt_set_sha256"),
        "configs": per_config,
        "comparisons": comparisons,
    }


# ---------------------------------------------------------------- rendering


def _f(v: Any) -> str:
    return "n/a" if v is None else f"{v:.3f}"


def _ci(c: Mapping[str, Any]) -> str:
    if c.get("lower") is None:
        return "n/a"
    star = "*" if c.get("excludes_zero") and c.get("testable", True) else ""
    nt = "" if c.get("testable", True) else " n/t"
    return f"{c['mean_diff']:+.3f} [{c['lower']:+.3f}, {c['upper']:+.3f}]{star}{nt}"


def render_calib_tables(results: Mapping[str, Any]) -> str:
    """Markdown tables: refusal per family and the gap per config, then the paired contrasts (* = CI excludes 0,
    n/t = fewer than MIN_CLUSTERS clusters, no verdict)."""
    fam = [family_slice(f) for f in results["families"]]
    head = [
        "config",
        *(f"refusal {s.removeprefix('calib_')} (n)" for s in fam),
        "refusal, correct retrieval",
        "gap [CI]",
    ]
    lines = [f"Refusal calibration. {results['label']}", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for label, c in results["configs"].items():
        cells = [f"{_f(c['family_means'][s]['correct_refusal'])} ({c['family_means'][s]['n']})" for s in fam]
        g, ci = c["gap"], c["gap_ci"]
        lines.append(
            f"| {label} | {' | '.join(cells)} | {_f(g['refusal_correct_retrieval'])} | {_f(g['gap'])} "
            f"[{_f(ci.get('lower'))}, {_f(ci.get('upper'))}]{' n/t' if not ci.get('testable', True) else ''} |"
        )
    for comp in results["comparisons"]:
        lines += ["", f"{comp['treated']} minus {comp['baseline']}", "", "| metric | " + " | ".join(fam) + " | gap |"]
        lines.append("|" + "---|" * (len(fam) + 2))
        for m in CALIB_METRICS:
            cells = [_ci(comp["contrasts"][s][m]) for s in fam]
            lines.append(
                f"| {m} | {' | '.join(cells)} | {_ci(comp['gap_contrast']) if m == 'correct_refusal' else ''} |"
            )
    return "\n".join(lines) + "\n"
