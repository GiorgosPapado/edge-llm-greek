"""Task-level eval core for the quantisation ladder (phase C4b). Pure: no weights, GPU, network, clock or subprocess.

What it does, on the INVENTED set `data/eval/synthetic_retrieval_v1` (split `inv-v1-seed0-dev0.6`):
  1. load the set and its split, and refuse when the files no longer hash to the value in LEDGER.json;
  2. build the generation jobs (gold-passage context, BM25 top-4 context, out-of-corpus top-4) with the app prompt
     (`rag.prompt.build_prompt`, byte for byte);
  3. score answers (`refusal_metrics.answer_metrics`, key-fact coverage with number normalisation, and the
     answer-quality flags of `task_eval_quality`; "lexical presence, not correctness");
  4. paired, clustered bootstrap contrasts of each rung against that model's own Q8_0 (`refusal_metrics.contrast`),
     with the verdict suppressed ("not testable") for slices of fewer than MIN_CLUSTERS clusters;
  5. the ladder-floor check and the CPU/GPU backend parity summary. The freeze rule (open question Q7 of
     PLAN_c4-c5-a1-a6-execution.md) lives in `task_eval_freeze`.

Generation is injected (`Generator`): the llama.cpp client is phase C4a and is not imported here.
The test side is reachable only through `test_jobs()`; the dev path never calls it. Dev numbers are optimistic.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from edge_llm.compress.task_eval_quality import key_fact_coverage_normalised, quality_flags
from edge_llm.eval.answer_metrics import key_fact_coverage
from edge_llm.eval.refusal_metrics import answer_metrics, contrast
from edge_llm.rag.bm25 import BM25Index
from edge_llm.rag.prompt import build_prompt
from edge_llm.text import greeklish
from edge_llm.train.sft_data import needs_disclaimer

SPLIT_ID = "inv-v1-seed0-dev0.6"
LANGUAGES = ("el", "el_informal", "en", "greeklish")
TOP_K = 4
N_BOOT = 2000
SEED = 0
GREEK_FLOOR = 0.9  # an answer below this Greek-script ratio counts as off-script
FLOOR_OFFSCRIPT_MAX = 0.05  # floor fails when more than this share of answers is off-script ...
FLOOR_DEGENERATE_MAX = 0.10  # ... or more than this share is degenerate
MIN_CLUSTERS = 8  # a CI verdict needs at least this many clusters; fewer: "not testable", never a verdict
BASELINE_QUANT = "Q8_0"
IMATRIX_B = "greek"  # config B candidate: Q4_K_M + imatrix variant "greek"
NO_IMATRIX = "none"
SNAPSHOT_FILES = (  # the file set hashed by tools/make_eval_set_v1.py::snapshot_hash (sorted by name)
    "key_facts.jsonl",
    "out_of_corpus/questions.jsonl",
    "passages.jsonl",
    "questions.jsonl",
    "questions_el_informal.jsonl",
    "questions_en.jsonl",
    "questions_greeklish.jsonl",
    "split.json",
)
QUESTION_FILES = ("questions.jsonl", "questions_el_informal.jsonl", "questions_en.jsonl", "questions_greeklish.jsonl")
OOC_FILE = "out_of_corpus/questions.jsonl"
KEY_FACT_LABEL = (
    "key-fact coverage = lexical presence after number/unit/accent normalisation, not correctness "
    "(the plain lexical score is reported beside it)"
)
DEV_LABEL = "dev split only, optimistic; INVENTED corpus; desktop proxy, not a phone measurement"
CONTRAST_METRICS = (
    "false_refusal",
    "correct_refusal",
    "key_fact_coverage",  # normalised (numbers, units, accents); the primary one
    "greek_ratio",
    "degenerate",
    "context_dump",
    "citation_valid",
    "key_fact_lexical",  # the old lexical score, kept as a second column
    "false_refusal_valid",  # false refusal over VALID answers only (non-empty, non-degenerate, non-echo)
    "empty",
    "echo",
    "failed",
)
SUMMARY_ONLY_METRICS = ("refused_strict", "disclaimer_only", "prompt_echo", "copy_echo", "valid")  # means, no contrast
# Scorer version 2 columns. Additive: they never change a column above, so old results keep their values.
EXTRA_METRICS = (
    "sentence_copy",
    "disclaimer_present",
    "copy_any",
    "failed_excl_copy",
    "key_fact_noncopy",  # key-fact over answers that are not passage copies (copy_echo = 0)
    "disclaimer_expected",  # answerable jobs: sft_data.needs_disclaimer(question + gold passage) (stem/dose heuristic)
    "disclaimer_when_needed",  # disclaimer_present where expected
    "disclaimer_when_not_needed",  # disclaimer_present where not expected (over-use)
)
EXTRA_CONTRAST_SLICES = ("answerable", "all")
CONDITIONAL_METRICS = (
    "false_refusal_valid",
    "key_fact_noncopy",
    "disclaimer_when_needed",
    "disclaimer_when_not_needed",
)
MIN_DENOM_RATIO = 0.5  # reporting gate: min(n_a, n_b) / max(n_a, n_b) below this ...
MIN_PAIRED = 20  # ... or fewer paired answers than this: the conditional contrast is "not comparable"
SLICES = ("answerable", "answerable_gold", "answerable_top4", "ooc_top4", "all")
LANG_SLICES = tuple(f"lang_{lang}" for lang in LANGUAGES)  # means only; lang_en = the English-question cut


class TaskEvalError(RuntimeError):
    """The data, the split or a pre-condition of the eval is not what the protocol requires."""


class Generator(Protocol):
    """What the core needs from a generation backend (C4a implements it): greedy answer text for one prompt."""

    def generate(self, prompt: str) -> str: ...


@dataclass(frozen=True)
class Question:
    qid: str
    text: str
    language: str
    answerable: bool
    gold_id: str | None  # None for out-of-corpus
    cluster: str  # gold passage id (answerable) or topic_group (out-of-corpus)
    key_facts: tuple[str, ...]
    side: str  # "dev" | "test"


@dataclass(frozen=True)
class EvalSet:
    passage_ids: tuple[str, ...]
    passage_text: Mapping[str, str]
    passage_side: Mapping[str, str]
    questions: tuple[Question, ...]
    split_id: str
    snapshot_hash: str


@dataclass(frozen=True)
class Job:
    job_id: str  # f"{qid}|{ctx_mode}"
    qid: str
    language: str
    ctx_mode: str  # "gold" | "top4"
    answerable: bool
    question: str
    context: tuple[str, ...]
    context_ids: tuple[str, ...]
    gold_id: str | None
    gold_text: str | None
    gold_index: int | None  # 1-based position of the gold passage in the context, None when absent
    cluster: str
    key_facts: tuple[str, ...]
    prompt: str
    prompt_sha256: str
    side: str
    # Retrieval-only query rewrite (the prompt above always carries the ORIGINAL question). `retrieval_query` is what
    # BM25 saw; `baseline_context_ids` is the top-4 of the unrewritten question (None when no rewrite was applied).
    retrieval_query: str = ""
    query_rewritten: bool = False
    baseline_context_ids: tuple[str, ...] | None = None

    @property
    def slices(self) -> tuple[str, ...]:
        if not self.answerable:
            return ("ooc_top4", "all")
        return ("answerable", f"answerable_{self.ctx_mode}", "all")


@dataclass(frozen=True, order=True)
class ConfigKey:
    """One evaluated artefact: model, quant, imatrix variant ("none" for none), source ("own" = our ladder)."""

    model: str
    quant: str
    imatrix_id: str = NO_IMATRIX
    source: str = "own"

    @property
    def label(self) -> str:
        suffix = "" if self.imatrix_id == NO_IMATRIX else f"+imat-{self.imatrix_id}"
        return f"{self.model}/{self.quant}{suffix}" + ("" if self.source == "own" else f"@{self.source}")


Scores = Mapping[str, Mapping[str, Any]]  # job_id -> metrics dict


# ---------------------------------------------------------------- loading


def snapshot_hash(directory: Path) -> str:
    """SHA-256 over the committed set files (name + NUL + bytes), sorted by name; same algorithm as
    tools/make_eval_set_v1.py::snapshot_hash (a unit test pins the two together)."""
    h = hashlib.sha256()
    for name in sorted(SNAPSHOT_FILES):
        h.update(name.encode() + b"\0" + (directory / name).read_bytes())
    return h.hexdigest()


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def verify_snapshot(directory: Path) -> str:
    """Return the snapshot hash; raise TaskEvalError when LEDGER.json is missing or records another hash."""
    ledger = directory / "LEDGER.json"
    if not ledger.is_file():
        raise TaskEvalError(f"{ledger} is missing: the data snapshot cannot be verified")
    recorded = json.loads(ledger.read_text(encoding="utf-8")).get("data_snapshot_hash")
    actual = snapshot_hash(directory)
    if actual != recorded:
        raise TaskEvalError(f"data snapshot hash {actual} differs from LEDGER.json {recorded}: the set changed")
    return actual


def _question(row: dict[str, Any], gold_split: Mapping[str, str], side_of: Mapping[str, str], facts: dict) -> Question:
    qid = row["qid"]
    if qid not in side_of:
        raise TaskEvalError(f"qid {qid} is not in split.json")
    answerable = row.get("answerable", True)
    gold = row["gold"][0] if answerable else None
    if gold is not None and gold_split[gold] != side_of[qid]:
        raise TaskEvalError(
            f"{qid}: question side {side_of[qid]} differs from its gold passage side {gold_split[gold]}"
        )
    if answerable and not facts.get(qid):
        raise TaskEvalError(f"{qid}: no key facts")
    return Question(
        qid=qid,
        text=row["question"],
        language=row["language"],
        answerable=bool(answerable),
        gold_id=gold,
        cluster=gold if gold is not None else row["topic_group"],
        key_facts=tuple(facts.get(qid, ())),
        side=side_of[qid],
    )


def load_eval_set(directory: Path, *, verify: bool = True) -> EvalSet:
    """Load passages, the four answerable question files, the out-of-corpus file, key facts and `split.json`.

    `verify=True` (the default) checks the snapshot hash against LEDGER.json first. Nothing is read at import."""
    digest = verify_snapshot(directory) if verify else snapshot_hash(directory)
    split = json.loads((directory / "split.json").read_text(encoding="utf-8"))
    if split["split_id"] != SPLIT_ID:
        raise TaskEvalError(f"split_id {split['split_id']!r} is not {SPLIT_ID!r}")
    passages = _jsonl(directory / "passages.jsonl")
    facts = {r["qid"]: r["key_facts"] for r in _jsonl(directory / "key_facts.jsonl")}
    rows = [r for name in QUESTION_FILES for r in _jsonl(directory / name)] + _jsonl(directory / OOC_FILE)
    questions = tuple(
        sorted((_question(r, split["passages"], split["qids"], facts) for r in rows), key=lambda q: q.qid)
    )
    if {q.qid for q in questions} != set(split["qids"]):
        raise TaskEvalError("split.json and the question files list different qids")
    return EvalSet(
        passage_ids=tuple(p["id"] for p in passages),
        passage_text={p["id"]: p["text"] for p in passages},
        passage_side=dict(split["passages"]),
        questions=questions,
        split_id=split["split_id"],
        snapshot_hash=digest,
    )


# ---------------------------------------------------------------- jobs


def build_retriever(ev: EvalSet, query_fn: Callable[[str], str] | None = None) -> Callable[[str], list[int]]:
    """BM25 over all passages of the set (whole-corpus retrieval, like the app); returns up to TOP_K passage indices.

    Deterministic (ties go to the lower index). `query_fn` optionally rewrites the question first (default: none).
    A Greeklish question shares no token with Greek passages, so without a rewrite it retrieves nothing."""
    index = BM25Index.build([ev.passage_text[p] for p in ev.passage_ids])

    def retrieve(question: str) -> list[int]:
        return [i for i, _ in index.top_k(query_fn(question) if query_fn else question, TOP_K)]

    return retrieve


def greeklish_query_fn(ev: EvalSet) -> Callable[[str], str]:
    """Retrieval-only query rewrite for the C4c step: a question detected as Greeklish is converted to Greek script
    with `text.greeklish` (vocabulary = the passages' own Greek words); Greek and English questions are returned
    unchanged (the same string object). The prompt never sees the rewrite. English still has no BM25 overlap."""
    vocab = greeklish.Vocabulary.from_texts(ev.passage_text[p] for p in ev.passage_ids)

    def rewrite(question: str) -> str:
        result = greeklish.process(question, vocab)
        return result.converted_text if result.detection.language == "greeklish" else question

    return rewrite


def _job(
    ev: EvalSet,
    q: Question,
    mode: str,
    ids: Sequence[str],
    retrieval_query: str = "",
    baseline_ids: Sequence[str] | None = None,
) -> Job:
    context = tuple(ev.passage_text[i] for i in ids)
    prompt = build_prompt(q.text, context)
    gold_text = ev.passage_text[q.gold_id] if q.gold_id else None
    return Job(
        job_id=f"{q.qid}|{mode}",
        qid=q.qid,
        language=q.language,
        ctx_mode=mode,
        answerable=q.answerable,
        question=q.text,
        context=context,
        context_ids=tuple(ids),
        gold_id=q.gold_id,
        gold_text=gold_text,
        gold_index=(ids.index(q.gold_id) + 1) if q.gold_id in ids else None,
        cluster=q.cluster,
        key_facts=q.key_facts,
        prompt=prompt,
        prompt_sha256=hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        side=q.side,
        retrieval_query=retrieval_query or q.text,
        query_rewritten=bool(retrieval_query) and retrieval_query != q.text,
        baseline_context_ids=tuple(baseline_ids) if baseline_ids is not None else None,
    )


def _jobs(ev: EvalSet, side: str, query_fn: Callable[[str], str] | None) -> list[Job]:
    retrieve = build_retriever(ev, query_fn)
    plain = build_retriever(ev) if query_fn else None
    jobs: list[Job] = []
    for q in ev.questions:
        if q.side != side:
            continue
        query = query_fn(q.text) if query_fn else q.text
        top = [ev.passage_ids[i] for i in retrieve(q.text)]
        base = [ev.passage_ids[i] for i in plain(q.text)] if plain and query != q.text else None
        if q.answerable and q.gold_id is not None:
            jobs.append(_job(ev, q, "gold", [q.gold_id], query))
        jobs.append(_job(ev, q, "top4", top, query, base))
    return jobs


def dev_jobs(ev: EvalSet, query_fn: Callable[[str], str] | None = None) -> list[Job]:
    """Dev jobs: answerable x {gold, top4} + out-of-corpus x {top4} (100 on set v1). Never contains a test qid."""
    jobs = _jobs(ev, "dev", query_fn)
    test_qids = {q.qid for q in ev.questions if q.side == "test"}
    leaked = sorted({j.qid for j in jobs} & test_qids)
    if leaked or any(j.side != "dev" for j in jobs):
        raise TaskEvalError(f"test qids in dev jobs: {leaked}")
    return jobs


def test_jobs(ev: EvalSet, query_fn: Callable[[str], str] | None = None) -> list[Job]:
    """Test-side jobs. Only the ledger-gated test run (T1) may call this; the dev path never does."""
    return _jobs(ev, "test", query_fn)


test_jobs.__test__ = False  # type: ignore[attr-defined]  # not a pytest test (name starts with "test_")


def plan_summary(ev: EvalSet, jobs: Sequence[Job]) -> dict[str, Any]:
    """Counts and hashes for the plan/metadata: slices, retrieval recall per language, test passages used as
    distractors in dev prompts (leaks no label; recorded), and one hash over all prompts (the ledger `prompt_hash`)."""
    answerable_top4 = [j for j in jobs if j.answerable and j.ctx_mode == "top4"]
    recall: dict[str, dict[str, int]] = {}
    for j in answerable_top4:
        r = recall.setdefault(j.language, {"n": 0, "gold_in_top4": 0})
        r["n"] += 1
        r["gold_in_top4"] += j.gold_index is not None
    dev = bool(jobs) and all(j.side == "dev" for j in jobs)
    by_script: dict[str, dict[str, Any]] = {}
    for j in (j for j in jobs if j.ctx_mode == "top4"):
        base = j.context_ids if j.baseline_context_ids is None else j.baseline_context_ids
        row = by_script.setdefault(
            j.language,
            {
                "n_answerable": 0,
                "n_top4": 0,
                "without_rewrite": {"gold_in_top4": 0, "empty_top4_contexts": 0},
                "with_rewrite": {"gold_in_top4": 0, "empty_top4_contexts": 0},
                "queries_rewritten": 0,
            },
        )
        row["n_top4"] += 1
        row["queries_rewritten"] += j.query_rewritten
        row["without_rewrite"]["empty_top4_contexts"] += not base
        row["with_rewrite"]["empty_top4_contexts"] += not j.context
        if j.answerable:
            row["n_answerable"] += 1
            row["without_rewrite"]["gold_in_top4"] += j.gold_id in base
            row["with_rewrite"]["gold_in_top4"] += j.gold_index is not None
    return {
        "n_jobs": len(jobs),
        "retrieval_by_script": dict(sorted(by_script.items())),
        "queries_rewritten": sum(j.query_rewritten for j in jobs),
        "slices": {s: sum(s in j.slices for j in jobs) for s in SLICES},
        "retrieval_recall_at_4": dict(sorted(recall.items())),
        "empty_top4_contexts": sum(j.ctx_mode == "top4" and not j.context for j in jobs),
        "dev_prompts_with_test_passage_distractor": (
            sum(any(ev.passage_side[i] == "test" for i in j.context_ids) for j in jobs) if dev else None
        ),
        "prompt_set_sha256": hashlib.sha256("\n".join(sorted(j.prompt_sha256 for j in jobs)).encode()).hexdigest(),
        "split_id": ev.split_id,
        "data_snapshot_hash": ev.snapshot_hash,
    }


# ---------------------------------------------------------------- generation (injected)


def run_jobs(
    jobs: Iterable[Job], generator: Generator, done: Mapping[str, str] | None = None
) -> Iterator[tuple[Job, str]]:
    """Yield (job, answer); a job whose id is in `done` (a resumed cache) is not generated again."""
    cache = done or {}
    for job in jobs:
        yield job, (cache[job.job_id] if job.job_id in cache else generator.generate(job.prompt))


# ---------------------------------------------------------------- scoring


def score_answer(job: Job, answer: str) -> dict[str, Any]:
    """Per-answer metrics. `false_refusal` is defined on answerable jobs, `correct_refusal` on out-of-corpus ones
    (both = the broad refusal marker); `key_fact_coverage` (normalised) and `key_fact_lexical` (the old score) only on
    answerable jobs; `false_refusal_valid` only on answerable jobs whose answer is valid (see
    `task_eval_quality.quality_flags`). Undefined = None, never 0."""
    m = answer_metrics(answer, job.context, job.gold_text, job.gold_index)
    m.update(quality_flags(answer, job.context, m["degenerate"]))
    refused = m["refused_broad"]
    m["false_refusal"] = refused if job.answerable else None
    m["correct_refusal"] = None if job.answerable else refused
    m["false_refusal_valid"] = refused if job.answerable and m["valid"] else None
    m["key_fact_coverage"] = key_fact_coverage_normalised(answer, job.key_facts) if job.answerable else None
    m["key_fact_lexical"] = key_fact_coverage(answer, job.key_facts) if job.answerable else None
    m["gold_in_context"] = float(job.gold_index is not None) if job.answerable else None
    # scorer version 2 (additive)
    present = m["disclaimer_present"]
    expected = needs_disclaimer(f"{job.question} {job.gold_text or ''}") if job.answerable else None
    m["disclaimer_expected"] = None if expected is None else float(expected)
    m["disclaimer_when_needed"] = present if expected else None
    m["disclaimer_when_not_needed"] = present if expected is False else None
    m["key_fact_noncopy"] = m["key_fact_coverage"] if job.answerable and not m["copy_echo"] else None
    return m


def score_all(jobs: Iterable[Job], answers: Mapping[str, str]) -> dict[str, dict[str, Any]]:
    """Score every job; a missing answer is an error (a partial config must not be compared)."""
    out: dict[str, dict[str, Any]] = {}
    for j in jobs:
        if j.job_id not in answers:
            raise TaskEvalError(f"no answer for job {j.job_id}")
        out[j.job_id] = score_answer(j, answers[j.job_id])
    return out


def _ids_in(jobs: Sequence[Job], name: str) -> list[str]:
    return [j.job_id for j in jobs if name in j.slices]


def summarise(scores: Scores, jobs: Sequence[Job]) -> dict[str, dict[str, Any]]:
    """Per slice: n, `n_valid` (valid answers) and the mean of each metric over the jobs where it is defined (point
    estimates). A metric defined on no job is None: an empty rung never shows a clean zero. Conditional metrics
    also report `n_<metric>`, the number of answers they are defined on. The `lang_*` slices (all jobs of one question
    script) are means only."""
    out: dict[str, dict[str, Any]] = {}
    by_lang = {f"lang_{lang}": [j.job_id for j in jobs if j.language == lang] for lang in LANGUAGES}
    for name in (*SLICES, *LANG_SLICES):
        ids = [i for i in (by_lang[name] if name in by_lang else _ids_in(jobs, name)) if i in scores]
        row: dict[str, Any] = {"n": len(ids), "n_valid": int(sum(scores[i].get("valid") or 0 for i in ids))}
        for metric in (*CONTRAST_METRICS, *SUMMARY_ONLY_METRICS, *EXTRA_METRICS):
            vals = [scores[i][metric] for i in ids if scores[i].get(metric) is not None]
            row[metric] = round(sum(vals) / len(vals), 4) if vals else None
            if metric in CONDITIONAL_METRICS:
                row[f"n_{metric}"] = len(vals)
        out[name] = row
    return out


def _gate_clusters(res: dict[str, Any]) -> dict[str, Any]:
    """Suppress the CI verdict of a contrast computed from fewer than MIN_CLUSTERS clusters: `testable` False,
    `excludes_zero` None and the verdict says "not testable" (the interval itself stays, as description only)."""
    n_clusters = res.get("n_clusters")
    if n_clusters is None:
        return res
    res = dict(res, testable=n_clusters >= MIN_CLUSTERS)
    if not res["testable"]:
        res["excludes_zero"] = None
        res["verdict"] = f"not testable ({n_clusters} clusters < {MIN_CLUSTERS})"
    return res


# ---------------------------------------------------------------- contrasts and floor


def contrasts_vs_baseline(
    scores: Scores,
    baseline: Scores,
    jobs: Sequence[Job],
    metrics: Sequence[str] = CONTRAST_METRICS,
    slices: Sequence[str] = SLICES,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict[str, dict[str, Any]]:
    """`refusal_metrics.contrast(rung, baseline)` for each slice and metric, paired on job ids and clustered by
    gold passage / topic group. mean_diff = rung - baseline; a direction is stated only when the CI excludes 0 AND the
    contrast has at least MIN_CLUSTERS clusters (otherwise `testable` is False and the verdict is "not testable")."""
    clusters = {j.job_id: j.cluster for j in jobs}
    out: dict[str, dict[str, Any]] = {}
    for name in slices:
        ids = set(_ids_in(jobs, name))
        a = {i: v for i, v in scores.items() if i in ids}
        b = {i: v for i, v in baseline.items() if i in ids}
        out[name] = {
            m: _flag_denominators(_gate_clusters(contrast(a, b, m, clusters, seed=seed, n_boot=n_boot)), a, b, m)
            for m in metrics
        }
    return out


def _flag_denominators(res: dict[str, Any], a: Scores, b: Scores, metric: str) -> dict[str, Any]:
    """Reporting-only flag for a conditional metric (defined on a subset of answers): add `n_a`, `n_b` (answers it is
    defined on, per side), `comparable` and `report_verdict`. The contrast and its `verdict` / `excludes_zero` /
    `testable` are NOT changed (freeze rule v2 reads them); only the report shows "not comparable" when the two
    denominators differ by more than 2x (min/max < MIN_DENOM_RATIO) or fewer than MIN_PAIRED answers are paired."""
    if metric not in CONDITIONAL_METRICS:
        return res
    n_a = sum(m.get(metric) is not None for m in a.values())
    n_b = sum(m.get(metric) is not None for m in b.values())
    paired = int(res.get("n", 0))
    ratio = min(n_a, n_b) / max(n_a, n_b) if max(n_a, n_b) else 0.0
    comparable = ratio >= MIN_DENOM_RATIO and paired >= MIN_PAIRED
    note = f"not comparable (denominators {n_a} vs {n_b}, {paired} paired)"
    return {
        **res,
        "n_a": n_a,
        "n_b": n_b,
        "comparable": comparable,
        "report_verdict": res["verdict"] if comparable else note,
    }


def ladder_floor(scores: Scores) -> dict[str, Any]:
    """Floor check over all answers of one config: fails when the Greek-script ratio is below 0.9 on more than 5% of
    answers, or more than 10% of answers are degenerate."""
    n = len(scores)
    if n == 0:
        raise TaskEvalError("ladder floor of an empty score table")
    off = sum(m["greek_ratio"] < GREEK_FLOOR for m in scores.values()) / n
    deg = sum(bool(m["degenerate"]) for m in scores.values()) / n
    return {
        "n": n,
        "offscript_share": round(off, 4),
        "degenerate_share": round(deg, 4),
        "passed": off <= FLOOR_OFFSCRIPT_MAX and deg <= FLOOR_DEGENERATE_MAX,
    }


# ---------------------------------------------------------------- backend parity


def parity_summary(
    answers_a: Mapping[str, str], answers_b: Mapping[str, str], scores_a: Scores, scores_b: Scores
) -> dict[str, Any]:
    """Same config on two backends (e.g. CUDA vs CPU build): share of byte-identical answers over the shared job ids,
    and the mean metric deltas (b - a) over those jobs where the metric is defined in both."""
    ids = sorted(set(answers_a) & set(answers_b) & set(scores_a) & set(scores_b))
    if not ids:
        raise TaskEvalError("parity needs at least one shared job")
    deltas: dict[str, float | None] = {}
    for metric in CONTRAST_METRICS:
        pairs = [
            (scores_a[i][metric], scores_b[i][metric])
            for i in ids
            if scores_a[i].get(metric) is not None and scores_b[i].get(metric) is not None
        ]
        deltas[metric] = round(sum(y - x for x, y in pairs) / len(pairs), 4) if pairs else None
    identical = sum(answers_a[i] == answers_b[i] for i in ids)
    return {
        "n": len(ids),
        "byte_identical": identical,
        "byte_identical_share": round(identical / len(ids), 4),
        "metric_deltas_b_minus_a": deltas,
    }
