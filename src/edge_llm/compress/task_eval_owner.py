"""Owner-set job family for the task eval (plan PLAN_owner-model-test-set.md, phase 3). Pure: no weights, GPU, network,
clock or file read at import (the set is loaded by `eval.owner_set.load_set`, injected here).

Two prompt families, each with its own prompt-set sha256:

  rag      (a) rag_answerable, (b) rag_refuse_offdomain / rag_refuse_ontopic. The app prompt (`rag.prompt.build_prompt`,
           byte for byte) on the contexts STORED in the set (no retrieval, no Greeklish rewrite: every model sees
           identical prompts). `--prompt-arm` (A1, `train.prompt_variants`) applies to this family only.
  general  (c) gen_short, gen_mc: the NO-context `general-v0` prompt (Qwen3 chatml, empty think block like the app).
           A non-app arm never touches these jobs; the arm run does not contain them (the report reuses the rung's
           app-run (c) entry).

Scoring per category (lexical presence, not correctness; desktop proxy, not a phone measurement):
  (a) the scorer-v2 columns of `task_eval.score_answer`, with key-fact ALTERNATIVE groups and the item's own
      `disclaimer_expected`; (b) `correct_refusal` / `answered_anyway` (slices split off-domain vs on-topic);
  (c1) group coverage, `all_facts`, Greek floor, `refused_without_context`, think-leak strip + count;
  (c2) MC letter parser (Latin and Greek letters), accuracy, unparseable rate, letter distribution.

Result entry layout (what a report reads): the run cache `runs/task_eval/<tag>-owner/results.json`, entry name
`<backend>|<rung.name>` (app) or `...|arm=<id>` (rag family only); `answers[job_id]`, job ids `<qid>|ctx` (rag) and
`<qid>|gen` (general). Messages and plans name qids and counts, never question, passage or answer text.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from edge_llm.compress import task_eval as te
from edge_llm.compress.task_eval import Job, TaskEvalError
from edge_llm.compress.task_eval_quality import fact_group_present, is_empty, key_fact_coverage_normalised
from edge_llm.eval.answer_metrics import fact_present, greek_script_ratio, is_not_found
from edge_llm.eval.owner_set import OwnerSet
from edge_llm.rag import guards
from edge_llm.rag.prompt import build_prompt
from edge_llm.train import prompt_variants as pv

RAG, GENERAL = "rag", "general"
APP_ARM = "app"
GENERAL_PROMPT_ID = "general-v0"
GENERAL_SYSTEM = "Είσαι χρήσιμος βοηθός. Απάντησε στα ελληνικά, σύντομα και σωστά."
GENERAL_MC_LINE = "Απάντησε μόνο με το γράμμα της σωστής επιλογής (A, B, C ή D)."
LETTERS = ("A", "B", "C", "D")
SIDE = "owner"
OWNER_LABEL = (
    "OWNER SET: private, agent-drafted INVENTED + owner-reviewed, not in git (manifest sha in the metadata); not a "
    "ledger test; selection on this set is optimistic; desktop proxy, not a phone measurement"
)
EST_MIN_PER_100 = (5, 6)  # minutes per 100 generations on the desktop GPU (the harness's standard-set figure)
RAG_CATEGORIES = ("rag_answerable", "rag_refuse_offdomain", "rag_refuse_ontopic")
GEN_CATEGORIES = ("gen_short", "gen_mc")

OWNER_METRICS = (  # numeric per-answer columns; each is defined on some categories only (undefined = None)
    "false_refusal", "correct_refusal", "answered_anyway", "key_fact_coverage", "key_fact_lexical", "all_facts",
    "greek_ratio", "greek_floor_ok", "degenerate", "context_dump", "citation_valid", "copy_any", "sentence_copy",
    "failed_excl_copy", "key_fact_noncopy", "disclaimer_present", "disclaimer_expected", "disclaimer_when_needed",
    "disclaimer_when_not_needed", "empty", "refused_without_context", "think_leak", "key_fact_in_answer",
    "mc_correct", "unparseable",
)  # fmt: skip


class OwnerEvalError(TaskEvalError):
    """The owner set, an arm or a job is not what the protocol requires."""


# ---------------------------------------------------------------- jobs


@dataclass(frozen=True)
class OwnerJob(Job):
    """A `Job` of the owner set. `key_groups` = alternative groups (the flat `key_facts` stays empty); slices are
    `own_<category>`, `own_<category>_<language>`, `own_<family>`, `own_all`: no standard slice counts it."""

    category: str = ""
    base_qid: str = ""
    family: str = RAG
    key_groups: tuple[tuple[str, ...], ...] = ()
    options: tuple[tuple[str, str], ...] = ()
    answer_letter: str = ""
    disclaimer_expected: bool = False

    @property
    def slices(self) -> tuple[str, ...]:
        return (f"own_{self.category}", f"own_{self.category}_{self.language}", f"own_{self.family}", "own_all")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_general_prompt(question: str, options: Sequence[tuple[str, str]] = ()) -> str:
    """The `general-v0` prompt: Qwen3 chatml, no context, no few-shot, the app's empty think block (non-thinking mode).
    With `options` (gen_mc) the system adds the letter-only line and the user turn lists `A) ...` one per line."""
    q = question.strip()
    if not q:
        raise ValueError("empty question")
    system = GENERAL_SYSTEM + (f" {GENERAL_MC_LINE}" if options else "")
    user = q + "".join(f"\n{letter}) {text.strip()}" for letter, text in options)
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def general_family_sha256() -> str:
    """Hash of the text of the `general-v0` family (system lines and the two prompt shapes)."""
    payload = {
        "id": GENERAL_PROMPT_ID, "system": GENERAL_SYSTEM, "mc_line": GENERAL_MC_LINE,
        "plain": build_general_prompt("{question}"),
        "mc": build_general_prompt("{question}", [(c, "{" + c + "}") for c in LETTERS]),
    }  # fmt: skip
    return sha256_text(json.dumps(payload, sort_keys=True, ensure_ascii=False))


def _cluster(item: Any) -> str:
    return item.gold_pid if item.category == "rag_answerable" and item.gold_pid else item.base_qid


def owner_jobs(oset: OwnerSet) -> list[OwnerJob]:
    """All jobs of a loaded set, in file order: one per item (rag family: `<qid>|ctx`, general: `<qid>|gen`)."""
    text = {p.pid: p.text for p in oset.passages}
    jobs: list[OwnerJob] = []
    for it in oset.items:
        rag = it.category in RAG_CATEGORIES
        if rag and any(i not in text for i in it.context_ids):
            raise OwnerEvalError(f"{it.qid}: a context id is not a passage of the set")
        context = tuple(text[i] for i in it.context_ids) if rag else ()
        prompt = build_prompt(it.question, context) if rag else build_general_prompt(it.question, it.options)
        gold = it.gold_pid if it.category == "rag_answerable" else ""
        jobs.append(OwnerJob(
            job_id=f"{it.qid}|{'ctx' if rag else 'gen'}", qid=it.qid, language=it.language,
            ctx_mode="ctx" if rag else "gen", answerable=it.category == "rag_answerable", question=it.question,
            context=context, context_ids=tuple(it.context_ids) if rag else (), gold_id=gold or None,
            gold_text=text[gold] if gold else None,
            gold_index=(it.context_ids.index(gold) + 1) if gold and gold in it.context_ids else None,
            cluster=_cluster(it), key_facts=(), prompt=prompt, prompt_sha256=sha256_text(prompt), side=SIDE,
            retrieval_query=it.question, category=it.category, base_qid=it.base_qid, family=RAG if rag else GENERAL,
            key_groups=tuple(tuple(g) for g in it.key_facts), options=tuple(it.options),
            answer_letter=it.answer_letter, disclaimer_expected=it.disclaimer_expected,
        ))  # fmt: skip
    return jobs


# ---------------------------------------------------------------- prompt arms (rag family only)


def apply_owner_arm(jobs: Sequence[OwnerJob], arm: pv.Arm, shots: Sequence[pv.Shot]) -> list[OwnerJob]:
    """The jobs with the arm's prompts on the rag family; the general (c) jobs are returned untouched."""
    rag = iter(pv.apply_arm([j for j in jobs if j.family == RAG], arm, shots))
    return [next(rag) if j.family == RAG else j for j in jobs]


def run_jobs_for_arm(jobs: Sequence[OwnerJob], arm_id: str) -> list[OwnerJob]:
    """What a run generates: every job under the app prompt; only the rag family under any other arm (the (c) answers
    of the rung come from its app-run entry)."""
    return list(jobs) if arm_id == APP_ARM else [j for j in jobs if j.family == RAG]


def arm_setup(
    jobs: Sequence[OwnerJob], arm_id: str, root: Path, require_review: bool = False
) -> tuple[list[OwnerJob], dict[str, Any] | None]:
    """(jobs of the run, arm info) for one arm. `app`: the jobs unchanged, info None. Any other arm: the rag jobs
    re-composed (example text from the old set's dev TRAIN side, `data/train/fewshot_examples.v0.jsonl`), the general
    jobs dropped from the run. Raises OwnerEvalError for a bad arm, bad examples or (with `require_review`) an
    abstractive example the owner has not reviewed."""
    if arm_id == APP_ARM:
        return list(jobs), None
    if arm_id not in pv.ARMS:
        raise OwnerEvalError(f"unknown prompt arm {arm_id!r}")
    from edge_llm.train import sft_data as sd

    rows = pv.load_rows(root)
    old = sd.load_old_dev(root)
    train = {p: t for p, t in old.passages.items() if old.passage_split[p] == "train"}
    try:
        pv.validate_rows(rows, train)
        arm = pv.ARMS[arm_id]
        shots = pv.shots_for(arm, rows, train)
    except pv.PromptVariantError as e:
        raise OwnerEvalError(f"prompt arm {arm_id}: {e}") from e
    open_review = pv.abstractive_review_open(rows) if "answer_abs" in arm.shots else []
    if require_review and open_review:
        raise OwnerEvalError(f"prompt arm {arm_id} uses abstractive examples the owner has not reviewed: {open_review}")
    run_jobs = run_jobs_for_arm(apply_owner_arm(jobs, arm, shots), arm_id)
    info = {
        "id": arm_id, "description": arm.description, "sha256": pv.arm_sha256(arm, shots),
        "n_examples": len(shots), "abstractive_review_open": open_review, "examples_file": pv.FEWSHOT_FILE,
        "applies_to": "rag family (a)/(b) only; (c) jobs are not part of the arm run",
        "identical_to_app_prompts": all(
            a.prompt == b.prompt for a, b in zip(run_jobs, [j for j in jobs if j.family == RAG], strict=True)
        ),
    }  # fmt: skip
    return run_jobs, info


# ---------------------------------------------------------------- plan


def family_prompt_set_sha256(jobs: Sequence[OwnerJob], family: str) -> str | None:
    shas = sorted(j.prompt_sha256 for j in jobs if j.family == family)
    return sha256_text("\n".join(shas)) if shas else None


def owner_plan_summary(
    oset: OwnerSet, jobs: Sequence[OwnerJob], arm_id: str = APP_ARM, arm_sha256: str | None = None
) -> dict[str, Any]:
    """Plan/metadata dict of the jobs one run generates: the keys the run cache needs (`prompt_set_sha256`,
    `split_id`, `data_snapshot_hash` = the set sha256, `n_jobs`), counts, a sha256 per prompt family and the arm."""
    count: dict[str, dict[str, int]] = {}
    for j in jobs:
        row = count.setdefault(j.category, {})
        row[j.language] = row.get(j.language, 0) + 1
    plan: dict[str, Any] = {
        "n_jobs": len(jobs),
        "job_family": "owner",
        "categories": {c: dict(sorted(v.items())) for c, v in sorted(count.items())},
        "families": {f: sum(j.family == f for j in jobs) for f in (RAG, GENERAL)},
        "clusters": {c: len({j.cluster for j in jobs if j.category == c}) for c in sorted(count)},
        "prompt_set_sha256": sha256_text("\n".join(sorted(j.prompt_sha256 for j in jobs))),
        "prompt_set_sha256_by_family": {f: family_prompt_set_sha256(jobs, f) for f in (RAG, GENERAL)},
        "general_prompt_id": GENERAL_PROMPT_ID,
        "general_prompt_sha256": general_family_sha256(),
        "split_id": f"owner-set-{oset.manifest.get('version', 'v0')}",
        "data_snapshot_hash": oset.manifest["set_sha256"],
        "set_status": oset.label,
        "label": OWNER_LABEL,
    }  # fmt: skip
    if arm_id != APP_ARM:
        plan["prompt_arm"], plan["prompt_arm_sha256"] = arm_id, arm_sha256
    return plan


def estimate_minutes(n_jobs: int) -> tuple[float, float]:
    """Unmeasured GPU estimate per rung (minutes): the standard set's 5-6 min per 100 generations, probably high
    for the short (c) prompts."""
    return (n_jobs * EST_MIN_PER_100[0] / 100, n_jobs * EST_MIN_PER_100[1] / 100)


# ---------------------------------------------------------------- think strip and MC letter parser

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.S | re.I)
_THINK_OPEN = re.compile(r"<think>.*\Z", re.S | re.I)
_THINK_CLOSE = re.compile(r"</think>", re.I)


def strip_think(answer: str) -> tuple[str, int]:
    """(answer without leaked reasoning, number of leaks). Counted: a closed `<think>..</think>` block, an unterminated
    `<think>` (everything after it is dropped) and a stray `</think>` (the prompt already opened and closed an empty
    block, so the text BEFORE it is leaked reasoning and is dropped)."""
    text, n = _THINK_BLOCK.subn("", answer)
    text, k = _THINK_OPEN.subn("", text)
    n += k
    parts = _THINK_CLOSE.split(text)
    if len(parts) > 1:
        n += len(parts) - 1
        text = parts[-1]
    return text.strip(), n


_LETTER_MAP = {"Α": "A", "Β": "B", "Γ": "C", "Δ": "D", "α": "A", "β": "B", "γ": "C", "δ": "D"}  # Greek A B G D
_UP, _ANY = "A-DΑΒΓΔ", "A-DΑΒΓΔa-dαβγδ"
_START = re.compile(rf"^[\s*_#>\"'«“(\[-]*([{_UP}])(?=\s*$|[)\].:,;!\-–—*»”\"'])")
_START_LOWER = re.compile(rf"^[\s*_#>\"'«“(\[-]*([{_ANY}])\)")
_CUE = re.compile(
    r"(?i:είναι|ειναι|απάντηση|απαντηση|επιλογή|επιλογη|answer|option|choice|letter|correct|is|einai|apantisi|epilogi|:)"
    r"[\s:*\"'«“(\[]{0,6}(?:(?i:η|ο|το|the|option|letter|επιλογή)[\s:]+)?"
    rf"[\s:*\"'«“(\[]{{0,3}}([{_UP}])(?!\w)"
)
_OPTION = re.compile(rf"(?<!\w)([{_UP}])\)")


def parse_mc_letter(answer: str) -> str | None:
    """The option letter (A-D) the answer chooses, or None (unparseable). Greek capital letters are read as the
    Latin letters they look like (Α, Β) or stand for (Γ = C, Δ = D). Order: the answer's first token; a cue phrase
    ("Η σωστή απάντηση είναι Γ", "The answer is C", "einai B"); the first `X)` option marker. An English article
    "A tractor" is not a letter (it must be followed by punctuation or the end). Several letters: the first one."""
    text, _ = strip_think(answer)
    for rx in (_START, _START_LOWER, _CUE, _OPTION):
        m = rx.search(text)
        if m:
            ch = m.group(1)
            return _LETTER_MAP.get(ch, ch.upper())
    return None


# ---------------------------------------------------------------- scoring


def _group_lexical(answer: str, groups: Sequence[Sequence[str]]) -> float:
    return sum(any(fact_present(a, answer) for a in g) for g in groups) / len(groups)


def _score_rag(job: OwnerJob, answer: str) -> dict[str, Any]:
    groups = job.key_groups
    if job.category == "rag_answerable" and not groups:
        raise OwnerEvalError(f"{job.qid}: an answerable item has no key facts")
    flat = dataclasses.replace(job, key_facts=tuple(g[0] for g in groups) if job.answerable else ())
    m = te.score_answer(flat, answer)
    m["answered_anyway"] = None if job.answerable else 1.0 - m["correct_refusal"]
    m["all_facts"] = None
    m["key_fact_in_answer"] = None
    if job.answerable:
        cov = key_fact_coverage_normalised(answer, groups)
        m["key_fact_coverage"], m["key_fact_lexical"] = cov, _group_lexical(answer, groups)
        m["all_facts"] = float(cov == 1.0)
        m["key_fact_noncopy"] = cov if not m["copy_echo"] else None
        expected = float(job.disclaimer_expected)
        m["disclaimer_expected"] = expected
        m["disclaimer_when_needed"] = m["disclaimer_present"] if expected else None
        m["disclaimer_when_not_needed"] = None if expected else m["disclaimer_present"]
    elif groups:  # on-topic refusal item: the unanswerable fact appearing in an answer is a fabrication signal
        m["key_fact_in_answer"] = float(any(fact_group_present(g, answer) for g in groups))
    m["think_leak"] = float(strip_think(answer)[1])
    return m


def _score_general(job: OwnerJob, answer: str) -> dict[str, Any]:
    text, leaks = strip_think(answer)
    m: dict[str, Any] = {
        "think_leak": float(leaks), "empty": float(is_empty(text)),
        "degenerate": float(guards.degenerate_repetition(text)),
        "refused_without_context": float(is_not_found(text)),
        "greek_ratio": None, "greek_floor_ok": None, "key_fact_coverage": None, "all_facts": None,
        "mc_correct": None, "unparseable": None, "letter": None,
    }  # fmt: skip
    if job.category == "gen_short":
        if not job.key_groups:
            raise OwnerEvalError(f"{job.qid}: a short-answer item has no key facts")
        ratio = greek_script_ratio(text)
        cov = key_fact_coverage_normalised(text, job.key_groups)
        m.update(greek_ratio=ratio, greek_floor_ok=float(ratio >= te.GREEK_FLOOR), key_fact_coverage=cov,
                 all_facts=float(cov == 1.0))  # fmt: skip
    else:
        letter = parse_mc_letter(text)
        m.update(letter=letter, unparseable=float(letter is None), mc_correct=float(letter == job.answer_letter))
    return m


def score_owner(job: OwnerJob, answer: str) -> dict[str, Any]:
    """Per-answer metrics of one owner job (category-dependent; undefined = None, never 0). `letter` (gen_mc) is the
    parsed option letter or None. Answers of (a)/(b) are scored as they are (like the standard set); only (c) strips a
    leaked think block first (`think_leak` is counted in both)."""
    return _score_rag(job, answer) if job.family == RAG else _score_general(job, answer)


def score_owner_all(jobs: Sequence[OwnerJob], answers: Mapping[str, str]) -> dict[str, dict[str, Any]]:
    """Score every job; a missing answer is an error (a partial config must not be compared)."""
    out: dict[str, dict[str, Any]] = {}
    for j in jobs:
        if j.job_id not in answers:
            raise OwnerEvalError(f"no answer for job {j.job_id}")
        out[j.job_id] = score_owner(j, answers[j.job_id])
    return out


# ---------------------------------------------------------------- summaries


def owner_slices(jobs: Sequence[OwnerJob]) -> list[str]:
    return sorted({s for j in jobs for s in j.slices})


def owner_means(scores: Mapping[str, Mapping[str, Any]], jobs: Sequence[OwnerJob]) -> dict[str, dict[str, Any]]:
    """Per slice: n and the mean of every metric over the jobs where it is defined (None when defined on none)."""
    out: dict[str, dict[str, Any]] = {}
    for name in owner_slices(jobs):
        ids = [j.job_id for j in jobs if name in j.slices and j.job_id in scores]
        row: dict[str, Any] = {"n": len(ids)}
        for m in OWNER_METRICS:
            vals = [scores[i][m] for i in ids if scores[i].get(m) is not None]
            row[m] = round(sum(vals) / len(vals), 4) if vals else None
            row[f"n_{m}"] = len(vals)
        out[name] = row
    return out


def letter_distribution(scores: Mapping[str, Mapping[str, Any]], jobs: Sequence[OwnerJob]) -> dict[str, Any]:
    """gen_mc letter bias: how often each letter (and `none` = unparseable) was chosen, against the gold letters."""
    mc = [j for j in jobs if j.category == "gen_mc" and j.job_id in scores]
    chosen = dict.fromkeys((*LETTERS, "none"), 0)
    gold = dict.fromkeys(LETTERS, 0)
    for j in mc:
        chosen[scores[j.job_id].get("letter") or "none"] += 1
        gold[j.answer_letter] = gold.get(j.answer_letter, 0) + 1
    return {"n": len(mc), "chosen": chosen, "gold": gold}


def owner_contrasts(
    scores: Mapping[str, Mapping[str, Any]], baseline: Mapping[str, Mapping[str, Any]], jobs: Sequence[OwnerJob],
    metrics: Sequence[str] = OWNER_METRICS, slices: Sequence[str] | None = None,
    n_boot: int = te.N_BOOT, seed: int = te.SEED,
) -> dict[str, dict[str, Any]]:  # fmt: skip
    """Paired cluster-bootstrap contrasts vs a baseline rung (`task_eval.contrasts_vs_baseline`: same gates)."""
    return te.contrasts_vs_baseline(
        scores, baseline, jobs, metrics=metrics, slices=slices or owner_slices(jobs), n_boot=n_boot, seed=seed
    )
