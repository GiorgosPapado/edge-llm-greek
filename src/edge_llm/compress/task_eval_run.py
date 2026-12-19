"""Dev-side driver logic for the ladder task eval (phase C4c): rungs, resumable cache, run, report. No import-time work.

`tools/task_eval.py` is the thin CLI around this module. Everything here is testable with fakes: the generation
backend is injected (a `GenerationBackend` from `llama_server`), the clock and the file system are the only effects.
The test side (T1) lives in `task_eval_test_side.py`; this module never calls `task_eval.test_jobs`.

Resume cache: `runs/task_eval/<tag>/results.json`, one entry per (backend, artefact). An entry is reused only when
its key matches: artefact SHA-256, manifest model, llama.cpp commit and binary SHA-256, code version (git sha with a
`-dirty` flag), device, ngl, threads, ctx, decoding, the prompt-set hash, split, data snapshot and query-rewrite id.
Answers are saved every few jobs, so an interrupted configuration resumes inside itself.
Desktop proxy, not a phone measurement. Dev split only: optimistic.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from edge_llm.common.report import write_results
from edge_llm.compress import task_eval as te
from edge_llm.compress import task_eval_freeze as freeze
from edge_llm.compress.task_eval import ConfigKey, Job, TaskEvalError
from edge_llm.compress.task_eval_quality import SCORER_VERSION
from edge_llm.compress.task_eval_render import DEV_TAG, IMATRIX_NOTE, disclosures
from edge_llm.compress.toolchain import redact_record

# Version 2: entries carry per-job stop types and prompt-token sums, and were generated with n_predict 384 (it is in
# the cache key). Version-1 files (n_predict 160) are read as an EMPTY cache: they cannot be resumed or reported.
CACHE_VERSION = 2
QUERY_FN_ID = "greeklish-rewrite-v1 (text.greeklish, vocabulary = passage words; retrieval only, prompt unchanged)"
SAVE_EVERY = 20
CONFIG_TIMEOUT_S = 3600.0  # wall-clock cap per configuration (100 generations take minutes; this is a safety net)
UPSTREAM_SOURCE = "app-upstream"
PROVENANCE_KEYS = (
    "code_version", "binary_sha256", "ggml_dll_sha256", "machine", "device", "ngl", "threads", "build_dir",
)  # fmt: skip
STOP_TYPES = ("limit", "eos", "other", "unknown")  # "unknown": the llama-completion fallback does not report it


class TaskEvalRunError(TaskEvalError):
    """A run, cache or report pre-condition failed."""


# ---------------------------------------------------------------- rungs


@dataclass(frozen=True)
class Rung:
    """One artefact to evaluate: its ConfigKey, file and provenance (manifest or upstream pin)."""

    key: ConfigKey
    name: str
    path: Path
    sha256: str
    size_bytes: int
    llamacpp_commit: str
    llamacpp_tag: str
    base_hf_repo: str
    base_revision: str

    @property
    def is_reference(self) -> bool:
        return self.key.quant == "BF16"

    def info(self) -> dict[str, Any]:
        k = self.key
        return {
            "label": k.label, "model": k.model, "quant": k.quant, "imatrix_id": k.imatrix_id, "source": k.source,
            "name": self.name, "sha256": self.sha256, "size_bytes": self.size_bytes,
            "base_hf_repo": self.base_hf_repo, "base_revision": self.base_revision,
            "llamacpp_commit": self.llamacpp_commit, "llamacpp_tag": self.llamacpp_tag,
        }  # fmt: skip


def rungs_from_manifest(man: Any, directory: Path) -> list[Rung]:
    """Every artefact of a `ladder.Manifest` (BF16 reference included), files resolved next to the manifest."""
    return [
        Rung(
            key=ConfigKey(man.model_id, a.quant, a.imatrix_id),
            name=a.name,
            path=Path(directory) / a.name,
            sha256=a.sha256,
            size_bytes=a.size_bytes,
            llamacpp_commit=man.llamacpp_commit,
            llamacpp_tag=man.llamacpp_tag,
            base_hf_repo=man.base_hf_repo,
            base_revision=man.base_revision,
        )
        for a in man.artefacts
    ]


def rungs_from_app_models(
    entries: Sequence[Mapping[str, Any]], directory: Path | None, sha_of: Callable[[Path], str]
) -> tuple[list[Rung], list[str]]:
    """Upstream app Q4_K_M rows (`app_models.yaml` pins). A row is used only when its file is in `directory` with the
    pinned size and SHA-256; the others are returned as reasons (not available), never downloaded here."""
    rungs: list[Rung] = []
    unavailable: list[str] = []
    for e in entries:
        model_id = str(e["model"]).lower()
        if e.get("quant") != "Q4_K_M" or not model_id.startswith("qwen3-") or model_id.endswith(("4b", "8b")):
            continue  # the ladders cover Qwen3-0.6B and 1.7B only
        path = None if directory is None else Path(directory) / e["file"]
        if path is None or not path.is_file():
            unavailable.append(f"{e['file']}: not found (needs --upstream-dir with the file at the pinned revision)")
        elif path.stat().st_size != e["size"] or sha_of(path) != e["sha256"]:
            unavailable.append(f"{e['file']}: size or SHA-256 differs from the app_models.yaml pin")
        else:
            rungs.append(
                Rung(ConfigKey(model_id, "Q4_K_M", te.NO_IMATRIX, UPSTREAM_SOURCE), path.name, path, e["sha256"],
                     int(e["size"]), "", "", str(e["repo"]), str(e["revision"]))
            )  # fmt: skip
    return rungs, unavailable


def verify_rung_file(rung: Rung, sha_of: Callable[[Path], str], full: bool = True) -> None:
    """Size always, SHA-256 when `full`; TaskEvalRunError when the file is not the manifest's artefact."""
    if not rung.path.is_file():
        raise TaskEvalRunError(f"{rung.name}: not on disk at {rung.path}")
    if rung.path.stat().st_size != rung.size_bytes or (full and sha_of(rung.path) != rung.sha256):
        raise TaskEvalRunError(f"{rung.name} differs from its manifest/pin (size or SHA-256): refusing to evaluate")


# ---------------------------------------------------------------- cache


def backend_label(build_dir: Path, ngl: int) -> str:
    """`gpu:b13024-cuda` / `cpu:b13024-cpu`: which build computed an entry (the cache is keyed by it)."""
    return f"{'gpu' if ngl > 0 else 'cpu'}:{Path(build_dir).parent.name}"


APP_ARM = "app"  # the app prompt, no prompt arm: today's cache names and keys


def entry_name(backend: str, rung: Rung, arm: str = APP_ARM) -> str:
    """Cache entry name. A prompt arm other than `app` (A1: train.prompt_variants) gets its own entry per rung, so an
    arm never reuses or replaces the app-prompt entries (they keep their names; `cache_backends` reads the prefix)."""
    return f"{backend}|{rung.name}" if arm == APP_ARM else f"{backend}|{rung.name}|arm={arm}"


def cache_key(rung: Rung, provenance: Mapping[str, Any], plan: Mapping[str, Any], settings: Mapping[str, Any]) -> str:
    """Fingerprint of everything an entry's answers depend on (see the module docstring). A plan that names a prompt
    arm (`prompt_arm`, `prompt_arm_sha256`) adds both to the key; a plan without one hashes exactly as before."""
    payload = {
        "artefact_sha256": rung.sha256, "model": rung.key.model, "quant": rung.key.quant,
        "imatrix_id": rung.key.imatrix_id, "source": rung.key.source, "llamacpp_commit": rung.llamacpp_commit,
        "provenance": {k: provenance.get(k) for k in PROVENANCE_KEYS}, "prompt_set_sha256": plan["prompt_set_sha256"],
        "split_id": plan["split_id"], "data_snapshot_hash": plan["data_snapshot_hash"], "settings": dict(settings),
        "query_fn": QUERY_FN_ID, "cache_version": CACHE_VERSION,
    }  # fmt: skip
    if plan.get("job_family") == "owner":  # the owner family never shares a key with another family
        payload["job_family"] = {"id": "owner", "by_family": plan.get("prompt_set_sha256_by_family")}
    if plan.get("prompt_arm", APP_ARM) != APP_ARM:
        payload["prompt_arm"] = {"id": plan["prompt_arm"], "sha256": plan.get("prompt_arm_sha256")}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def atomic_write_json(path: Path, data: Any) -> None:
    """Per-process temp file + `os.replace`: an interrupt never leaves a half-written file. LF endings, UTF-8."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(json.dumps(data, indent=1, ensure_ascii=False, sort_keys=True).encode("utf-8") + b"\n")
    os.replace(tmp, path)


class RunCache:
    """The resumable record of one tag. A missing, unreadable or other-version file is an empty cache."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.entries: dict[str, dict[str, Any]] = {}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if isinstance(data, dict) and data.get("version") == CACHE_VERSION and isinstance(data.get("entries"), dict):
            self.entries = {k: v for k, v in data["entries"].items() if isinstance(v, dict)}

    def get(self, name: str, key: str) -> dict[str, Any] | None:
        e = self.entries.get(name)
        return e if e is not None and e.get("key") == key else None

    def put(self, name: str, entry: dict[str, Any]) -> None:
        self.entries[name] = entry
        atomic_write_json(self.path, {"version": CACHE_VERSION, "entries": self.entries})


# ---------------------------------------------------------------- run


class RecordingGenerator:
    """Adapts a `GenerationBackend` (returns GenerationResult) to the core's `Generator` (returns text), counting:
    answers, hit-limit answers, predicted tokens, prompt tokens (`prompt_tokens_n` generations reported a count) and
    the stop type of the LAST generation (`last_stop`: limit, eos, other or unknown)."""

    def __init__(self, backend: Any) -> None:
        self.backend = backend
        self.n = self.hit_limit = self.tokens = self.prompt_tokens = self.prompt_tokens_n = 0
        self.last_stop = "unknown"

    def generate(self, prompt: str) -> str:
        r = self.backend.generate(prompt)
        self.n += 1
        self.hit_limit += bool(r.hit_limit)
        self.tokens += int(r.tokens_predicted)
        evaluated = int(getattr(r, "tokens_evaluated", 0) or 0)
        self.prompt_tokens += evaluated
        self.prompt_tokens_n += evaluated > 0
        stop = getattr(r, "stop_type", "unknown") or "unknown"
        self.last_stop = "limit" if r.hit_limit else (stop if stop in STOP_TYPES else "other")
        return str(r.text)


OpenBackend = Callable[[], tuple[Any, dict[str, Any]]]


def is_complete(entry: Mapping[str, Any] | None, jobs: Sequence[Job]) -> bool:
    return bool(entry) and bool(entry.get("complete")) and {j.job_id for j in jobs} <= set(entry["answers"])  # type: ignore[union-attr]


def run_rung(
    rung: Rung,
    jobs: Sequence[Job],
    cache: RunCache,
    name: str,
    key: str,
    provenance: Mapping[str, Any],
    plan: Mapping[str, Any],
    open_backend: OpenBackend,
    clock: Callable[[], float] = time.monotonic,
    save_every: int = SAVE_EVERY,
    timeout_s: float = CONFIG_TIMEOUT_S,
) -> dict[str, Any]:
    """Generate the missing answers of one rung and keep the cache current. Returns the (complete) entry.

    A complete matching entry is returned without opening a backend. The backend is always closed; partial answers are
    saved when a job raises or the wall-clock cap is hit (TaskEvalRunError), so a re-run resumes inside the rung."""
    entry = cache.get(name, key)
    if is_complete(entry, jobs):
        return entry  # type: ignore[return-value]
    entry = entry or {
        "key": key, "complete": False, "answers": {}, "stop_types": {}, "hit_limit": 0, "tokens_predicted": 0,
        "prompt_tokens": {"sum": 0, "n": 0}, "seconds": 0.0,
        "artefact": rung.info(), "provenance": dict(provenance), "backend": None, "n_jobs": len(jobs),
        "prompt_set_sha256": plan["prompt_set_sha256"], "split_id": plan["split_id"],
        "data_snapshot_hash": plan["data_snapshot_hash"],
    }  # fmt: skip
    pending = [j for j in jobs if j.job_id not in entry["answers"]]
    backend, meta = open_backend()
    gen = RecordingGenerator(backend)
    start, since_save = clock(), 0
    try:
        entry["backend"] = meta
        for job, text in te.run_jobs(pending, gen):
            entry["answers"][job.job_id] = text
            entry["stop_types"][job.job_id] = gen.last_stop
            since_save += 1
            if since_save >= save_every:
                _save_partial(cache, name, entry, gen, clock() - start)
                since_save = 0
            if clock() - start > timeout_s:
                raise TaskEvalRunError(f"{rung.key.label}: wall-clock cap {timeout_s:.0f} s hit; partial answers saved")
        entry["complete"] = True
    finally:
        try:
            _save_partial(cache, name, entry, gen, clock() - start)
        finally:
            backend.close()
    return entry


def _save_partial(cache: RunCache, name: str, entry: dict[str, Any], gen: RecordingGenerator, seconds: float) -> None:
    entry["hit_limit"] += gen.hit_limit
    entry["tokens_predicted"] += gen.tokens
    entry["prompt_tokens"]["sum"] += gen.prompt_tokens
    entry["prompt_tokens"]["n"] += gen.prompt_tokens_n
    entry["seconds"] = round(entry["seconds"] + seconds, 1)
    gen.hit_limit = gen.tokens = gen.prompt_tokens = gen.prompt_tokens_n = 0
    cache.put(name, entry)


# ---------------------------------------------------------------- loading scored entries


def check_provenance(entries: Mapping[ConfigKey, Mapping[str, Any]], allow_mixed: bool = False) -> dict[str, Any]:
    """The provenance shared by all entries of one backend; TaskEvalRunError when they differ (unless `allow_mixed`)."""
    provs = {k.label: {p: e["provenance"].get(p) for p in PROVENANCE_KEYS} for k, e in entries.items()}
    distinct = {json.dumps(p, sort_keys=True) for p in provs.values()}
    if len(distinct) > 1 and not allow_mixed:
        detail = "; ".join(f"{label}: {p['code_version']}" for label, p in sorted(provs.items()))
        raise TaskEvalRunError(
            f"entries were produced by different code, binary or device ({detail}). Re-run the odd ones in one "
            "environment on a clean commit, or pass --allow-mixed-provenance (marks the report mixed)"
        )
    return {"mixed": len(distinct) > 1, **(next(iter(provs.values())) if provs else {})}


def load_scored(
    cache: RunCache, rungs: Sequence[Rung], jobs: Sequence[Job], plan: Mapping[str, Any], backend: str,
    arm: str = APP_ARM,
) -> tuple[dict[ConfigKey, dict[str, Any]], dict[str, str]]:  # fmt: skip
    """Complete, still-valid entries of `backend` per ConfigKey, plus a reason for every rung without one.

    Valid = complete, same artefact SHA-256 as the manifest, same prompt set / split / snapshot as the current jobs.
    `arm` selects the entries of one prompt arm (default: the app prompt)."""
    found: dict[ConfigKey, dict[str, Any]] = {}
    missing: dict[str, str] = {}
    for r in rungs:
        e = cache.entries.get(entry_name(backend, r, arm))
        if e is None:
            missing[r.key.label] = "not run"
        elif not is_complete(e, jobs):
            missing[r.key.label] = "incomplete"
        elif e["artefact"]["sha256"] != r.sha256:
            missing[r.key.label] = "artefact changed since the run"
        elif (e["prompt_set_sha256"], e["split_id"], e["data_snapshot_hash"]) != (
            plan["prompt_set_sha256"], plan["split_id"], plan["data_snapshot_hash"],
        ):  # fmt: skip
            missing[r.key.label] = "prompts, split or data snapshot changed since the run"
        else:
            found[r.key] = e
    return found, missing


# ---------------------------------------------------------------- report


def strip_contrasts(frozen: Mapping[str, Any]) -> dict[str, Any]:
    """The freeze result without the per-rung contrast blocks (they are in `configs`), JSON-ready."""
    return {
        m: {**v, "rows": [{k: x for k, x in r.items() if k != "contrasts"} for r in v["rows"]]}
        for m, v in frozen.items()
    }


def frozen_entries(
    frozen: Mapping[str, Any], rungs: Mapping[ConfigKey, Rung] | Mapping[str, Rung]
) -> list[dict[str, Any]]:
    """The entries T1 may score: per model config A then B, with the artefact SHA-256 and the version and sha of the
    freeze rule they were frozen under (rungs are looked up by label)."""
    by_label = {(k.label if isinstance(k, ConfigKey) else k): r for k, r in rungs.items()}
    out = []
    for model in sorted(frozen):
        for role, field in (("A", "config_a"), ("B", "config_b")):
            label = frozen[model][field]
            if label is not None and label in by_label:
                r = by_label[label]
                out.append({
                    "model": model, "role": role, "label": label, "quant": r.key.quant,
                    "imatrix_id": r.key.imatrix_id, "artefact": r.name, "artefact_sha256": r.sha256,
                    "rule_version": frozen[model]["rule_version"], "rule_sha256": frozen[model]["rule_sha256"],
                })  # fmt: skip
    return out


def frozen_sha256(entries: Sequence[Mapping[str, Any]]) -> str:
    return hashlib.sha256(json.dumps(list(entries), sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _clusters(jobs: Sequence[Job]) -> dict[str, int]:
    return {
        "answerable_clusters": len({j.cluster for j in jobs if j.answerable}),
        "ooc_topic_groups": len({j.cluster for j in jobs if not j.answerable}),
    }


def stop_counts(entry: Mapping[str, Any], jobs: Sequence[Job]) -> tuple[dict[str, int], float | None]:
    """Jobs per stop type (limit / eos / other / unknown) and the hit-limit share among the jobs whose stop type is
    known (None when none is known, e.g. the llama-completion fallback)."""
    types = entry.get("stop_types") or {}
    counts = dict.fromkeys(STOP_TYPES, 0)
    for j in jobs:
        t = types.get(j.job_id, "unknown")
        counts[t if t in counts else "other"] += 1
    known = len(jobs) - counts["unknown"]
    return counts, (round(counts["limit"] / known, 4) if known else None)


def quality_flags_text(summary: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Flags that must sit next to a row: an empty or failed rung never shows clean zeros without one."""
    allr = summary["all"]
    n, flags = allr["n"], []
    if allr["empty"]:
        flags.append(f"{round(allr['empty'] * n)}/{n} answers EMPTY")
    if allr["valid"] == 0:
        flags.append("NO VALID ANSWERS: refusal, key-fact and degenerate figures describe failed answers")
    elif allr["failed"] is not None and allr["failed"] >= 0.5:
        flags.append(f"MOST ANSWERS FAILED ({allr['failed']:.2f}: empty, disclaimer-only or echo)")
    return flags


def config_row(
    key: ConfigKey, entry: Mapping[str, Any], scores: te.Scores, jobs: Sequence[Job], baseline: te.Scores | None,
    n_boot: int,
) -> dict[str, Any]:  # fmt: skip
    """One results row: summary per slice, floor verdict, stop types, quality flags, contrasts against the model's own
    Q8_0 (None for Q8_0)."""
    counts, share = stop_counts(entry, jobs)
    summary = te.summarise(scores, jobs)
    pt = entry.get("prompt_tokens") or {"sum": 0, "n": 0}
    row: dict[str, Any] = {
        "config": key.label, **{k: entry["artefact"][k] for k in ("model", "quant", "imatrix_id", "source", "sha256")},
        "n_answers": len(scores), "hit_limit_answers": entry["hit_limit"], "stop_counts": counts,
        "hit_limit_share": share, "generation_seconds": entry["seconds"],
        "mean_prompt_tokens": round(pt["sum"] / pt["n"], 1) if pt["n"] else None,
        "summary": summary, "floor": te.ladder_floor(scores), "flags": quality_flags_text(summary),
        "contrasts_vs_q8_0": None if baseline is None or key.quant == te.BASELINE_QUANT and key.source == "own"
        and key.imatrix_id == te.NO_IMATRIX else te.contrasts_vs_baseline(scores, baseline, jobs, n_boot=n_boot),
        "notes": [],
    }  # fmt: skip
    is_baseline = (
        baseline is None or key.quant == te.BASELINE_QUANT and key.source == "own" and (key.imatrix_id == te.NO_IMATRIX)
    )
    # scorer version 2 contrasts, kept apart from `contrasts_vs_q8_0` (and from `contrast_counts`) so that block
    # and its counts are exactly what an older scorer produced
    row["contrasts_extra_vs_q8_0"] = (
        None
        if is_baseline
        else te.contrasts_vs_baseline(scores, baseline, jobs, te.EXTRA_METRICS, te.EXTRA_CONTRAST_SLICES, n_boot)
    )  # type: ignore[arg-type]
    if key.imatrix_id != te.NO_IMATRIX:
        row["notes"].append(IMATRIX_NOTE)
    if key.source != "own":
        row["notes"].append("upstream app GGUF at the app_models.yaml pin; not our quantisation")
    if key.quant == "BF16":
        row["notes"].append("BF16 reference; not a freeze candidate")
    return row


def contrast_counts(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """How many contrasts the report holds (rungs x slices x metrics): attempted, computed, not testable. All are
    uncorrected for multiplicity. The freeze rule's own contrasts repeat ones counted here."""
    attempted = computed = not_testable = 0
    for r in rows:
        for per_slice in (r["contrasts_vs_q8_0"] or {}).values():
            for c in per_slice.values():
                attempted += 1
                computed += "mean_diff" in c
                not_testable += c.get("testable") is False
    extra = 0
    for r in rows:
        for per_slice in (r.get("contrasts_extra_vs_q8_0") or {}).values():
            extra += len(per_slice)
    return {
        "attempted": attempted, "computed": computed, "not_testable": not_testable, "corrected_for_multiplicity": False,
        "definition": "rungs (with a Q8_0 to contrast against) x slices x metrics",
        "extra_attempted_scorer_v2": extra,
    }  # fmt: skip


def _n_predict(entries: Mapping[ConfigKey, Mapping[str, Any]]) -> Any:
    vals = {((e.get("backend") or {}).get("decoding") or {}).get("n_predict") for e in entries.values()}
    return next(iter(vals)) if len(vals) == 1 else "mixed: " + ", ".join(sorted(map(str, vals)))


def build_results(
    ev: te.EvalSet,
    jobs: Sequence[Job],
    plan: Mapping[str, Any],
    primary: Mapping[ConfigKey, Mapping[str, Any]],
    rungs: Sequence[Rung],
    parity: Mapping[ConfigKey, Mapping[str, Any]] | None = None,
    missing: Mapping[str, str] | None = None,
    unavailable: Sequence[str] = (),
    n_boot: int = te.N_BOOT,
) -> dict[str, Any]:
    """The results dict of task_eval_dev.json: configs with contrasts, floor verdicts, the frozen configs A/B (freeze
    rule v2, with the parity delta as tolerance when parity rows exist), the per-script retrieval before/after the
    rewrite, and the CPU-build parity summary. Pure."""
    scores = {k: te.score_all(jobs, e["answers"]) for k, e in primary.items()}
    models = sorted({k.model for k in scores})
    with_base = [m for m in models if ConfigKey(m, te.BASELINE_QUANT) in scores]
    rows = [
        config_row(k, primary[k], scores[k], jobs, scores.get(ConfigKey(k.model, te.BASELINE_QUANT)), n_boot)
        for k in sorted(scores)
    ]
    parity_rows = []
    for k, e in sorted((parity or {}).items()):
        if k in primary:
            summary = te.parity_summary(
                primary[k]["answers"], e["answers"], scores[k], te.score_all(jobs, e["answers"])
            )
            parity_rows.append(
                {"config": k.label, "model": k.model, "a": "primary backend", "b": "CPU build", **summary}
            )
    frozen = freeze.freeze_configs(
        {k: s for k, s in scores.items() if k.model in with_base}, jobs, n_boot=n_boot,
        parity=freeze.parity_max_abs(parity_rows),
    )  # fmt: skip
    rung_by_key = {r.key: r for r in rungs}
    entries = frozen_entries(frozen, {k: rung_by_key[k] for k in scores})
    results = {
        "label": te.DEV_LABEL, "split_label": DEV_TAG, "key_fact_label": te.KEY_FACT_LABEL,
        "split_id": ev.split_id, "data_snapshot_hash": ev.snapshot_hash,
        "scorer_version": SCORER_VERSION,
        "n_jobs": plan["n_jobs"], "slices": plan["slices"], **_clusters(jobs), "n_predict": _n_predict(primary),
        "retrieval": {
            "query_fn": QUERY_FN_ID, "recall_at_4_final": plan["retrieval_recall_at_4"],
            "by_script_before_after_rewrite": plan["retrieval_by_script"],
            "queries_rewritten": plan["queries_rewritten"],
            "empty_top4_contexts_after_rewrite": plan["empty_top4_contexts"],
            "dev_prompts_with_test_passage_distractor": plan["dev_prompts_with_test_passage_distractor"],
        },  # fmt: skip
        "prompt_set_sha256": plan["prompt_set_sha256"],
        "contrast_method": f"clustered paired bootstrap, n_boot={n_boot}, seed 0; verdicts only with >= "
        f"{te.MIN_CLUSTERS} clusters, uncorrected for multiplicity",
        "contrast_counts": contrast_counts(rows), "freeze_rule": freeze.rule_block(),
        "configs": rows, "frozen": strip_contrasts(frozen), "frozen_entries": entries,
        "frozen_sha256": frozen_sha256(entries), "parity": parity_rows,
        "models_without_q8_0": sorted(set(models) - set(with_base)),
        "missing": dict(missing or {}), "upstream_unavailable": list(unavailable),
    }  # fmt: skip
    results["disclosures"] = disclosures(results)
    return results


def write_report(
    base: Path, results: dict[str, Any], meta: dict[str, Any], notes: list[str], table: str, root: Path
) -> tuple[Path, Path]:
    """`write_results` with the tables above `## Results`, host paths redacted, LF line endings."""
    results, meta = redact_record(results, root), redact_record(meta, root)
    js, md = write_results(base, results, meta, notes)
    text = md.read_text(encoding="utf-8").replace("## Results", "## Tables\n\n" + table + "\n## Results", 1)
    md.write_bytes(text.replace("\r\n", "\n").encode("utf-8"))
    js.write_bytes(js.read_bytes().replace(b"\r\n", b"\n"))
    return js, md


BUILD_KEYS = ("build_dir", "binary_sha256", "ggml_dll_sha256", "threads", "device", "code_version")


def provenance_extra(primary: Mapping[str, Any], parity: Mapping[str, Any] | None) -> dict[str, Any]:
    """Metadata of the two builds: code version, executable and `ggml*.dll` hashes, numeric threads, device. When the
    GPU and the CPU entries were made by different code, both versions are listed in `git_sha`."""
    builds = {"primary": {k: primary.get(k) for k in BUILD_KEYS}}
    if parity is not None:
        builds["parity"] = {k: parity.get(k) for k in BUILD_KEYS}
    code = {name: b["code_version"] for name, b in builds.items()}
    extra: dict[str, Any] = {
        "build_provenance": builds, "code_versions": code,
        "threads_by_build": {n: b["threads"] for n, b in builds.items()},
    }  # fmt: skip
    if parity is not None and code["parity"] != code["primary"] and not primary.get("mixed"):
        extra["git_sha"] = f"{code['primary']} (primary build); {code['parity']} (parity build)"
    return extra


def _prompt_length(entries: Sequence[Mapping[str, Any]], n_jobs: int, prompt_set: str) -> str:
    total = sum((e.get("prompt_tokens") or {}).get("sum", 0) for e in entries)
    n = sum((e.get("prompt_tokens") or {}).get("n", 0) for e in entries)
    tokens = f"; mean {total / n:.0f} prompt tokens (server tokens_evaluated)" if n else "; token count not recorded"
    return f"{n_jobs} prompts per config{tokens}; prompt_set_sha256 {prompt_set[:16]}"


def build_metadata(
    entries: Sequence[Mapping[str, Any]], hw: Mapping[str, Any], git: str, date: str, ctx: int, split_id: str,
    snapshot: str, prompt_set: str, n_jobs: int, extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:  # fmt: skip
    """The REPORTING.md metadata block from run entries (each: artefact, provenance, backend). The device is the
    machine label read from nvidia-smi at run time, never hard-coded; the host name is not recorded."""
    if not entries:
        raise TaskEvalRunError("no entries to describe")
    art = [e["artefact"] for e in entries]
    prov = [e["provenance"] for e in entries]
    one = lambda vals: next(iter(vals)) if len(set(vals)) == 1 else "mixed: " + ", ".join(sorted(set(map(str, vals))))  # noqa: E731
    backend = entries[0].get("backend") or {}
    meta = {
        "device": f"{one([p['machine'] for p in prov])}; computed on {one([p['device'] for p in prov])}",
        "soc": hw["soc"], "os": hw["os"], "ram_gb": hw["ram_gb"],
        "runtime": f"llama.cpp {backend.get('backend', 'llama-server')} ({one([p['build_dir'] for p in prov])} build)",
        "runtime_version": one(
            [f"{a['llamacpp_tag']} commit {a['llamacpp_commit']}" for a in art if a["llamacpp_commit"]]
            or ["upstream rows only"]
        ),
        "model": ", ".join(sorted({a["base_hf_repo"] for a in art})),
        "model_revision": ", ".join(sorted({f"{a['model']}@{a['base_revision']}" for a in art})),
        "quant": ", ".join(sorted({a["label"] for a in art})),
        "ctx": ctx, "threads": one([p["threads"] if p["threads"] is not None else "llama.cpp default" for p in prov]),
        "prompt_length": _prompt_length(entries, n_jobs, prompt_set), "run_count": 1,
        "date": date, "git_sha": one([p["code_version"] for p in prov]) if prov else git,
        "measurement_kind": "desktop_proxy", "split_id": split_id, "data_snapshot_hash": snapshot,
        "artefact_sha256": {a["label"]: a["sha256"] for a in art}, "decoding": backend.get("decoding"),
        "n_predict": (backend.get("decoding") or {}).get("n_predict"),
        "backend": {k: backend.get(k) for k in ("backend", "executable", "slots", "host", "fallback_reason")},
        "binary_sha256": one([p["binary_sha256"] for p in prov]), "query_rewrite": QUERY_FN_ID,
        "single_seed": "greedy decoding, seed 0, one run",
        "single_device": "one desktop GPU; CPU build for parity only",
        "licence_status": "unverified",
        "scorer_version": SCORER_VERSION,
    }  # fmt: skip
    return {**meta, **(extra or {})}
