"""Test-side scoring of the frozen task-eval configs (phase T1). The ONLY module that calls `task_eval.test_jobs`.

The v1 test side is touched once per frozen config, always through `eval.ledger.TestLedger` with `root=` given (so the
registration-note continuity guard is enforced): a missing or discontinuous `runs/test_ledger.jsonl` refuses before any
generation, a dirty tree refuses, a config that is not in the frozen list of the dev report refuses, and a config
(or the same artefact) that already has a ledger entry is never scored again. The budget is at most MAX_ENTRIES
entries of this kind. The report states point estimates only (no CI, no contrast, no decision): a gross-failure check.

Generation is injected (`open_backend`); nothing runs at import. Desktop proxy, not a phone measurement.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from edge_llm.compress import task_eval as te
from edge_llm.compress import task_eval_freeze as freeze
from edge_llm.compress.task_eval import TaskEvalError
from edge_llm.compress.task_eval_run import (
    CACHE_VERSION,
    QUERY_FN_ID,
    RecordingGenerator,
    Rung,
    atomic_write_json,
    frozen_sha256,
)
from edge_llm.eval.ledger import LedgerError, TestLedger

TEST_KIND = "c4-task-eval-test"
MAX_ENTRIES = 4  # plan Q7: at most 4 C4 entries on v1 test (2 more are reserved for SFT)
TEST_LABEL = (
    "v1 TEST side, gross-failure check only: point estimates, no CI, no contrast, no decision; INVENTED corpus; "
    "desktop proxy, not a phone measurement"
)


class TestSideError(TaskEvalError):
    """A pre-condition of the test-side run failed (dirty tree, ledger, frozen config, budget)."""

    __test__ = False  # not a pytest class


def read_frozen(dev_results: Mapping[str, Any]) -> list[dict[str, Any]]:
    """`frozen_entries` of the dev report's `results` block, checked against its own hash. Refuses an empty list."""
    entries = list(dev_results.get("frozen_entries") or [])
    if not entries:
        raise TestSideError("the dev report has no frozen configs: run `report` on the complete dev run first")
    if dev_results.get("frozen_sha256") != frozen_sha256(entries):
        raise TestSideError("frozen_entries do not match frozen_sha256 in the dev report: it was edited")
    _check_rule(dev_results, entries)
    if dev_results.get("split_id") != te.SPLIT_ID:
        raise TestSideError(f"the dev report is for split {dev_results.get('split_id')!r}, not {te.SPLIT_ID!r}")
    return entries


def _check_rule(dev_results: Mapping[str, Any], entries: Sequence[Mapping[str, Any]]) -> None:
    """Refuse a frozen set written under another freeze rule (version or sha) than the one in this code."""
    block = dev_results.get("freeze_rule") or {}
    if (block.get("version"), block.get("sha256")) != (freeze.FREEZE_RULE_VERSION, freeze.FREEZE_RULE_SHA256):
        raise TestSideError(
            f"the dev report was frozen under rule version {block.get('version')!r} sha "
            f"{str(block.get('sha256'))[:12]}, "
            f"not the current v{freeze.FREEZE_RULE_VERSION} {freeze.FREEZE_RULE_SHA256[:12]}: re-run `report` "
            "(rule v1 is superseded)"
        )
    for e in entries:
        if (e.get("rule_version"), e.get("rule_sha256")) != (freeze.FREEZE_RULE_VERSION, freeze.FREEZE_RULE_SHA256):
            raise TestSideError(f"{e.get('label')}: frozen under another rule version or sha: refusing")


def select_entries(frozen: Sequence[Mapping[str, Any]], requested: Sequence[str] | None) -> list[Mapping[str, Any]]:
    """The frozen entries to score: all of them, or the requested labels. An unfrozen label is refused."""
    if not requested:
        return list(frozen)
    by_label = {e["label"]: e for e in frozen}
    bad = sorted(set(requested) - set(by_label))
    if bad:
        raise TestSideError(
            f"not a frozen config (refusing to score on the test side): {bad}; frozen: {sorted(by_label)}"
        )
    return [by_label[label] for label in dict.fromkeys(requested)]


def build_test_jobs(ev: te.EvalSet, query_fn: Callable[[str], str] | None) -> tuple[list[te.Job], str]:
    """The test-side jobs (the single call site of `task_eval.test_jobs`) and their prompt-set hash (`prompt_hash`)."""
    jobs = te.test_jobs(ev, query_fn)
    return jobs, str(te.plan_summary(ev, jobs)["prompt_set_sha256"])


def check_clean(code_version: str) -> None:
    if code_version == "unknown" or code_version.endswith("-dirty"):
        raise TestSideError(
            f"code version {code_version!r}: the test side needs a clean, committed tree "
            "(the ledger records the commit)"
        )


def open_ledger(path: Path, root: Path) -> TestLedger:
    """The ledger with the continuity guard on (root given). Refuses when the file is missing or unreadable."""
    path = Path(path)
    if not path.is_file():
        raise TestSideError(
            f"test ledger {path} is missing: copy runs/test_ledger.jsonl from the previous machine "
            "(a recreated file would reset 'test scored once')"
        )
    ledger = TestLedger(path, root=root)
    try:
        ledger.entries()
    except LedgerError as exc:
        raise TestSideError(f"ledger refused: {exc}") from exc
    return ledger


def own_entries(ledger: TestLedger) -> list[dict[str, Any]]:
    return [e for e in ledger.entries() if e.get("config", {}).get("kind") == TEST_KIND]


def ledger_config(
    entry: Mapping[str, Any], rung: Rung, ev: te.EvalSet, prompt_hash: str, code_commit: str, frozen_hash: str,
    settings: Mapping[str, Any],
) -> dict[str, Any]:  # fmt: skip
    """The frozen config as the ledger hashes it (code_commit, snapshot hash, prompt_hash and split_id included)."""
    return {
        "kind": TEST_KIND, "model": entry["model"], "config": entry["label"], "role": entry["role"],
        "quant": rung.key.quant, "imatrix_id": rung.key.imatrix_id, "artefact_sha256": rung.sha256,
        "llamacpp_commit": rung.llamacpp_commit, "settings": dict(settings), "query_fn": QUERY_FN_ID,
        "frozen_sha256": frozen_hash, "code_commit": code_commit, "data_snapshot_hash": ev.snapshot_hash,
        "prompt_hash": prompt_hash, "split_id": ev.split_id,
    }  # fmt: skip


def already_scored(ledger: TestLedger, config: Mapping[str, Any]) -> bool:
    """True when this exact config, or any earlier entry for the same artefact on the same split, is in the ledger
    (a changed device or commit must not buy a second look at the test side)."""
    return ledger.is_spent(dict(config)) or any(
        e["config"].get("artefact_sha256") == config["artefact_sha256"] and e.get("split_id") == config["split_id"]
        for e in own_entries(ledger)
    )


def plan_test_run(
    ledger: TestLedger, selected: Sequence[Mapping[str, Any]], rungs: Mapping[str, Rung], skip_scored: bool,
    configs: Mapping[str, dict[str, Any]],
) -> list[Mapping[str, Any]]:  # fmt: skip
    """The entries to score now, after every pre-condition: a rung must exist and match the frozen SHA-256, spent
    configs refuse (or are skipped with `skip_scored`), and the budget of MAX_ENTRIES must hold. Nothing is
    generated here."""
    todo = []
    for e in selected:
        r = rungs.get(e["label"])
        if r is None or r.sha256 != e["artefact_sha256"]:
            raise TestSideError(f"{e['label']}: no manifest artefact with the frozen SHA-256: refusing")
        if already_scored(ledger, configs[e["label"]]):
            if not skip_scored:
                raise TestSideError(f"{e['label']}: already scored on the test side; it is never re-scored")
            continue
        todo.append(e)
    used = len(own_entries(ledger))
    if used + len(todo) > MAX_ENTRIES:
        raise TestSideError(f"test budget: {used} used + {len(todo)} new > {MAX_ENTRIES} task-eval entries on v1 test")
    return todo


def score_frozen(
    ev: te.EvalSet,
    ledger: TestLedger,
    todo: Sequence[Mapping[str, Any]],
    rungs: Mapping[str, Rung],
    configs: Mapping[str, dict[str, Any]],
    jobs: Sequence[te.Job],
    open_backend: Callable[[Rung], tuple[Any, dict[str, Any]]],
    provenance: Mapping[str, Any],
    answers_dir: Path,
) -> list[dict[str, Any]]:
    """Generate, score and record each entry of `todo` once: the ledger line is written after scoring, so a crash
    mid-generation leaves the config unspent. Answers go to `answers_dir` before the ledger line. Returns the
    recorded ledger entries."""
    recorded = []
    for e in todo:
        rung, config = rungs[e["label"]], configs[e["label"]]
        backend, meta = open_backend(rung)
        gen = RecordingGenerator(backend)
        stops: dict[str, int] = {}
        answers = {}
        try:
            for j in jobs:
                answers[j.job_id] = gen.generate(j.prompt)
                stops[gen.last_stop] = stops.get(gen.last_stop, 0) + 1
        finally:
            backend.close()
        scores = te.score_all(jobs, answers)
        atomic_write_json(answers_dir / f"test_answers_{rung.name}.json", {"config": config, "answers": answers})
        results = {
            "label": TEST_LABEL, "config": e["label"], "role": e["role"], "n_jobs": len(jobs),
            "summary": te.summarise(scores, jobs), "floor": te.ladder_floor(scores), "hit_limit_answers": gen.hit_limit,
            "stop_counts": stops,
            "answers_sha256": hashlib.sha256(json.dumps(answers, sort_keys=True).encode("utf-8")).hexdigest(),
            "run": {"artefact": rung.info(), "provenance": dict(provenance), "backend": meta},
            "cache_version": CACHE_VERSION,
        }  # fmt: skip
        recorded.append(ledger.record(config, results, note=f"{TEST_KIND}: {e['label']}"))
    return recorded


def ledger_line_hashes(path: Path) -> dict[str, str]:
    """config_hash -> SHA-256 of that ledger line (the audit handle the report shows)."""
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            out[json.loads(line)["config_hash"]] = hashlib.sha256(line.encode("utf-8")).hexdigest()
    return out


def build_test_results(ledger: TestLedger) -> dict[str, Any]:
    """The results block of task_eval_test.json, built from the ledger entries alone (point estimates only)."""
    mine = own_entries(ledger)
    if not mine:
        raise TestSideError("no task-eval entry in the ledger: nothing to report")
    lines = ledger_line_hashes(ledger.path)
    rows = []
    for e in mine:
        r = e["results"]
        rows.append({
            "config": r["config"], "role": r["role"], "model": e["config"]["model"], "n_jobs": r["n_jobs"],
            "summary": r["summary"], "floor": r["floor"], "hit_limit_answers": r["hit_limit_answers"],
            "config_hash": e["config_hash"], "ledger_line_sha256": lines[e["config_hash"]],
            "timestamp": e["timestamp"], "code_commit": e["config"]["code_commit"],
            "artefact_sha256": e["config"]["artefact_sha256"], "prompt_hash": e["config"]["prompt_hash"],
        })  # fmt: skip
    return {
        "label": TEST_LABEL,
        "split_id": te.SPLIT_ID,
        "key_fact_label": te.KEY_FACT_LABEL,
        "data_snapshot_hash": mine[0]["config"]["data_snapshot_hash"],
        "point_estimates_only": True,
        "test_use_count": {
            "task_eval_entries": len(mine),
            "task_eval_budget": MAX_ENTRIES,
            "ledger_entries_total": len(ledger.entries()),
        },  # fmt: skip
        "configs": rows,
    }


def side_caveats() -> list[str]:
    return [
        TEST_LABEL.upper(),
        "Gross-failure check only (docs/research/EVAL_SET_V1.md): 16 answerable and 8 out-of-corpus test questions "
        "in 6 clusters. No confidence interval, no contrast and no threshold or ranking decision is made on this side.",
        te.KEY_FACT_LABEL + ". Greedy decoding, single seed, single device, single run per frozen config.",
        "Each frozen config is scored once through the test ledger; the ledger line hash and the use count are in "
        "the results. The configs were frozen on the dev side (optimistic) before this run.",
    ]


def render_test_tables(results: Mapping[str, Any]) -> str:
    use = results["test_use_count"]
    lines = [
        f"Test-side use: {use['task_eval_entries']} of {use['task_eval_budget']} task-eval entries "
        f"({use['ledger_entries_total']} ledger entries in total). Point estimates only.",
        "",
        "| config | role | FR answerable | key-fact | correct-refusal OOC | greek ratio | degenerate | floor "
        "| ledger line sha256 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]  # fmt: skip

    def f(v: Any) -> str:
        return "-" if v is None else f"{v:.3f}"

    for r in results["configs"]:
        s = r["summary"]
        lines.append(
            f"| {r['config']} | {r['role']} | {f(s['answerable']['false_refusal'])} "
            f"| {f(s['answerable']['key_fact_coverage'])} "
            f"| {f(s['ooc_top4']['correct_refusal'])} | {f(s['all']['greek_ratio'])} | {f(s['all']['degenerate'])} "
            f"| {'pass' if r['floor']['passed'] else 'FAIL'} | {r['ledger_line_sha256'][:16]} |"
        )
    return "\n".join(lines) + "\n"
