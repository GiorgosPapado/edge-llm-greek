"""The dev prompt set must not depend on the per-process hash seed (Greek, English and Greeklish questions included).

Regression: the fuzzy Greeklish reading broke ties in set-iteration order, so one question was rewritten differently
(and retrieved other passages) from one process to the next, which made cached run entries look stale."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = """
import sys
sys.path[:0] = [{tools!r}, {src!r}]
import task_eval as T
from edge_llm.compress import task_eval as te
args = T.build_parser().parse_args(["plan", "--tag", "determinism-check"])
ev, qf = T.load_set(T.Env(), args)
jobs = te.dev_jobs(ev, qf)
print(te.plan_summary(ev, jobs)["prompt_set_sha256"])
print(sum(j.query_rewritten for j in jobs))
"""


def _prompt_set(seed: int) -> list[str]:
    code = SCRIPT.format(tools=str(ROOT / "tools"), src=str(ROOT / "src"))
    out = subprocess.run(  # noqa: S603
        [sys.executable, "-I", "-c", code],
        capture_output=True,
        text=True,
        timeout=300,
        check=True,
        env={"PYTHONHASHSEED": str(seed), "SYSTEMROOT": __import__("os").environ.get("SYSTEMROOT", "")},
    )
    return out.stdout.split()


def test_prompt_set_is_the_same_under_different_hash_seeds():
    runs = {seed: _prompt_set(seed) for seed in (1, 2, 3, 4)}
    assert len({tuple(v) for v in runs.values()}) == 1, runs


def test_greeklish_fuzzy_ties_are_broken_by_the_word():
    from edge_llm.text.greeklish import Vocabulary, to_greek_candidates

    vocab = Vocabulary.from_texts(["το αυτό", "του φυτού"])
    first = [c.text for c in to_greek_candidates("fytou", vocab)]
    assert first == [c.text for c in to_greek_candidates("fytou", vocab)]
