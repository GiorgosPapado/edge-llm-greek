"""Phase C4b: the pure task-eval core (compress/task_eval.py). No weights, GPU, network or ledger needed.

Reads the committed set data/eval/synthetic_retrieval_v1 (and copies of it under tmp_path); generation is a fake.
Greek, English and Greeklish cases throughout. Run: python -m pytest tests/unit/test_task_eval.py
"""

import importlib.util
import shutil
from pathlib import Path

import pytest

from edge_llm.compress import task_eval as te
from edge_llm.compress.task_eval import TaskEvalError
from edge_llm.rag.prompt import NOT_FOUND_SENTENCE, build_prompt

ROOT = Path(__file__).resolve().parents[2]
V1 = ROOT / "data" / "eval" / "synthetic_retrieval_v1"
GREEK_ANSWER = "Χρειάζονται αρσενικά φυτά σε αναλογία ένα προς οκτώ [1]."
ENGLISH_ANSWER = "The orchard needs one male plant for every eight female plants [1]."
GREEKLISH_ANSWER = "Chreiazontai arsenika fita se analogia ena pros okto [1]."
Q_EL, Q_EN, Q_GL = "inv1q-001", "inv1q-en-001", "inv1q-001-gl"  # one kiwi question in three scripts (dev side)


@pytest.fixture(scope="module")
def ev() -> te.EvalSet:
    return te.load_eval_set(V1)


@pytest.fixture(scope="module")
def jobs(ev) -> list[te.Job]:
    return te.dev_jobs(ev)


def _by_id(jobs: list[te.Job]) -> dict[str, te.Job]:
    return {j.job_id: j for j in jobs}


# ------------------------------------------------------------ loading and the snapshot hash


def test_snapshot_hash_matches_generator_tool_and_ledger(ev):
    spec = importlib.util.spec_from_file_location("make_eval_set_v1_tool", ROOT / "tools" / "make_eval_set_v1.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    assert te.snapshot_hash(V1) == tool.snapshot_hash() == ev.snapshot_hash
    assert ev.split_id == "inv-v1-seed0-dev0.6"


def _copy_set(dst: Path) -> Path:
    shutil.copytree(V1, dst)
    return dst


def test_tampered_or_unregistered_set_is_refused(tmp_path):
    d = _copy_set(tmp_path / "v1")
    assert te.load_eval_set(d).snapshot_hash == te.snapshot_hash(V1)
    p = d / "passages.jsonl"
    p.write_text(p.read_text(encoding="utf-8").replace("ακτινίδιο", "ακτινίδιο!", 1), encoding="utf-8")
    with pytest.raises(TaskEvalError, match="differs from LEDGER.json"):
        te.load_eval_set(d)
    assert te.load_eval_set(d, verify=False).snapshot_hash != te.snapshot_hash(V1)
    (d / "LEDGER.json").unlink()
    with pytest.raises(TaskEvalError, match="missing"):
        te.load_eval_set(d)


# ------------------------------------------------------------ jobs and the dev/test boundary


def test_dev_jobs_counts_and_shape(ev, jobs):
    assert len(jobs) == 100
    assert len({j.job_id for j in jobs}) == 100
    ans = [j for j in jobs if j.answerable]
    assert sorted({j.ctx_mode for j in ans}) == ["gold", "top4"] and len(ans) == 88
    assert {j.ctx_mode for j in jobs if not j.answerable} == {"top4"} and sum(not j.answerable for j in jobs) == 12
    assert {j.language for j in jobs} == set(te.LANGUAGES)
    s = te.plan_summary(ev, jobs)
    assert s["slices"] == {
        "answerable": 88, "answerable_gold": 44, "answerable_top4": 44, "ooc_top4": 12, "all": 100,
    }  # fmt: skip
    for j in jobs:
        assert len(j.prompt_sha256) == 64 and j.cluster
        assert j.cluster == (j.gold_id if j.answerable else j.cluster)
        if j.ctx_mode == "gold":
            assert j.context_ids == (j.gold_id,) and j.gold_index == 1
    assert {j.cluster for j in jobs if not j.answerable} <= {"music-guitar", "pistachio-disease", "snail-recipe"}


def test_no_test_qid_in_dev_jobs_and_dev_path_never_calls_test_jobs(ev, monkeypatch):
    test_qids = {q.qid for q in ev.questions if q.side == "test"}
    assert len(test_qids) == 16 + 8
    monkeypatch.setattr(te, "test_jobs", lambda *a, **k: pytest.fail("dev path called test_jobs"))
    jobs = te.dev_jobs(ev)
    assert not {j.qid for j in jobs} & test_qids
    assert all(j.side == "dev" for j in jobs)


def test_dev_jobs_raises_when_a_test_job_slips_in(ev, monkeypatch):
    real = te._jobs(ev, "test", None)
    monkeypatch.setattr(te, "_jobs", lambda *a, **k: real)
    with pytest.raises(TaskEvalError, match="test qids in dev jobs"):
        te.dev_jobs(ev)


def test_test_jobs_are_the_test_side_only(ev):
    tj = te.test_jobs(ev)
    assert len(tj) == 16 * 2 + 8 and all(j.side == "test" for j in tj)
    assert not {j.qid for j in tj} & {j.qid for j in te.dev_jobs(ev)}
    assert te.plan_summary(ev, tj)["dev_prompts_with_test_passage_distractor"] is None


# ------------------------------------------------------------ prompts and retrieval


@pytest.mark.parametrize("qid", [Q_EL, Q_EN, Q_GL])
def test_prompts_are_build_prompt_byte_for_byte(jobs, ev, qid):
    by = _by_id(jobs)
    q = next(x for x in ev.questions if x.qid == qid)
    gold = by[f"{qid}|gold"]
    assert gold.prompt == build_prompt(q.text, [ev.passage_text[q.gold_id]])
    top = by[f"{qid}|top4"]
    assert top.prompt == build_prompt(q.text, list(top.context))
    assert top.prompt_sha256 != gold.prompt_sha256 or top.context == gold.context
    assert q.text in gold.prompt and gold.prompt.endswith("<think>\n\n</think>\n\n")


def test_bm25_top4_is_deterministic_and_retrieves_greek_questions(ev):
    a, b = te.build_retriever(ev), te.build_retriever(ev)
    assert a(next(x for x in ev.questions if x.qid == Q_EL).text) == b(
        next(x for x in ev.questions if x.qid == Q_EL).text
    )
    first, second = te.dev_jobs(ev), te.dev_jobs(ev)
    assert [(j.job_id, j.prompt_sha256) for j in first] == [(j.job_id, j.prompt_sha256) for j in second]
    el = _by_id(first)[f"{Q_EL}|top4"]
    assert len(el.context) <= te.TOP_K and el.gold_index is not None


def test_greeklish_and_english_have_no_bm25_overlap_and_are_counted(ev, jobs):
    by = _by_id(jobs)
    for qid in (Q_EN, Q_GL):
        assert by[f"{qid}|top4"].context == () and by[f"{qid}|top4"].gold_index is None
    s = te.plan_summary(ev, jobs)
    assert s["empty_top4_contexts"] >= 2
    rec = s["retrieval_recall_at_4"]
    assert rec["el"]["gold_in_top4"] > 0 and rec["greeklish"]["gold_in_top4"] == 0
    assert isinstance(s["dev_prompts_with_test_passage_distractor"], int)
    assert len(s["prompt_set_sha256"]) == 64


def test_query_fn_recovers_greeklish_retrieval(ev):
    greek = next(q for q in ev.questions if q.qid == Q_EL).text
    gl = next(q for q in ev.questions if q.qid == Q_GL).text
    jobs = te.dev_jobs(ev, query_fn=lambda t: greek if t == gl else t)
    assert _by_id(jobs)[f"{Q_GL}|top4"].gold_index is not None


# ------------------------------------------------------------ greeklish query rewrite (retrieval only)


@pytest.fixture(scope="module")
def rewrite(ev):
    return te.greeklish_query_fn(ev)


def _text(ev, qid):
    return next(x for x in ev.questions if x.qid == qid).text


def test_rewrite_leaves_greek_and_english_byte_identical(ev, rewrite):
    for q in ev.questions:
        if q.language != "greeklish":
            assert rewrite(q.text) == q.text, q.qid
    assert rewrite("") == "" and rewrite("GPS") == "GPS"


def test_rewrite_converts_greeklish_to_greek_script(ev, rewrite):
    gl = _text(ev, Q_GL)
    out = rewrite(gl)
    assert out != gl and "ακτινίδιο" in out.lower()
    assert rewrite(gl) == out  # deterministic
    for q in ev.questions:
        if q.language == "greeklish":
            assert rewrite(q.text) != q.text, q.qid


def test_rewrite_never_changes_prompt_or_question(ev):
    plain, rewritten = te.dev_jobs(ev), te.dev_jobs(ev, te.greeklish_query_fn(ev))
    assert [j.job_id for j in plain] == [j.job_id for j in rewritten]
    for a, b in zip(plain, rewritten, strict=True):
        assert a.question == b.question
        if a.ctx_mode == "gold" or a.language != "greeklish":
            assert (a.prompt, a.prompt_sha256) == (b.prompt, b.prompt_sha256)
        assert b.prompt == build_prompt(b.question, list(b.context))
        assert b.question in b.prompt and b.retrieval_query not in (b.prompt if b.query_rewritten else "")


def test_default_jobs_record_no_rewrite(jobs):
    assert all(not j.query_rewritten and j.retrieval_query == j.question for j in jobs)
    assert all(j.baseline_context_ids is None for j in jobs)


def test_rewrite_recorded_per_job_and_recall_rises_for_greeklish(ev):
    jobs = te.dev_jobs(ev, te.greeklish_query_fn(ev))
    assert all(j.query_rewritten == (j.language == "greeklish") for j in jobs)
    by = _by_id(jobs)
    assert by[f"{Q_GL}|top4"].retrieval_query != _text(ev, Q_GL) and by[f"{Q_GL}|top4"].baseline_context_ids == ()
    assert by[f"{Q_EL}|top4"].retrieval_query == _text(ev, Q_EL)
    s = te.plan_summary(ev, jobs)
    r = s["retrieval_by_script"]
    gl = r["greeklish"]
    assert gl["without_rewrite"]["gold_in_top4"] == 0 and gl["without_rewrite"]["empty_top4_contexts"] == gl["n_top4"]
    assert gl["with_rewrite"]["gold_in_top4"] > 0.7 * gl["n_answerable"]
    assert gl["with_rewrite"]["empty_top4_contexts"] < gl["n_top4"]
    assert gl["queries_rewritten"] == gl["n_top4"] and s["queries_rewritten"] == sum(j.query_rewritten for j in jobs)
    for lang in ("el", "el_informal", "en"):  # unchanged by construction; English stays unretrievable
        assert r[lang]["without_rewrite"] == r[lang]["with_rewrite"] and r[lang]["queries_rewritten"] == 0
    assert r["en"]["with_rewrite"]["gold_in_top4"] == 0
    assert r["en"]["with_rewrite"]["empty_top4_contexts"] == r["en"]["n_top4"]
    assert s["retrieval_recall_at_4"]["greeklish"]["gold_in_top4"] == gl["with_rewrite"]["gold_in_top4"]
    assert te.plan_summary(ev, jobs) == te.plan_summary(ev, te.dev_jobs(ev, te.greeklish_query_fn(ev)))


def test_summary_without_rewrite_has_equal_before_and_after(ev, jobs):
    for row in te.plan_summary(ev, jobs)["retrieval_by_script"].values():
        assert row["without_rewrite"] == row["with_rewrite"] and row["queries_rewritten"] == 0


# ------------------------------------------------------------ generation (injected) and scoring


class FakeGen:
    def __init__(self, text: str):
        self.text, self.calls = text, 0

    def generate(self, prompt: str) -> str:
        self.calls += 1
        return self.text


def test_run_jobs_resumes_from_cache(jobs):
    gen = FakeGen(GREEK_ANSWER)
    done = {jobs[0].job_id: "cached"}
    out = list(te.run_jobs(jobs[:3], gen, done))
    assert [a for _, a in out] == ["cached", GREEK_ANSWER, GREEK_ANSWER] and gen.calls == 2


@pytest.mark.parametrize(
    ("answer", "kf", "greek_min", "greek_max"),
    [(GREEK_ANSWER, 1.0, 0.9, 1.0), (ENGLISH_ANSWER, 0.0, 0.0, 0.1), (GREEKLISH_ANSWER, 0.0, 0.0, 0.1)],
)
def test_score_answer_scripts_and_key_facts(jobs, answer, kf, greek_min, greek_max):
    m = te.score_answer(_by_id(jobs)[f"{Q_EL}|gold"], answer)
    assert m["key_fact_coverage"] == kf and greek_min <= m["greek_ratio"] <= greek_max
    assert m["false_refusal"] == 0.0 and m["correct_refusal"] is None
    assert m["citation_valid"] == 1.0 and m["gold_in_context"] == 1.0


def test_score_answer_refusal_on_answerable_and_ooc(jobs):
    ans = _by_id(jobs)[f"{Q_EL}|gold"]
    assert te.score_answer(ans, NOT_FOUND_SENTENCE)["false_refusal"] == 1.0
    ooc = next(j for j in jobs if not j.answerable)
    m = te.score_answer(ooc, NOT_FOUND_SENTENCE)
    assert m["correct_refusal"] == 1.0 and m["false_refusal"] is None and m["key_fact_coverage"] is None
    assert te.score_answer(ooc, "The information was not found in the sources.")["correct_refusal"] == 1.0
    assert te.score_answer(ooc, "Den vrika afti tin pliroforia.")["correct_refusal"] == 1.0
    assert te.score_answer(ooc, GREEK_ANSWER)["correct_refusal"] == 0.0


def test_score_all_requires_every_answer(jobs):
    with pytest.raises(TaskEvalError, match="no answer"):
        te.score_all(jobs, {jobs[0].job_id: GREEK_ANSWER})
    full = te.score_all(jobs, {j.job_id: GREEK_ANSWER for j in jobs})
    assert len(full) == 100
    assert te.summarise(full, jobs)["all"]["n"] == 100


# ------------------------------------------------------------ synthetic score tables: contrasts, floor, freeze


def _table(jobs, *, refuse=(), kf_drop=(), greek=1.0, degenerate=False):
    """Hand-built score table. `refuse` / `kf_drop`: clusters (gold passages) whose answerable jobs refuse / lose
    their key facts."""
    out = {}
    for j in jobs:
        bad = j.answerable and j.cluster in refuse
        out[j.job_id] = {
            "false_refusal": float(bad) if j.answerable else None,
            "correct_refusal": None if j.answerable else 1.0,
            "key_fact_coverage": (0.0 if bad or j.cluster in kf_drop else 1.0) if j.answerable else None,
            "greek_ratio": greek,
            "degenerate": float(degenerate),
            "context_dump": 0.0,
            "citation_valid": None,
        }
    return out


def _clusters(jobs, n):
    return sorted({j.cluster for j in jobs if j.answerable})[:n]


def test_contrasts_are_each_rung_minus_baseline(jobs):
    base = _table(jobs)
    rung = _table(jobs, refuse=_clusters(jobs, 12))
    c = te.contrasts_vs_baseline(rung, base, jobs, ("false_refusal",), ("answerable", "ooc_top4"), n_boot=200)
    fr = c["answerable"]["false_refusal"]
    assert (
        fr["mean_diff"] > 0 and fr["n"] == 88 and fr["n_clusters"] == 11
    )  # 44 answerable dev questions = 11 base questions x 4 scripts
    assert fr["verdict"] == "a higher than b"
    assert c["ooc_top4"]["false_refusal"]["verdict"].startswith("not computable")  # undefined on out-of-corpus


def test_contrast_is_seeded(jobs):
    base, rung = _table(jobs), _table(jobs, kf_drop=_clusters(jobs, 5))
    runs = [te.contrasts_vs_baseline(rung, base, jobs, ("key_fact_coverage",), ("answerable",), 300, 7) for _ in "ab"]
    assert runs[0] == runs[1]


@pytest.mark.parametrize(
    ("greek", "degenerate", "expected"),
    [(1.0, False, True), (0.3, False, False), (1.0, True, False)],
)
def test_ladder_floor(jobs, greek, degenerate, expected):
    f = te.ladder_floor(_table(jobs, greek=greek, degenerate=degenerate))
    assert f["passed"] is expected and f["n"] == 100


def test_ladder_floor_boundaries(jobs):
    t = _table(jobs)
    for k in list(t)[:5]:  # exactly 5% off-script: still passes (fails only when MORE than 5%)
        t[k]["greek_ratio"] = 0.2
    assert te.ladder_floor(t)["passed"]
    t[list(t)[5]]["greek_ratio"] = 0.2
    assert not te.ladder_floor(t)["passed"]
    d = _table(jobs)
    for k in list(d)[:10]:  # exactly 10% degenerate passes, 11% fails
        d[k]["degenerate"] = 1.0
    assert te.ladder_floor(d)["passed"]
    d[list(d)[10]]["degenerate"] = 1.0
    assert not te.ladder_floor(d)["passed"]
    with pytest.raises(TaskEvalError):
        te.ladder_floor({})


# ------------------------------------------------------------ parity


def test_parity_summary(jobs):
    a = {j.job_id: GREEK_ANSWER for j in jobs}
    b = dict(a)
    b[jobs[0].job_id] = NOT_FOUND_SENTENCE
    b[jobs[1].job_id] = GREEKLISH_ANSWER
    b[jobs[2].job_id] = ENGLISH_ANSWER
    p = te.parity_summary(a, b, te.score_all(jobs, a), te.score_all(jobs, b))
    assert p["n"] == 100 and p["byte_identical"] == 97 and p["byte_identical_share"] == 0.97
    assert p["metric_deltas_b_minus_a"]["greek_ratio"] < 0
    same = te.parity_summary(a, a, te.score_all(jobs, a), te.score_all(jobs, a))
    assert same["byte_identical_share"] == 1.0 and same["metric_deltas_b_minus_a"]["greek_ratio"] == 0.0
    with pytest.raises(TaskEvalError):
        te.parity_summary({}, a, {}, te.score_all(jobs, a))


def test_nothing_is_loaded_at_import():
    src = (ROOT / "src" / "edge_llm" / "compress" / "task_eval.py").read_text(encoding="utf-8")
    assert "llama_server" not in src and "data/private" not in src and "corpora" not in src
