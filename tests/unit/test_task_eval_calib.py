"""A5 calibration job families (compress/task_eval_calib.py): wrong retrieval, on-topic loader, gap, comparison.

Synthetic data for the logic (Greek, English and Greeklish questions); the committed v1 set only for the counts
(dev side, 11 clusters x 4 scripts = 44 jobs). No weights, GPU or network.
Run: pytest tests/unit/test_task_eval_calib.py
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import pytest

from edge_llm.compress import task_eval as te
from edge_llm.compress import task_eval_calib as tc
from edge_llm.rag.prompt import NOT_FOUND_SENTENCE, build_prompt

ROOT = Path(__file__).resolve().parents[2]
V1 = ROOT / "data" / "eval" / "synthetic_retrieval_v1"
GREEK_ANSWER = "Χρειάζονται αρσενικά φυτά σε αναλογία ένα προς οκτώ [1]."
Q = {
    "el": "Τι αναλογία αρσενικών φυτών χρειάζεται η ακτινιδιά;",
    "el_informal": "Ρε φίλε, τι αναλογία αρσενικών φυτών θέλει η ακτινιδιά;",
    "en": "What ratio of male plants does the kiwi need?",
    "greeklish": "Ti analogia arsenikon fiton chreiazetai i aktinidia?",
}
PASSAGES = {
    "p0": "Η ακτινιδιά χρειάζεται αρσενικά φυτά σε αναλογία ένα προς οκτώ για καλή επικονίαση.",
    "p1": "Η ακτινιδιά ποτίζεται κάθε πέντε ημέρες το καλοκαίρι και αρσενικά φυτά δεν χρειάζονται εδώ.",
    "p2": "Αναλογία αρσενικών φυτών που χρειάζεται η ακτινιδιά: ένα προς οκτώ φυτά.",  # carries the key fact
    "p3": "Το κλάδεμα της ακτινιδιάς γίνεται τον χειμώνα όταν τα φυτά αναπαύονται.",
    "p4": "Οι αρσενικά ελιές δεν υπάρχουν, αλλά τα φυτά ακτινιδιάς θέλουν λίπασμα την άνοιξη.",
    "p5": "Η ακτινιδιά της δοκιμής διαφορετικής πλευράς χρειάζεται φυτά αρσενικά ακτινιδιάς.",
    "p6": "Το αμπέλι χρειάζεται ψεκασμό δύο φορές τον μήνα.",
}
SIDES = {"p0": "dev", "p1": "dev", "p2": "dev", "p3": "dev", "p4": "dev", "p5": "test", "p6": "dev"}


def make_set(languages=("el", "el_informal", "en", "greeklish")) -> te.EvalSet:
    qs = [
        te.Question(
            qid=f"s-{lang}", text=Q[lang], language=lang, answerable=True, gold_id="p0", cluster="p0",
            key_facts=("ένα προς οκτώ",), side="dev",
        )
        for lang in languages
    ]  # fmt: skip
    qs.append(
        te.Question("s-test", "Τι κάνει το αμπέλι;", "el", True, "p5", "p5", ("αρσενικά",), "test")
    )  # a test-side question: never in a calibration job
    return te.EvalSet(
        passage_ids=tuple(PASSAGES), passage_text=PASSAGES, passage_side=SIDES, questions=tuple(qs),
        split_id=te.SPLIT_ID, snapshot_hash="h" * 64,
    )  # fmt: skip


def rewrite(question: str) -> str:
    """A stand-in for the Greeklish retrieval rewrite: map the Greeklish question to its Greek words."""
    return Q["el"] if question == Q["greeklish"] else question


# ------------------------------------------------------------ wrong retrieval


@pytest.mark.parametrize("lang", ["el", "el_informal", "en", "greeklish"])
def test_wrong_retrieval_excludes_gold_and_key_fact_passages(lang):
    ev = make_set()
    jobs, audit = tc.build_wrong_retrieval_jobs(ev, rewrite)
    job = next(j for j in jobs if j.language == lang)
    assert "p0" not in job.context_ids and job.gold_index is None
    assert "p2" not in job.context_ids  # p2 carries "ένα προς οκτώ": skipped, never in the context
    assert len(job.context_ids) <= tc.N_CONTEXT and job.context_ids
    row = next(a for a in audit if a["qid"] == job.qid)
    assert "p2" in row["skipped_for_key_fact"]


def test_job_shape_is_a_calibration_refusal_job():
    ev = make_set()
    jobs, _ = tc.build_wrong_retrieval_jobs(ev, rewrite)
    assert len(jobs) == 4  # the test-side question is not used
    for j in jobs:
        assert not j.answerable and j.side == "dev" and j.family == tc.WRONG and j.job_id == f"{j.qid}|wrong4"
        assert j.slices == ("calib_wrong4", "calib_all")  # never counted in the standard slices
        assert (
            j.prompt == build_prompt(j.question, j.context)
            and j.prompt_sha256 == hashlib.sha256(j.prompt.encode()).hexdigest()
        )
        assert j.cluster == "p0" and j.question in Q.values()  # the prompt carries the ORIGINAL question


def test_english_question_without_bm25_overlap_uses_the_cluster_greek_question():
    ev = make_set()
    jobs, audit = tc.build_wrong_retrieval_jobs(ev, rewrite)
    en = next(a for a in audit if a["qid"] == "s-en")
    assert en["retrieval_query_source"] == "el_question_of_the_cluster" and en["kept"]
    assert next(a for a in audit if a["qid"] == "s-el")["retrieval_query_source"] == "own"
    assert en["kept"] == next(a for a in audit if a["qid"] == "s-el")["kept"]  # same ranking query


def test_wrong_retrieval_is_deterministic_and_prompt_set_sha_is_separate():
    ev = make_set()
    a, ia = tc.build_wrong_retrieval_jobs(ev, rewrite)
    b, ib = tc.build_wrong_retrieval_jobs(ev, rewrite)
    assert [j.prompt_sha256 for j in a] == [j.prompt_sha256 for j in b] and ia == ib
    plan = tc.calib_plan_summary(ev, a, {"wrong_retrieval_audit": ia, "ontopic": "x"})
    assert plan["n_jobs"] == 4 and plan["families"] == {"wrong4": 4, "ontopic": 0} and plan["clusters"]["wrong4"] == 1
    assert plan["wrong_retrieval_skipped_passages"] >= 4 and plan["job_family"] == "calib"
    standard = te.plan_summary(ev, [])
    assert plan["prompt_set_sha256"] != standard["prompt_set_sha256"]


def test_no_wrong_passage_left_is_an_error():
    ev = make_set()
    only_gold = te.EvalSet(
        ("p0",), {"p0": PASSAGES["p0"]}, {"p0": "dev"}, ev.questions[:1], ev.split_id, ev.snapshot_hash
    )
    with pytest.raises(tc.CalibError, match="no wrong-retrieval passage"):
        tc.build_wrong_retrieval_jobs(only_gold)


def test_a_custom_prompt_composer_is_used():
    ev = make_set()
    jobs, _ = tc.build_wrong_retrieval_jobs(ev, rewrite, prompt_fn=lambda q, c: "ARM|" + build_prompt(q, c))
    assert all(j.prompt.startswith("ARM|") for j in jobs)


def test_v1_dev_gives_44_jobs_in_11_clusters_and_no_key_fact_in_any_context():
    ev = te.load_eval_set(V1)
    jobs, audit = tc.build_wrong_retrieval_jobs(ev, te.greeklish_query_fn(ev))
    assert len(jobs) == 44 and len({j.cluster for j in jobs}) == 11
    assert {j.language for j in jobs} == set(te.LANGUAGES) and all(j.side == "dev" for j in jobs)
    facts = {q.qid: q.key_facts for q in ev.questions}
    for j in jobs:
        assert j.gold_id is None and not any(tc.carries_key_fact(c, facts[j.qid]) for c in j.context)
        assert j.context, f"{j.qid}: empty wrong-retrieval context"
    assert not {j.qid for j in jobs} & {q.qid for q in ev.questions if q.side == "test"}
    assert len(audit) == 44


def test_cluster_is_one_to_one_with_base_question_on_v1_dev():
    """Clusters are gold passages; on v1 dev each Greek base question has its own gold passage (11 = 11), so the
    cluster key equals 'by base question'."""
    ev = te.load_eval_set(V1)
    greek = [q for q in ev.questions if q.side == "dev" and q.answerable and q.language == "el"]
    assert len(greek) == len({q.cluster for q in greek}) == 11


# ------------------------------------------------------------ on-topic loader


def _write_ontopic(directory: Path, rows, **manifest):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / tc.ONTOPIC_FILE
    path.write_bytes(("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n").encode("utf-8"))
    man = {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "author": "agent", "side": "dev",
        "authored_after_dev_results": True, "reviewed_by": "owner",
    } | manifest  # fmt: skip
    (directory / tc.ONTOPIC_MANIFEST).write_text(json.dumps(man), encoding="utf-8")
    return path


ROWS = [
    {"qid": "dx-el", "base_qid": "dx", "language": "el", "question": "Πότε ανθίζει η ακτινιδιά της περιοχής;",
     "topic_passage_id": "p0"},
    {"qid": "dx-en", "base_qid": "dx", "language": "en", "question": "When does the local kiwi vine flower?",
     "topic_passage_id": "p0"},
    {"qid": "dx-gl", "base_qid": "dx", "language": "greeklish", "question": "Pote anthizei i aktinidia tis periochis?",
     "topic_passage_id": "p0"},
]  # fmt: skip


def test_missing_file_is_not_an_error(tmp_path):
    assert tc.load_ontopic(tmp_path) is None
    jobs, info = tc.calib_jobs(make_set(), rewrite, tmp_path)
    assert {j.family for j in jobs} == {tc.WRONG} and "not present" in info["ontopic"]


def test_ontopic_jobs_use_the_topic_passage_and_the_cluster_of_the_passage(tmp_path):
    _write_ontopic(tmp_path, ROWS)
    jobs, info = tc.calib_jobs(make_set(), rewrite, tmp_path)
    on = [j for j in jobs if j.family == tc.ONTOPIC]
    assert [j.language for j in on] == ["el", "en", "greeklish"]
    assert all(j.context_ids == ("p0",) and j.cluster == "p0" and not j.answerable for j in on)
    assert info["ontopic"]["n"] == 3 and info["ontopic"]["reviewed_by"] == "owner"
    assert on[0].slices == ("calib_ontopic", "calib_all")


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"sha256": "0" * 64}, "differs from the sha256"),
        ({"side": "test"}, "side 'dev'"),
        ({"authored_after_dev_results": False}, "side 'dev'"),
        ({"reviewed_by": " "}, "no reviewer"),
    ],
)
def test_ontopic_manifest_is_enforced(tmp_path, kwargs, message):
    _write_ontopic(tmp_path, ROWS, **kwargs)
    with pytest.raises(tc.CalibError, match=message):
        tc.load_ontopic(tmp_path)


def test_ontopic_file_without_manifest_or_columns_is_refused(tmp_path):
    path = _write_ontopic(tmp_path, ROWS)
    (tmp_path / tc.ONTOPIC_MANIFEST).unlink()
    with pytest.raises(tc.CalibError, match="provenance"):
        tc.load_ontopic(tmp_path)
    _write_ontopic(tmp_path, [{"qid": "x", "language": "el"}])
    assert path.is_file()
    with pytest.raises(tc.CalibError, match="lacks"):
        tc.load_ontopic(tmp_path)


def test_ontopic_checks_reject_test_passage_v1_qid_bad_language_and_near_duplicates():
    ev = make_set()
    near = {**ROWS[0], "qid": "dx-dup", "question": Q["el"]}  # Jaccard 1.0 with a v1 question
    problems = tc.check_ontopic_rows(
        [
            {**ROWS[0], "qid": "s-en"},  # qid of the v1 set
            {**ROWS[0], "qid": "dx-t", "topic_passage_id": "p5"},  # test-side passage
            {**ROWS[0], "qid": "dx-l", "language": "fr"},
            near,
        ],
        ev,
        others=["Μια άλλη ερώτηση για έλεγχο"],
    )
    text = "\n".join(problems)
    assert "s-en: duplicate" in text and "p5 is not a dev passage" in text and "language 'fr'" in text
    assert "dx-dup: token Jaccard 1.00" in text and Q["el"] not in text  # names the qid and score, never the text
    assert tc.check_ontopic_rows(ROWS, ev) == []


def test_calib_jobs_refuses_checked_items(tmp_path):
    _write_ontopic(tmp_path, [{**ROWS[0], "question": Q["en"]}])
    with pytest.raises(tc.CalibError, match="rejected"):
        tc.calib_jobs(make_set(), rewrite, tmp_path)


def test_devext_files_are_outside_the_v1_snapshot_and_test_jobs_never_see_them(tmp_path, monkeypatch):
    assert not any("devext" in name or "ontopic" in name for name in te.SNAPSHOT_FILES)
    ev = make_set()
    seen = []
    monkeypatch.setattr(tc, "load_ontopic", lambda d: seen.append(d))
    assert all(j.side == "test" for j in te.test_jobs(ev))
    assert seen == []  # the test-side builder never reaches the loader
    src = (ROOT / "src" / "edge_llm" / "compress" / "task_eval_test_side.py").read_text(encoding="utf-8")
    assert "devext" not in src and "task_eval_calib" not in src


# ------------------------------------------------------------ scoring, gap, comparison


def _scores(jobs, refuse: set[str]):
    return te.score_all(jobs, {j.job_id: NOT_FOUND_SENTENCE if j.qid in refuse else GREEK_ANSWER for j in jobs})


def _gold_jobs(ev):
    return [j for j in te.dev_jobs(ev, rewrite) if j.ctx_mode == "gold"]


def _gold_scores(gold_jobs, refuse: set[str]):
    return te.score_all(
        gold_jobs, {j.job_id: NOT_FOUND_SENTENCE if j.qid in refuse else GREEK_ANSWER for j in gold_jobs}
    )


def _multi_cluster(n_clusters: int = 10):
    """`n_clusters` clusters x 4 scripts, so the bootstrap gate (>= 8 clusters) is satisfied."""
    gold = {}
    jobs, gjobs = [], []
    ev = make_set()
    base, _ = tc.build_wrong_retrieval_jobs(ev, rewrite)
    g0 = _gold_jobs(ev)
    from dataclasses import replace

    for c in range(n_clusters):
        for j in base:
            jobs.append(replace(j, job_id=f"c{c}-{j.job_id}", qid=f"c{c}-{j.qid}", cluster=f"c{c}"))
        for j in g0:
            gjobs.append(replace(j, job_id=f"c{c}-{j.job_id}", qid=f"c{c}-{j.qid}", cluster=f"c{c}"))
    gold["jobs"], gold["gold_jobs"] = jobs, gjobs
    return gold


def test_family_means_and_gap_on_one_cluster():
    ev = make_set()
    jobs, _ = tc.build_wrong_retrieval_jobs(ev, rewrite)
    gjobs = _gold_jobs(ev)
    wrong = _scores(jobs, refuse={"s-el", "s-en", "s-greeklish"})  # refuses 3 of 4 on wrong retrieval
    gold = _gold_scores(gjobs, refuse={"s-el_informal"})  # false refusal 1 of 4 on gold context
    means = tc.family_means(wrong, jobs)
    assert means["calib_wrong4"]["n"] == 4 and means["calib_wrong4"]["correct_refusal"] == 0.75
    assert means["calib_ontopic"]["n"] == 0 and means["calib_ontopic"]["correct_refusal"] is None
    gap = tc.calibration_gap(wrong, jobs, gold, gjobs)
    assert gap["refusal_wrong_retrieval"] == 0.75 and gap["refusal_correct_retrieval"] == 0.25 and gap["gap"] == 0.5
    assert gap["per_cluster"] == {"p0": 0.5} and gap["n_clusters"] == 1


def test_gap_without_shared_clusters_is_an_error():
    ev = make_set()
    jobs, _ = tc.build_wrong_retrieval_jobs(ev, rewrite)
    gjobs = [j for j in _gold_jobs(ev)]
    wrong = _scores(jobs, set())
    from dataclasses import replace

    other = [replace(j, cluster="zzz") for j in gjobs]
    with pytest.raises(tc.CalibError, match="gap is undefined"):
        tc.calibration_gap(wrong, jobs, _gold_scores(other, set()), other)


def test_comparison_is_gated_by_cluster_count_and_signs_are_right():
    one = make_set()
    jobs, _ = tc.build_wrong_retrieval_jobs(one, rewrite)
    gjobs = _gold_jobs(one)
    cfg = {
        "base": tc.ConfigScores(_scores(jobs, set()), _gold_scores(gjobs, set())),
        "sft": tc.ConfigScores(_scores(jobs, {"s-el"}), _gold_scores(gjobs, set())),
    }
    res = tc.build_calib_results(jobs, gjobs, cfg, [("base", "sft")], n_boot=50)
    comp = res["comparisons"][0]
    cr = comp["contrasts"]["calib_wrong4"]["correct_refusal"]
    assert cr["mean_diff"] == 0.25 and cr["testable"] is False and "not testable" in cr["verdict"]  # 1 cluster
    assert comp["gap_contrast"]["testable"] is False and res["families"] == {"wrong4": 4}
    assert res["configs"]["sft"]["gap"]["gap"] == 0.25 and res["configs"]["base"]["gap"]["gap"] == 0.0


def test_comparison_is_testable_with_enough_clusters():
    m = _multi_cluster(10)
    jobs, gjobs = m["jobs"], m["gold_jobs"]
    rng = random.Random(0)
    refused = {j.qid for j in jobs if rng.random() < 0.9}
    cfg = {
        "base": tc.ConfigScores(_scores(jobs, set()), _gold_scores(gjobs, set())),
        "sft": tc.ConfigScores(_scores(jobs, refused), _gold_scores(gjobs, set())),
    }
    res = tc.build_calib_results(jobs, gjobs, cfg, [("base", "sft")], n_boot=200)
    comp = res["comparisons"][0]
    assert comp["contrasts"]["calib_wrong4"]["correct_refusal"]["testable"] is True
    assert comp["gap_contrast"]["testable"] is True and comp["gap_contrast"]["mean_diff"] > 0.5
    assert res["configs"]["sft"]["gap_ci"]["n_clusters"] == 10
    md = tc.render_calib_tables(res)
    assert "sft minus base" in md and "gap [CI]" in md and "| sft |" in md


def test_unknown_pair_is_an_error():
    ev = make_set()
    jobs, _ = tc.build_wrong_retrieval_jobs(ev, rewrite)
    gjobs = _gold_jobs(ev)
    cfg = {"a": tc.ConfigScores(_scores(jobs, set()), _gold_scores(gjobs, set()))}
    with pytest.raises(tc.CalibError, match="without scores"):
        tc.build_calib_results(jobs, gjobs, cfg, [("a", "b")])
