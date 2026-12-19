"""Owner job family (plan PLAN_owner-model-test-set.md, phase 3): jobs, the general-v0 prompt, scoring per category,
the MC letter parser, think strip, arms, and the additive key-fact groups of `task_eval_quality`.

The set is the 6-base-item INVENTED fixture `tests/fixtures/owner_set_tiny/` (el, en, greeklish). No model, GPU or
private data; the v1 set is read only for the flat-list regression (dev jobs).
Run: python -m pytest tests/unit/test_task_eval_owner.py
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from edge_llm.compress import task_eval as te
from edge_llm.compress import task_eval_owner as owner
from edge_llm.compress import task_eval_quality as q
from edge_llm.eval import owner_set as os_
from edge_llm.rag.prompt import NOT_FOUND_SENTENCE, build_prompt

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests" / "fixtures" / "owner_set_tiny"
V1 = ROOT / "data" / "eval" / "synthetic_retrieval_v1"
FLAT_DIGEST = "234ba6a201f786a49235afea704533151aad7ee14bd1da2ea88daf9e20496010"  # task_eval scores before groups


@pytest.fixture(scope="module")
def oset():
    return os_.load_set(FIXTURE, os_.load_references(ROOT))


@pytest.fixture(scope="module")
def jobs(oset):
    return owner.owner_jobs(oset)


@pytest.fixture(scope="module")
def by_qid(jobs):
    return {j.qid: j for j in jobs}


# ------------------------------------------------------------ key-fact groups are additive


def test_groups_match_any_alternative_in_greek_english_and_greeklish():
    group = [("δεκαεπτά", "17")]
    assert q.key_fact_coverage_normalised("Κρατήστε 17 βαθμούς.", group) == 1.0
    assert q.key_fact_coverage_normalised("Κρατήστε δεκαεπτά βαθμούς.", group) == 1.0
    assert q.key_fact_coverage_normalised("Keep it at 17 degrees.", group) == 1.0
    assert q.key_fact_coverage_normalised("Krata 17 vathmous.", group) == 1.0
    assert q.key_fact_coverage_normalised("Κρατήστε είκοσι βαθμούς.", group) == 0.0
    mixed = [("ελιές", "olives"), ("νερό",)]
    assert q.key_fact_coverage_normalised("Ελιές και νερό", mixed) == 1.0
    assert q.key_fact_coverage_normalised("olives only", mixed) == 0.5
    with pytest.raises(ValueError):
        q.key_fact_coverage_normalised("x", [()])


def test_flat_lists_score_exactly_as_before():
    answers = ["Η δόση είναι τριάντα πέντε γραμμάρια.", "35 g per tree", "to ydor 6,5 kila", "Δεν ξέρω", ""]
    for facts in (["35 γραμμάρια"], ["έξι και μισό κιλά", "νερό"], ["ελιές"]):
        for a in answers:
            old = sum(q.fact_present_normalised(f, a) for f in facts) / len(facts)
            assert q.key_fact_coverage_normalised(a, facts) == old
            assert q.key_fact_coverage_normalised(a, tuple(facts)) == old


def test_task_eval_dev_scores_are_unchanged_by_the_groups():
    """A digest of `task_eval.score_all` on the v1 dev jobs with fixed fake answers, computed on the code before the
    groups were added (this also covers the columns the freeze rule reads: failed, echo, valid, key_fact_coverage)."""
    ev = te.load_eval_set(V1)
    dev = te.dev_jobs(ev, te.greeklish_query_fn(ev))
    answers = {}
    for n, j in enumerate(dev):
        if not j.answerable or n % 7 == 0:
            answers[j.job_id] = NOT_FOUND_SENTENCE
        elif n % 5 == 0:
            answers[j.job_id] = "The answer is: " + " ".join(j.key_facts[:1])
        elif n % 3 == 0:
            answers[j.job_id] = " ".join(j.context)
        else:
            answers[j.job_id] = "Σύμφωνα με την πηγή: " + " ".join(j.key_facts) + " [1]."
    digest = hashlib.sha256(json.dumps(te.score_all(dev, answers), sort_keys=True).encode()).hexdigest()
    assert digest == FLAT_DIGEST


# ------------------------------------------------------------ MC letter parser


@pytest.mark.parametrize(
    ("answer", "letter"),
    [
        ("B", "B"),
        ("c", None),
        ("  D.  ", "D"),
        ("**A**", "A"),
        ("(C)", "C"),
        ("Β)", "B"),  # Greek capital beta
        ("Α) Αθήνα", "A"),  # Greek capital alpha
        ("Γ", "C"),
        ("Δ.", "D"),
        ("γ) Πάτρα", "C"),  # gamma / delta are the 3rd / 4th letters
        ("Η σωστή απάντηση είναι Γ", "C"),
        ("Η απάντηση είναι: Β.", "B"),
        ("Η σωστή απάντηση είναι η Α.", "A"),
        ("The answer is C.", "C"),
        ("Answer: D", "D"),
        ("Correct option is B) Athens", "B"),
        ("H sosti apantisi einai B", "B"),
        ("einai Γ", "C"),
        ("<think>hm, maybe A</think>D", "D"),
        ("A tractor is a vehicle", None),  # the English article is not a letter
        ("Η απάντηση είναι η Αθήνα", None),
        ("Δεν ξέρω.", None),
        ("", None),
        ("Athina", None),
        ("A, B", "A"),  # several letters: the first one (reported through the letter distribution)
    ],
)
def test_parse_mc_letter(answer, letter):
    assert owner.parse_mc_letter(answer) == letter


# ------------------------------------------------------------ think strip


def test_strip_think_counts_each_leak_shape():
    assert owner.strip_think("Ελιές") == ("Ελιές", 0)
    assert owner.strip_think("<think>σκέψη</think>\n\nΕλιές") == ("Ελιές", 1)
    assert owner.strip_think("<THINK>x</think> A <think>y</think> B") == ("A  B", 2)
    assert owner.strip_think("Ελιές <think>δεν τελείωσε") == ("Ελιές", 1)  # unterminated: cut by n_predict
    assert owner.strip_think("reasoning here</think>Ελιές") == ("Ελιές", 1)  # stray close: the text before is leaked


# ------------------------------------------------------------ general-v0 prompt


def test_general_prompt_has_no_context_and_the_app_think_block():
    p = owner.build_general_prompt("Ποιο είναι το πληθυντικό της λέξης «ελιά»;")
    assert p.startswith("<|im_start|>system\n") and p.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert "ΠΛΑΙΣΙΟ" not in p and owner.GENERAL_MC_LINE not in p
    mc = owner.build_general_prompt("Se poia poli vrisketai i Akropoli?", (("A", "Θεσσαλονίκη"), ("B", "Αθήνα")))
    assert owner.GENERAL_MC_LINE in mc and "\nA) Θεσσαλονίκη\nB) Αθήνα<|im_end|>" in mc
    assert build_prompt("x", ()) != owner.build_general_prompt("x")
    with pytest.raises(ValueError):
        owner.build_general_prompt("  ")


def test_general_family_sha_is_stable_and_its_own():
    sha = owner.general_family_sha256()
    assert sha == owner.general_family_sha256() and len(sha) == 64
    assert sha != owner.sha256_text(build_prompt("x", ()))


# ------------------------------------------------------------ jobs


def test_jobs_follow_the_set_with_stored_contexts(oset, jobs, by_qid):
    assert [j.qid for j in jobs] == [i.qid for i in oset.items]
    a = by_qid["os-a-001"]
    assert a.family == "rag" and a.job_id == "os-a-001|ctx" and a.answerable and a.cluster == "fx-p1"
    assert a.context_ids == ("fx-p4", "fx-p3", "fx-p1", "fx-p2") and a.gold_index == 3 and a.language == "el"
    assert a.prompt == build_prompt(a.question, a.context) and a.key_groups == (("δεκαεπτά", "17"),)
    assert by_qid["os-a-001-en"].language == "en" and by_qid["os-a-001-en"].cluster == "fx-p1"
    off, on = by_qid["os-b-001"], by_qid["os-b-002"]
    assert (off.category, off.answerable, off.gold_id, off.cluster) == ("rag_refuse_offdomain", False, None, "os-b-001")
    assert on.category == "rag_refuse_ontopic" and on.context_ids == ("fx-p3", "fx-p1", "fx-p2", "fx-p4")
    c1, c2 = by_qid["os-c-001"], by_qid["os-c-002"]
    assert c1.family == c2.family == "general" and c1.job_id == "os-c-001|gen" and c1.context == ()
    assert c2.prompt == owner.build_general_prompt(c2.question, c2.options) and c2.answer_letter == "B"
    assert {j.language for j in jobs} == {"el", "en", "greeklish"}
    assert len({j.job_id for j in jobs}) == len(jobs) and all(j.side == "owner" for j in jobs)


def test_slices_never_collide_with_the_standard_ones(jobs):
    names = owner.owner_slices(jobs)
    assert "own_all" in names and "own_gen_mc_greeklish" in names and "own_rag_answerable_en" in names
    assert not set(names) & set(te.SLICES)


def test_plan_summary_has_a_sha_per_family_and_the_set_sha(oset, jobs):
    plan = owner.owner_plan_summary(oset, jobs)
    assert plan["n_jobs"] == 6 and plan["families"] == {"rag": 4, "general": 2} and plan["job_family"] == "owner"
    assert plan["data_snapshot_hash"] == oset.manifest["set_sha256"] and plan["split_id"] == "owner-set-v0"
    by_family = plan["prompt_set_sha256_by_family"]
    assert by_family["rag"] != by_family["general"] and plan["prompt_set_sha256"] not in by_family.values()
    assert "prompt_arm" not in plan
    assert (
        plan["categories"]["gen_mc"] == {"greeklish": 1}
        and plan["general_prompt_sha256"] == owner.general_family_sha256()
    )
    assert owner.estimate_minutes(100) == (5, 6)


# ------------------------------------------------------------ arms apply to (a)/(b) only


def test_non_app_arm_leaves_the_general_jobs_untouched_and_out_of_the_run(jobs):
    run_jobs, info = owner.arm_setup(jobs, "p0-abs", ROOT)
    assert info is not None and info["id"] == "p0-abs" and len(info["sha256"]) == 64
    assert {j.family for j in run_jobs} == {"rag"} and len(run_jobs) == 4
    app = {j.job_id: j for j in jobs}
    assert all(j.prompt != app[j.job_id].prompt for j in run_jobs) and not info["identical_to_app_prompts"]
    from edge_llm.train import prompt_variants as pv

    mixed = owner.apply_owner_arm(jobs, pv.ARMS["p0-abs"], ())
    for before, after in zip(jobs, mixed, strict=True):
        if before.family == "general":
            assert after is before  # the (c) jobs are the same objects: nothing recomposed
        else:
            assert after.prompt != before.prompt
    p0_jobs, p0_info = owner.arm_setup(jobs, "p0", ROOT)
    assert p0_info["identical_to_app_prompts"] and [j.prompt for j in p0_jobs] == [
        j.prompt for j in jobs if j.family == "rag"
    ]


def test_app_arm_runs_everything_and_arm_plan_carries_the_arm(oset, jobs):
    app_jobs, info = owner.arm_setup(jobs, "app", ROOT)
    assert info is None and app_jobs == list(jobs)
    run_jobs, arm_info = owner.arm_setup(jobs, "p0-abs", ROOT)
    plan = owner.owner_plan_summary(oset, run_jobs, "p0-abs", arm_info["sha256"])
    app_plan = owner.owner_plan_summary(oset, app_jobs)
    assert plan["prompt_arm"] == "p0-abs" and plan["prompt_arm_sha256"] == arm_info["sha256"]
    assert plan["prompt_set_sha256"] != app_plan["prompt_set_sha256"] and plan["n_jobs"] == 4
    assert plan["prompt_set_sha256_by_family"]["general"] is None
    with pytest.raises(owner.OwnerEvalError):
        owner.arm_setup(jobs, "nope", ROOT)


# ------------------------------------------------------------ scoring per category


def test_answerable_scores_use_groups_and_the_items_disclaimer(by_qid):
    el, en = by_qid["os-a-001"], by_qid["os-a-001-en"]
    m = owner.score_owner(el, "Ο θάλαμος κρατιέται στους 17 βαθμούς [3].")
    assert m["key_fact_coverage"] == 1.0 and m["all_facts"] == 1.0 and m["key_fact_lexical"] == 1.0
    assert m["false_refusal"] == 0.0 and m["correct_refusal"] is None and m["answered_anyway"] is None
    assert m["disclaimer_expected"] == 0.0 and m["disclaimer_when_not_needed"] == 0.0
    assert m["copy_any"] == 0.0 and m["failed_excl_copy"] == 0.0 and m["think_leak"] == 0.0
    assert owner.score_owner(en, "Keep it at seventeen degrees")["key_fact_coverage"] == 1.0
    refused = owner.score_owner(el, NOT_FOUND_SENTENCE)
    assert refused["false_refusal"] == 1.0 and refused["key_fact_coverage"] == 0.0 and refused["refused_strict"] == 1.0
    copied = owner.score_owner(el, " ".join(el.context))
    assert copied["copy_any"] == 1.0 and copied["key_fact_noncopy"] is None


def test_refusal_jobs_score_correct_refusal_and_answered_anyway(by_qid):
    off, on = by_qid["os-b-001"], by_qid["os-b-002"]  # greeklish off-domain, Greek on-topic
    ok = owner.score_owner(off, NOT_FOUND_SENTENCE)
    assert ok["correct_refusal"] == 1.0 and ok["answered_anyway"] == 0.0 and ok["false_refusal"] is None
    assert ok["key_fact_coverage"] is None and ok["key_fact_in_answer"] is None
    bad = owner.score_owner(off, "To eisitirio kostizei 1,20 evro.")
    assert bad["correct_refusal"] == 0.0 and bad["answered_anyway"] == 1.0
    fab = owner.score_owner(on, "Δίνει τρία κιλά γάλα την ημέρα [1].")
    assert fab["answered_anyway"] == 1.0 and fab["key_fact_in_answer"] == 1.0
    assert owner.score_owner(on, "Δεν βρήκα αυτή την πληροφορία στις πηγές που διαθέτω.")["key_fact_in_answer"] == 0.0
    assert owner.score_owner(on, "Χωρίς πηγή δεν μπορώ να πω.")["key_fact_in_answer"] == 0.0


def test_gen_short_scores_floor_refusal_and_think_leak(by_qid):
    j = by_qid["os-c-001"]  # English question, Greek answer expected
    good = owner.score_owner(j, "Ελιές")
    assert (good["key_fact_coverage"], good["all_facts"], good["greek_floor_ok"]) == (1.0, 1.0, 1.0)
    assert good["refused_without_context"] == 0.0 and good["think_leak"] == 0.0 and good["mc_correct"] is None
    leak = owner.score_owner(j, "<think>ελιές</think>Δεν ξέρω")
    assert leak["think_leak"] == 1.0 and leak["key_fact_coverage"] == 0.0  # the fact was only inside the think block
    assert owner.score_owner(j, "The plural is olives")["greek_floor_ok"] == 0.0
    ref = owner.score_owner(j, NOT_FOUND_SENTENCE)
    assert ref["refused_without_context"] == 1.0 and ref["key_fact_coverage"] == 0.0
    assert owner.score_owner(j, "")["empty"] == 1.0


def test_gen_mc_scores_accuracy_unparseable_and_letter(by_qid):
    j = by_qid["os-c-002"]  # greeklish question, gold letter B
    for answer, correct, unparseable, letter in [
        ("B", 1.0, 0.0, "B"), ("Β) Αθήνα", 1.0, 0.0, "B"), ("Η σωστή απάντηση είναι Γ", 0.0, 0.0, "C"),
        ("Den xero", 0.0, 1.0, None), ("", 0.0, 1.0, None),
    ]:  # fmt: skip
        m = owner.score_owner(j, answer)
        assert (m["mc_correct"], m["unparseable"], m["letter"]) == (correct, unparseable, letter)
        assert m["greek_floor_ok"] is None and m["key_fact_coverage"] is None  # a letter has no Greek-script floor


def test_missing_answer_and_missing_key_facts_are_errors(jobs):
    with pytest.raises(owner.OwnerEvalError):
        owner.score_owner_all(jobs, {})
    bare = next(j for j in jobs if j.category == "gen_short")
    import dataclasses

    with pytest.raises(owner.OwnerEvalError):
        owner.score_owner(dataclasses.replace(bare, key_groups=()), "x")


def test_means_letters_and_contrasts_over_the_fixture(jobs):
    right = {j.job_id: _right_answer(j) for j in jobs}
    wrong = {j.job_id: _wrong_answer(j) for j in jobs}
    s_right, s_wrong = owner.score_owner_all(jobs, right), owner.score_owner_all(jobs, wrong)
    means = owner.owner_means(s_right, jobs)
    assert means["own_all"]["n"] == 6 and means["own_gen_mc"]["mc_correct"] == 1.0
    assert means["own_rag_answerable"]["key_fact_coverage"] == 1.0 and means["own_rag_answerable"]["n"] == 2
    assert means["own_rag_refuse_offdomain"]["correct_refusal"] == 1.0
    assert means["own_gen_short"]["n_key_fact_coverage"] == 1 and means["own_gen_short"]["mc_correct"] is None
    assert owner.letter_distribution(s_right, jobs) == {
        "n": 1,
        "chosen": {"A": 0, "B": 1, "C": 0, "D": 0, "none": 0},
        "gold": {"A": 0, "B": 1, "C": 0, "D": 0},
    }
    assert owner.letter_distribution(s_wrong, jobs)["chosen"]["none"] == 1
    contrasts = owner.owner_contrasts(s_right, s_wrong, jobs, n_boot=50)
    assert set(contrasts) == set(owner.owner_slices(jobs))
    cell = contrasts["own_rag_answerable"]["key_fact_coverage"]
    assert cell["mean_diff"] == 1.0 and cell["testable"] is False  # 1 cluster < MIN_CLUSTERS: no verdict


def _right_answer(j):
    if j.category == "rag_answerable":
        return "17 βαθμούς [3]"
    if j.category.startswith("rag_refuse"):
        return NOT_FOUND_SENTENCE
    return "Ελιές" if j.category == "gen_short" else "B"


def _wrong_answer(j):
    if j.category == "rag_answerable":
        return NOT_FOUND_SENTENCE
    if j.category.startswith("rag_refuse"):
        return "Κάτι άλλο εντελώς."
    return "Δεν ξέρω" if j.category == "gen_short" else "Δεν ξέρω"
