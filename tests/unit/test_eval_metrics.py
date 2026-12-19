"""Offline tests for retrieval/answer/judge metrics. Greek, English and Greeklish cases; data is synthetic."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from edge_llm.eval.answer_metrics import (
    AnswerRecord,
    citation_validity,
    cluster_bootstrap_ci,
    evaluate_answers,
    fact_present,
    fact_present_loose,
    greek_script_ratio,
    is_not_found,
    key_fact_coverage,
    not_found_precision_recall,
    paired_bootstrap,
)  # fmt: skip
from edge_llm.eval.judge import cohens_kappa, inconsistency_rate, judge_pair_swapped, kappa_report, verdict_breakdown
from edge_llm.eval.retrieval_metrics import evaluate_retrieval, false_accept_rate, recall_at_k, reciprocal_rank
from edge_llm.eval.schema import load_items

SAMPLE = Path(__file__).resolve().parents[2] / "data" / "eval" / "golden.v0.sample.jsonl"


def test_sample_valid_and_synthetic():
    items = load_items(SAMPLE)
    assert 0 < len(items) <= 12
    assert all(i.id.startswith("syn-") and i.source_doc_id.startswith("synthetic-") for i in items)
    langs = {"el": any("Σ" in i.question or "σ" in i.question for i in items)}
    assert langs["el"] and any(i.question.isascii() for i in items)  # Greek and Latin/Greeklish present


def test_retrieval_basic():
    assert recall_at_k(["a", "b", "c"], ["b", "z"], 2) == 0.5
    assert recall_at_k(["a"], ["a"], 1) == 1.0
    assert reciprocal_rank(["x", "y", "g"], ["g"]) == pytest.approx(1 / 3)
    assert reciprocal_rank(["x"], ["g"]) == 0.0
    with pytest.raises(ValueError):
        recall_at_k(["a"], [], 1)
    with pytest.raises(ValueError):
        recall_at_k(["a"], ["a"], 0)


def test_retrieval_aggregate_skips_unanswerable():
    gold = {"q1": ["c1"], "q2": ["c2"], "q3": []}
    res = evaluate_retrieval({"q1": ["c1"], "q2": ["x", "c2"], "q3": ["c9"]}, gold, ks=(1, 2))
    assert res["recall@1"]["n"] == 2 and res["recall@1"]["mean"] == 0.5
    assert res["recall@2"]["mean"] == 1.0
    assert res["mrr"]["mean"] == pytest.approx(0.75)
    assert res["mrr"]["lower"] <= res["mrr"]["mean"] <= res["mrr"]["upper"]


@pytest.mark.parametrize(
    "fact,answer,expected",
    [
        ("Βάθος σποράς 3-4 εκατοστά", "Το βαθος σποράς είναι 3-4 ΕΚΑΤΟΣΤΑ.", True),  # accent/case fold
        ("Δάκος της ελιάς", "Ο δακος ΕΛΙΑΣ προσβάλλει τον καρπό", False),  # missing 'της' token
        ("Δάκος της ελιάς", "Προσβολή από δάκο της ελιάς", False),  # inflected 'δάκο' is not matched: documented limit
        ("12 έως 15 kg άζωτο", "Χρειάζονται 15 kg άζωτο", False),
        ("20 working days", "The employee gets 20 Working Days of leave", True),
        ("40 ores", "Douleia 40 ORES ti vdomada", True),  # Greeklish passes through
    ],
)
def test_fact_present(fact, answer, expected):
    assert fact_present(fact, answer) is expected


def test_key_fact_coverage():
    facts = ["Σπορά Οκτώβριο έως Νοέμβριο", "Βάθος σποράς 3-4 εκατοστά"]
    assert key_fact_coverage("Σπορά Οκτώβριο έως Νοέμβριο, βάθος σποράς 3-4 εκατοστά.", facts) == 1.0
    assert key_fact_coverage("Σπορά Οκτώβριο έως Νοέμβριο.", facts) == 0.5
    with pytest.raises(ValueError):
        key_fact_coverage("x", [])


def test_citation_validity():
    corpus = {"c1", "c2", "c3"}
    assert citation_validity([], ["c1"], corpus) is None
    assert citation_validity(["c1", "c2"], ["c1"], corpus) == 0.5  # c2 not retrieved
    assert citation_validity(["c1", "zz"], ["c1", "zz"], corpus) == 0.5  # zz not in corpus


def test_greek_ratio_and_not_found():
    assert greek_script_ratio("Η σπορά γίνεται τον Οκτώβριο") == 1.0
    assert greek_script_ratio("Sowing happens in October") == 0.0
    assert greek_script_ratio("Den brika") == 0.0  # Greeklish answers fail the Greek guard
    assert is_not_found("Δεν βρήκα πληροφορία για αυτό στα έγγραφα.")
    assert is_not_found("ΔΕΝ ΒΡΗΚΑ τίποτα")
    assert is_not_found("The answer was not found in the sources")
    assert is_not_found("Den brika tipota")
    assert not is_not_found("Η δόση είναι 5 kg")


def test_not_found_precision_recall():
    r = not_found_precision_recall([True, True, False, False], [True, False, True, False])
    assert r["precision"] == 0.5 and r["recall"] == 0.5
    r = not_found_precision_recall([False, False], [False, False])
    assert r["precision"] is None and r["recall"] is None  # zero denominators are not silently 0
    with pytest.raises(ValueError):
        not_found_precision_recall([True], [True, False])


def test_evaluate_answers():
    recs = [
        AnswerRecord(
            "a", "Σπορά Οκτώβριο έως Νοέμβριο [c1]", True, ("Σπορά Οκτώβριο έως Νοέμβριο", "Βάθος"), ("c1",), ("c1",)
        ),
        AnswerRecord("b", "Sowing in October", True, ("October", "depth"), ("c9",), ("c1",)),
        AnswerRecord("c", "Δεν βρήκα σχετική πληροφορία.", False),
    ]
    res = evaluate_answers(recs, {"c1"})
    assert res["key_fact_coverage"]["n"] == 2 and res["key_fact_coverage"]["mean"] == pytest.approx(0.5)
    assert res["citation_validity"]["mean"] == 0.5
    assert res["greek_ok_share"]["mean"] == pytest.approx(2 / 3)
    assert res["not_found"]["recall"] == 1.0 and res["not_found"]["precision"] == 1.0
    with pytest.raises(ValueError):
        evaluate_answers([], set())


def _biased_first(_q, a, _b):
    return "A"  # always prefers position A


def _length(_q, a, b):
    return "A" if len(a) > len(b) else "B" if len(b) > len(a) else "tie"


def test_judge_swap():
    v = judge_pair_swapped(_biased_first, "Ερώτηση;", "απάντηση 1", "απάντηση 2")
    assert v.winner == "inconsistent"
    v = judge_pair_swapped(_length, "Question?", "short", "much longer answer")
    assert v.winner == "second"
    v = judge_pair_swapped(_length, "Ερώτηση;", "longer one", "x")
    assert v.winner == "first"
    assert inconsistency_rate([v, judge_pair_swapped(_biased_first, "q", "a", "b")]) == 0.5
    with pytest.raises(ValueError):
        judge_pair_swapped(lambda *_: "maybe", "q", "a", "b")


def test_cohens_kappa():
    assert cohens_kappa(["correct", "wrong", "missing"], ["correct", "wrong", "missing"]) == 1.0
    a = ["y", "y", "n", "n"]
    b = ["y", "n", "n", "y"]
    assert cohens_kappa(a, b) == pytest.approx(0.0)
    assert cohens_kappa(["y", "y", "n", "n"], ["n", "n", "y", "y"]) == pytest.approx(-1.0)
    with pytest.raises(ValueError):
        cohens_kappa(["a"], [])


@pytest.mark.parametrize(
    "fact,answer,bounded,loose",
    [
        ("12 kg άζωτο", "12 μέρες πριν, και αργότερα σε άλλο χωράφι kg ... άζωτο", False, True),  # scattered
        ("12 kg άζωτο", "Δώστε 12 ΚΙΛΑ kg άζωτο", True, True),  # in order within slack
        ("12 kg azoto", "azoto kg 12", False, True),  # order matters in bounded mode
        ("40 ores", "Douleia 40 ores", True, True),  # Greeklish
        ("20 working days", "leave: 20 days of which working", False, True),
    ],
)
def test_bounded_vs_loose(fact, answer, bounded, loose):
    assert fact_present(fact, answer) is bounded
    assert fact_present_loose(fact, answer) is loose


def test_not_found_word_boundary_and_key_facts():
    assert not is_not_found("Το δεν βρηκαμε ΔΕΝ")  # 'δεν βρηκα' must not match inside 'δεν βρηκαμε'
    assert not is_not_found("We cannot say whether it was not foundational")
    assert is_not_found("Answer: (not found).")
    assert is_not_found("Δεν βρήκα, όμως: σπορά τον Οκτώβριο") is True
    # answer that contains the key facts is not a not-found
    assert not is_not_found("Δεν βρήκα άλλα, αλλά η σπορά γίνεται τον Οκτώβριο", key_facts=["σπορά τον Οκτώβριο"])
    assert is_not_found("Den brika tipota", key_facts=["spora"])


def test_cited_rate_and_clusters_in_evaluate():
    recs = [
        AnswerRecord("a", "Σπορά Οκτώβριο [c1]", True, ("Σπορά Οκτώβριο",), ("c1",), ("c1",), "d1"),
        AnswerRecord("b", "Sowing in October", True, ("October",), (), ("c1",), "d1"),
        AnswerRecord("c", "Spora ton Oktovrio", True, ("Oktovrio",), ("c1",), ("c1",), "d2"),
        AnswerRecord("d", "Δεν βρήκα πληροφορία.", False, (), (), (), "d3"),
    ]
    res = evaluate_answers(recs, {"c1"})
    assert res["cited_answer_rate"]["mean"] == pytest.approx(2 / 3)
    assert res["citation_validity"]["n"] == 2 and res["bootstrap_unit"] == "item"
    assert res["key_fact_coverage_loose"]["mean"] >= res["key_fact_coverage"]["mean"]
    cl = evaluate_answers(recs, {"c1"}, cluster_by_doc=True)
    assert cl["bootstrap_unit"] == "source_doc"
    with pytest.raises(ValueError, match="source_doc_id"):
        evaluate_answers([AnswerRecord("a", "x", True, ("x",))], set(), cluster_by_doc=True)


def test_cluster_bootstrap_wider_than_item_for_correlated_data():
    vals = [1.0] * 10 + [0.0] * 10
    clusters = ["d1"] * 10 + ["d2"] * 10
    _, lo_i, hi_i = cluster_bootstrap_ci(vals, None, seed=1)
    _, lo_c, hi_c = cluster_bootstrap_ci(vals, clusters, seed=1)
    assert hi_c - lo_c > hi_i - lo_i
    assert cluster_bootstrap_ci([1.0, 0.0], ["x", "x"]) == (0.5, 0.5, 0.5)  # one cluster: degenerate
    assert cluster_bootstrap_ci(vals, clusters, seed=1) == cluster_bootstrap_ci(vals, clusters, seed=1)
    with pytest.raises(ValueError):
        cluster_bootstrap_ci(vals, clusters[:3])


def test_paired_bootstrap():
    a = [0.9, 0.8, 0.7, 0.9, 0.8, 0.9, 0.7, 0.8]
    b = [x - 0.1 for x in a]
    r = paired_bootstrap(a, b, seed=2)
    assert r["mean_diff"] == pytest.approx(0.1) and r["excludes_zero"] is True and r["n"] == 8
    assert paired_bootstrap(a, a)["excludes_zero"] is False
    with pytest.raises(ValueError):
        paired_bootstrap([1.0], [1.0, 2.0])


def test_retrieval_ids_must_match_gold():
    gold = {"q1": ["c1"], "q2": []}
    with pytest.raises(ValueError, match="missing rankings"):
        evaluate_retrieval({"q2": []}, gold, ks=(1,))
    with pytest.raises(ValueError, match="unknown rankings"):
        evaluate_retrieval({"q1": ["c1"], "q2": [], "zz": ["c1"]}, gold, ks=(1,))


def test_false_accept_rate_and_gate_in_evaluate():
    gold = {"a": ["c1"], "b": ["c2"], "u1": [], "u2": [], "u3": []}
    scores = {"a": 0.9, "b": 0.2, "u1": 0.5, "u2": 0.1, "u3": None}
    r = false_accept_rate(scores, gold, 0.3)
    assert r["false_accept_rate"] == pytest.approx(1 / 3) and r["n_unanswerable"] == 3
    assert r["false_reject_rate"] == 0.5
    assert false_accept_rate({"a": 1.0}, {"a": ["c"]}, 0.3)["false_accept_rate"] is None
    with pytest.raises(ValueError, match="gate score"):
        false_accept_rate({"a": 0.9}, gold, 0.3)
    rankings = {k: list(v) for k, v in gold.items()}
    res = evaluate_retrieval(rankings, gold, ks=(1,), best_scores=scores, gate_threshold=0.3)
    assert res["gate"]["n_false_accept"] == 1
    with pytest.raises(ValueError, match="go together"):
        evaluate_retrieval(rankings, gold, ks=(1,), best_scores=scores)


def test_kappa_degenerate_is_nan_not_perfect():
    assert math.isnan(cohens_kappa(["y", "y", "y"], ["y", "y", "y"]))
    rep = kappa_report(["ok", "ok"], ["ok", "ok"])
    assert rep["degenerate"] is True and rep["observed_agreement"] == 1.0 and rep["n_labels"] == 1
    rep = kappa_report(["a", "b"], ["a", "b"])
    assert rep["degenerate"] is False and rep["kappa"] == 1.0


def test_verdict_breakdown_separates_ties_and_inconsistent():
    def tie(*_):
        return "tie"

    vs = [
        judge_pair_swapped(tie, "q", "a", "b"),
        judge_pair_swapped(_biased_first, "Ερώτηση;", "a", "b"),
        judge_pair_swapped(_length, "psekasmos?", "long answer", "x"),
        judge_pair_swapped(_length, "q", "x", "long answer"),
    ]
    r = verdict_breakdown(vs)
    assert (r["tie"], r["inconsistent"], r["first"], r["second"]) == (1, 1, 1, 1)
    assert r["tie_rate"] == 0.25 and r["inconsistent_rate"] == 0.25
    with pytest.raises(ValueError):
        verdict_breakdown([])
