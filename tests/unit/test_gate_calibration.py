"""Pins the pure parts of the not-found gate calibration: score functions, ROC/AUC, threshold sweep and operating
point, cluster bootstrap, grouped split, S4 logistic fit, report assembly, and the Python port of the app's query
transform. All inputs are SYNTHETIC score arrays or invented text; seeded.

Needs nothing (no weights, network or phone). Run: python -m pytest tests/unit/test_gate_calibration.py
The study itself (needs models/embed) is tests/integration/test_gate_calibration_real.py (marker `model`).
"""
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

from edge_llm.eval import gate_report as gr
from edge_llm.eval.gate_study import fit_logistic, grouped_folds, keep_complex_score, s4_scores, split_clusters
from edge_llm.eval.retrieval_metrics import (
    cluster_bootstrap_auc,
    pick_threshold_at_frr,
    roc_auc,
    threshold_sweep,
)
from edge_llm.rag import gate
from edge_llm.text.greeklish import Vocabulary

ROOT = Path(__file__).resolve().parents[2]


def _tool():
    spec = importlib.util.spec_from_file_location("gate_calibration_tool", ROOT / "tools" / "gate_calibration.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


tool = _tool()


# --- gate.py score functions -----------------------------------------------------------------------------------

def test_scores_known_answers():
    """S1 is the max, S2 the margin over the mean of the rest, S3 the population z-score of the max."""
    c = [0.9, 0.7, 0.5]
    assert gate.best_cosine(c) == 0.9
    assert gate.margin(c) == pytest.approx(0.9 - 0.6)
    z = (0.9 - 0.7) / math.sqrt(((0.2) ** 2 + 0 + (0.2) ** 2) / 3)
    assert gate.zscore(c) == pytest.approx(z)


def test_scores_use_only_the_next_19_for_the_margin():
    """With 30 cosines the tail is the next 19, not all 29."""
    c = [1.0] + [0.5] * 19 + [0.0] * 10
    assert gate.margin(c) == pytest.approx(0.5)


@pytest.mark.parametrize("cos", [[], [0.8]])
def test_scores_none_not_zero_when_undefined(cos):
    """No hits or a single hit: S2/S3 are None (never 0.0); S1 of no hits is None."""
    assert gate.margin(cos) is None and gate.zscore(cos) is None
    assert gate.best_cosine(cos) == (cos[0] if cos else None)


def test_zscore_none_for_zero_spread_and_best_over_variants_ignores_none():
    """Constant cosines give no z-score; the best over variants skips variants without a score."""
    assert gate.zscore([0.5, 0.5, 0.5]) is None
    assert gate.best_over_variants([None, 0.2, 0.7]) == 0.7
    assert gate.best_over_variants([None, None]) is None and gate.best_over_variants([]) is None


# --- AUC, sweep, operating point -------------------------------------------------------------------------------

def test_auc_known_values_ties_and_none():
    """Perfect, reversed, all-tied (0.5) and None (= no hit, lowest) scores; empty group gives None."""
    assert roc_auc([0.9, 0.8], [0.1, 0.2]) == 1.0
    assert roc_auc([0.1, 0.2], [0.9, 0.8]) == 0.0
    assert roc_auc([0.5, 0.5], [0.5, 0.5]) == 0.5
    assert roc_auc([0.4, None], [None, 0.3]) == pytest.approx((1 + 1 + 0.5 + 0) / 4)
    assert roc_auc([0.4], [None]) == 1.0 and roc_auc([None], [0.4]) == 0.0
    assert roc_auc([], [0.1]) is None and roc_auc([0.1], []) is None


def test_auc_matches_brute_force_on_seeded_scores():
    """Vectorised AUC equals the O(n*m) definition on seeded data with rounded (tied) values."""
    rng = np.random.default_rng(1)
    a, b = np.round(rng.normal(0.6, 0.2, 60), 1), np.round(rng.normal(0.4, 0.2, 50), 1)
    brute = np.mean([(x > y) + 0.5 * (x == y) for x in a for y in b])
    assert roc_auc(a.tolist(), b.tolist()) == pytest.approx(brute)


def test_threshold_sweep_rates_and_equal_to_threshold_is_accepted():
    """Gate accepts score >= threshold; missing scores are always refused; empty groups give None."""
    rows = threshold_sweep([0.9, 0.5, None], [0.5, 0.2], [0.5, 0.95])
    assert rows[0]["false_reject_rate"] == pytest.approx(1 / 3) and rows[0]["false_accept_rate"] == 0.5
    assert rows[1]["false_reject_rate"] == 1.0 and rows[1]["false_accept_rate"] == 0.0
    assert threshold_sweep([], [0.1], [0.0])[0]["false_reject_rate"] is None


def test_pick_threshold_at_frr():
    """Highest observed in-corpus threshold with FRR <= target; ties and unreachable targets handled."""
    ins = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    outs = [0.05, 0.25, 0.55, 0.85]
    row = pick_threshold_at_frr(ins, outs, 0.2)
    assert row["threshold"] == pytest.approx(0.3) and row["false_reject_rate"] == pytest.approx(0.2)
    assert row["false_accept_rate"] == 0.5
    assert pick_threshold_at_frr(ins, outs, 0.0)["threshold"] == pytest.approx(0.1)
    assert pick_threshold_at_frr([None, None, 0.5], outs, 0.1) is None  # missing scores alone exceed the target
    assert pick_threshold_at_frr([], outs, 0.05) is None
    with pytest.raises(ValueError, match="max_frr"):
        pick_threshold_at_frr(ins, outs, 1.5)


def test_pick_threshold_with_tied_scores_never_exceeds_target():
    """Many identical in-corpus scores: rejecting one of them rejects all, so the target must still hold."""
    row = pick_threshold_at_frr([0.5] * 8 + [0.9, 0.9], [0.1], 0.1)
    assert row["false_reject_rate"] <= 0.1 and row["threshold"] == pytest.approx(0.5)


# --- cluster bootstrap AUC -------------------------------------------------------------------------------------

def _toy(seed=0, n_clusters=12, per=4, gap=0.5):
    rng = np.random.default_rng(seed)
    scores_a, scores_b, ans, cl = [], [], [], []
    for c in range(n_clusters):
        for _ in range(per):
            ans += [True, False]
            cl += [f"p:{c}", f"g:{c}"]
            scores_a += [rng.normal(gap, 0.2), rng.normal(0.0, 0.2)]
            scores_b += [rng.normal(0.0, 1.0), rng.normal(0.0, 1.0)]  # noise
    return {"good": scores_a, "noise": scores_b}, ans, cl


def test_cluster_bootstrap_auc_separates_good_from_noise_and_is_deterministic():
    """Good score: AUC CI above noise; delta CI excludes 0; same seed gives identical output."""
    scores, ans, cl = _toy()
    a = cluster_bootstrap_auc(scores, ans, cl, baseline="noise", n_boot=300, seed=3)
    b = cluster_bootstrap_auc(scores, ans, cl, baseline="noise", n_boot=300, seed=3)
    assert a == b
    assert a["good"]["ci95"][0] > 0.85 and a["noise"]["ci95"][1] < 0.75
    assert a["good"]["delta_vs_baseline"]["excludes_zero"] and a["good"]["delta_vs_baseline"]["delta"] > 0.3
    assert "delta_vs_baseline" not in a["noise"]


def test_cluster_bootstrap_auc_identical_scores_give_zero_delta():
    """A score compared with itself has delta 0 and a CI containing 0."""
    scores, ans, cl = _toy()
    out = cluster_bootstrap_auc({"x": scores["good"], "y": scores["good"]}, ans, cl, baseline="x", n_boot=100)
    d = out["y"]["delta_vs_baseline"]
    assert d["delta"] == 0 and d["ci95"] == [0.0, 0.0] and not d["excludes_zero"]


def test_cluster_bootstrap_auc_errors_and_empty_class():
    """Shared cluster ids, unknown baseline, length mismatch raise; an empty class gives AUC None, no CI."""
    with pytest.raises(ValueError, match="both classes"):
        cluster_bootstrap_auc({"s": [0.1, 0.2]}, [True, False], ["c", "c"])
    with pytest.raises(ValueError, match="baseline"):
        cluster_bootstrap_auc({"s": [0.1]}, [True], ["a"], baseline="zzz")
    with pytest.raises(ValueError, match="same length"):
        cluster_bootstrap_auc({"s": [0.1]}, [True, False], ["a", "b"])
    out = cluster_bootstrap_auc({"s": [0.1, 0.2]}, [True, True], ["a", "b"])
    assert out["s"]["auc"] is None and out["s"]["ci95"] is None


# --- split, folds, logistic ------------------------------------------------------------------------------------

def test_split_clusters_never_straddles_and_is_seeded():
    """Each cluster id maps to exactly one side; both sides non-empty; seed changes the assignment."""
    ids = [f"p:{i}" for i in range(20)] * 3
    a = split_clusters(ids, 0.6, seed=0)
    assert set(a) == set(ids) and set(a.values()) == {"dev", "test"}
    assert sum(v == "dev" for v in a.values()) == 12
    assert a == split_clusters(ids, 0.6, seed=0) and a != split_clusters(ids, 0.6, seed=1)
    assert set(split_clusters(["only"], 0.6).values()) == {"dev"}
    with pytest.raises(ValueError, match="dev_fraction"):
        split_clusters(ids, 1.0)


def test_grouped_folds_keep_clusters_together():
    """All items of a cluster share a fold; every fold is used; too few clusters raise."""
    cl = [f"c{i % 7}" for i in range(40)]
    folds = grouped_folds(cl, 5, seed=2)
    by: dict[str, set[int]] = {}
    for c, f in zip(cl, folds, strict=True):
        by.setdefault(c, set()).add(f)
    assert all(len(v) == 1 for v in by.values()) and set(folds) == set(range(5))
    with pytest.raises(ValueError):
        grouped_folds(["a", "b"], 5)


def test_fit_logistic_recovers_a_separable_direction_and_s4_is_out_of_fold():
    """Positive weight on the informative feature; S4 on dev is out-of-fold (cluster-held-out) and separates."""
    rng = np.random.default_rng(0)
    n = 120
    y = (np.arange(n) % 2).astype(float)
    x = np.column_stack([y * 1.5 + rng.normal(0, 0.5, n), rng.normal(0, 1, n)])
    w, _ = fit_logistic((x - x.mean(0)) / x.std(0), y)
    assert w[0] > 1.0 and abs(w[1]) < w[0]
    cl = [f"c{i // 4}" for i in range(n)]
    dev, test = s4_scores(x, y, cl, x[:30], k=5)
    assert roc_auc(dev[y == 1].tolist(), dev[y == 0].tolist()) > 0.9 and len(test) == 30


def test_keep_complex_score_rule():
    """Both conditions needed: CI lower bound above 0 AND lower FAR than S1; missing numbers mean no."""
    good = {"delta": 0.03, "ci95": [0.01, 0.05], "excludes_zero": True}
    assert keep_complex_score(good, 0.2, 0.7)
    assert not keep_complex_score(good, 0.7, 0.7)  # no FAR gain
    assert not keep_complex_score({"delta": 0.03, "ci95": [-0.01, 0.05], "excludes_zero": False}, 0.2, 0.7)
    assert not keep_complex_score({"delta": -0.05, "ci95": [-0.08, -0.02], "excludes_zero": True}, 0.2, 0.7)
    assert not keep_complex_score(None, 0.2, 0.7) and not keep_complex_score(good, None, 0.7)


# --- report assembly on synthetic records (Greek, informal Greek, English, Greeklish) -----------------------------

TEXTS = {
    "el": "Πότε κλαδεύω την ελιά;", "el_informal": "ποτε κλαδευω την ελια", "en": "When do I prune the olive tree?",
    "greeklish": "pote kladevo tin elia",
}
OFF = {
    "el": "Ποια η πρωτεύουσα της Γαλλίας;", "el_informal": "ποια η πρωτευουσα τησ γαλλιασ",
    "en": "What is the capital of France?", "greeklish": "poia i protevousa tis gallias",
}


def synthetic_records(seed=0, n_in=16, n_out=10):
    """In-corpus S1 ~ 0.87, out ~ 0.80 (compressed high band, like e5), all four scripts, one cluster per passage."""
    rng = np.random.default_rng(seed)
    recs = []
    for i in range(n_in):
        for lang in gr.LANGUAGES:
            s1 = float(rng.normal(0.87, 0.03))
            recs.append({"qid": f"in-{i}-{lang}", "set": "in", "language": lang, "cluster": f"p:{i}",
                         "text": TEXTS[lang], "S1": s1, "S3": (s1 - 0.8) * 50,
                         "S2": s1 - 0.8 + float(rng.normal(0, 0.01)),
                         "bm25": float(rng.uniform(0, 15)), "gold": f"syn-{i:03d}", "kind": "answerable"})
    for j in range(n_out):
        for lang in gr.LANGUAGES:
            s1 = float(rng.normal(0.80, 0.03))
            recs.append({"qid": f"out-{j}-{lang}", "set": "out", "language": lang, "cluster": f"g:{j}",
                         "text": OFF[lang], "S1": s1, "S3": (s1 - 0.8) * 50,
                         "S2": s1 - 0.8 + float(rng.normal(0, 0.01)),
                         "bm25": float(rng.uniform(0, 4)), "gold": None, "kind": "off_domain"})
    return recs


def test_split_records_keeps_clusters_whole_and_both_classes_on_both_sides():
    """No cluster straddles dev/test; each side has both classes."""
    dev, test = gr.split_records(synthetic_records(), 0.6, 0)
    assert not {r["cluster"] for r in dev} & {r["cluster"] for r in test}
    for side in (dev, test):
        assert {r["set"] for r in side} == {"in", "out"}


def test_report_pipeline_on_synthetic_records():
    """End to end on invented scores: dev threshold respects the FRR target, S4 is added, keep rule runs, test
    evaluation reports every score, placeholder 0.3 accepts everything (the compressed-band finding in miniature)."""
    recs = synthetic_records()
    dev, test = gr.split_records(recs, 0.6, 0)
    gr.add_s4(dev, test, 0)
    assert all("S4" in r for r in recs)
    ops = gr.dev_operating_points(dev, 0.05)
    assert all(op["false_reject_rate"] <= 0.05 for op in ops.values())
    auc = gr.auc_report(dev, gr.SCORES, 100, 0)
    sel = gr.select_score(auc, ops)
    assert sel["kept"] in gr.SCORES and set(sel["candidates"]) == {"S2", "S3", "S4"}
    thr = {n: op["threshold"] for n, op in ops.items()}
    out = gr.evaluate_split(test, "S1", thr, 100, 0)
    assert out["placeholder_0.3"]["false_accept_rate"]["value"] == 1.0
    assert out["placeholder_0.3"]["false_reject_rate"]["value"] == 0.0
    assert set(out["chosen_score_per_language"]) == set(gr.LANGUAGES)
    assert out["always_answer"] == {"false_accept_rate": 1.0, "false_reject_rate": 0.0}


def test_band_test_and_distributions_report_the_placeholder_that_never_refuses():
    """Hypothesis check in miniature: 0.3 refuses nothing when every cosine is above it; None stays None."""
    recs = synthetic_records()
    band = gr.band_test(recs)
    assert band["out_of_corpus_refused_by_placeholder"] == 0 and band["in_corpus_refused_by_placeholder"] == 0
    assert band["overlap_of_central_90pct"]["intersection"] is not None
    dist = gr.distributions(recs)
    assert set(dist["S1"]["out"]) == {*gr.LANGUAGES, "all"} and dist["S1"]["in"]["all"]["n"] == 64
    assert gr.dist_stats([]) is None and gr.dist_stats([None]) is None
    assert gr.dist_stats([0.5, None])["n_missing"] == 1


def test_special_items_lists_phone_query_and_watched_gold_with_decisions():
    """The phone query (informal Greek) and syn-002/syn-041 questions appear with scores and per-threshold decisions."""
    recs = synthetic_records()
    recs[-3]["qid"] = tool.PHONE_QID
    watch = {recs[0]["qid"]: "syn-002", recs[4]["qid"]: "syn-041"}
    rows = gr.special_items(recs, {"placeholder_0.3": 0.3, "dev": 0.99}, tool.PHONE_QID, watch)
    assert {r["tag"] for r in rows} == {"phone_query", "syn-002", "syn-041"}
    phone = next(r for r in rows if r["tag"] == "phone_query")
    assert phone["question"] == OFF["el_informal"]
    assert phone["decision"] == {"placeholder_0.3": "answer", "dev": "refuse"}


# --- the Python port of the app query transform ---------------------------------------------------------------

VOCAB = Vocabulary.from_texts(["Η ελιά χρειάζεται κλάδεψη τον χειμώνα.", "Ο δάκος της ελιάς εμφανίζεται το καλοκαίρι."])


@pytest.mark.parametrize(
    "q", ["Πότε κλαδεύω την ελιά;", "ποια η πρωτευουσα τησ γαλλιασ", "When do I prune the olive tree?"]
)
def test_query_variants_greek_informal_and_english_are_unchanged(q):
    """Nothing transliterated: exactly the original (retrieval unchanged), like the Dart transform."""
    assert tool.retrieval_variants(q, VOCAB) == [q]


def test_query_variants_greeklish_first_converted_then_original():
    """Greeklish: a Greek reading first, the original typed text kept as a variant."""
    q = "pote kladevo tin elia"
    out = tool.retrieval_variants(q, VOCAB)
    assert out[-1] == q and len(out) >= 2 and out[0] != q
    assert any(ch in out[0] for ch in "αεηιοω")
    assert len(out) == len(set(out))


def test_far_by_kind_splits_out_of_corpus_false_accepts_by_kind():
    """near-domain / off-domain / chitchat false-accept rates at one threshold; in-corpus rows are ignored."""
    recs = [
        {"set": "out", "kind": "near_domain", "cluster": f"g:n{i}", "S2": s} for i, s in enumerate([0.5, 0.5, 0.0, 0.0])
    ] + [
        {"set": "out", "kind": "off_domain", "cluster": f"g:o{i}", "S2": s} for i, s in enumerate([0.5, 0.0])
    ] + [
        {"set": "out", "kind": "chitchat", "cluster": "g:c0", "S2": None},
        {"set": "in", "kind": "answerable", "cluster": "p:x", "S2": 0.9},
    ]
    out = gr.far_by_kind(recs, "S2", 0.1, n_boot=50, seed=0)
    assert out["threshold"] == 0.1
    assert (out["near_domain"]["value"], out["near_domain"]["n"]) == (0.5, 4)
    assert (out["off_domain"]["value"], out["off_domain"]["n"]) == (0.5, 2)
    assert (out["chitchat"]["value"], out["chitchat"]["n"]) == (0.0, 1)  # no score = refused
