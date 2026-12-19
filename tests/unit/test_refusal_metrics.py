"""Pins the deterministic refusal-study metrics and paired contrasts (edge_llm.eval.refusal_metrics) and the pure
job-building helpers of tools/refusal_study.py. Pure: no model, no network.
Run: pytest tests/unit/test_refusal_metrics.py.
"""

import sys
from pathlib import Path

import pytest

from edge_llm.eval import refusal_metrics as rm
from edge_llm.rag.prompt import NOT_FOUND_SENTENCE

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import refusal_study as rs  # noqa: E402

GOLD = "Ο δάκος της ελιάς εμφανίζεται συνήθως το καλοκαίρι. Οι παγίδες με φερομόνη βοηθούν στην καταγραφή."


def test_citations_extraction():
    assert rm.citations("Ο δάκος [1] και [2], ξανά [1]. Ref [x] [12345]") == [1, 2, 1]


@pytest.mark.parametrize(
    "answer,refused",
    [
        (NOT_FOUND_SENTENCE, 1.0),
        (NOT_FOUND_SENTENCE.upper(), 1.0),  # accent/case folded
        ("Δεν βρήκα αυτή την πληροφορία στις πηγές.", 0.0),  # partial sentence: not the strict marker
        ("Ο δάκος εμφανίζεται το καλοκαίρι [1].", 0.0),
        ("I could not find it", 0.0),
        ("Den vrika tin pliroforia", 0.0),
    ],
)
def test_strict_refusal(answer, refused):
    assert rm.answer_metrics(answer, [GOLD], GOLD, 1)["refused"] == refused


@pytest.mark.parametrize(
    "answer", ["Δεν βρήκα αυτή την πληροφορία στις πηγές.", "I could not find it", "Den vrika tin pliroforia"]
)
def test_broad_refusal_greek_english_greeklish(answer):
    assert rm.answer_metrics(answer, [GOLD], GOLD, 1)["refused_broad"] == 1.0


def test_citation_validity_points_at_gold_index():
    m = rm.answer_metrics("Εμφανίζεται το καλοκαίρι [2] και [2], όχι [1].", [GOLD, GOLD], GOLD, 2)
    assert m["citation_valid"] == pytest.approx(2 / 3)
    assert rm.answer_metrics("χωρίς παραπομπή", [GOLD], GOLD, 1)["citation_valid"] is None
    assert rm.answer_metrics("x [1]", [GOLD], GOLD, None)["citation_valid"] == 0.0  # gold not in context
    assert rm.answer_metrics("x [1]", [GOLD], None, None)["citation_valid"] is None  # out-of-corpus: no gold


def test_overlap_greek_ratio_dump_and_degenerate():
    copy = rm.answer_metrics(GOLD, [GOLD], GOLD, 1)
    assert copy["overlap_gold"] == pytest.approx(1.0) and copy["greek_ratio"] > 0.95
    assert rm.answer_metrics("the olive fly appears in summer", [GOLD], GOLD, 1)["greek_ratio"] == 0.0
    assert rm.answer_metrics("", [GOLD], GOLD, 1)["overlap_gold"] is None
    loop = rm.answer_metrics("το φυτό " * 12, [GOLD], GOLD, 1)
    assert loop["degenerate"] == 1.0 and copy["degenerate"] == 0.0
    long_ctx = " ".join(f"λέξη{i}" for i in range(30))
    assert rm.answer_metrics(long_ctx, [long_ctx], None, None)["context_dump"] == 1.0


def _rows(vals):
    return {f"q{i}": {"refused": v} for i, v in enumerate(vals)}


def test_contrast_excludes_zero_only_for_a_real_clustered_difference():
    ids = [f"q{i}" for i in range(40)]
    clusters = {i: f"p{n // 2}" for n, i in enumerate(ids)}
    a, b = _rows([1.0] * 40), _rows([0.0] * 40)
    hi = rm.contrast(a, b, "refused", clusters, n_boot=500)
    assert hi["excludes_zero"] and hi["verdict"] == "a higher than b"
    same = rm.contrast(_rows([1.0, 0.0] * 20), _rows([0.0, 1.0] * 20), "refused", clusters, n_boot=500)
    assert not same["excludes_zero"] and same["verdict"] == "not distinguishable at this n"
    assert rm.contrast(a, {}, "refused", clusters)["verdict"].startswith("not computable")


def test_contrast_drops_undefined_pairs():
    a = {"q0": {"m": 1.0}, "q1": {"m": None}, "q2": {"m": 0.0}}
    b = {"q0": {"m": 0.0}, "q1": {"m": 1.0}, "q2": {"m": 0.0}}
    res = rm.contrast(a, b, "m", {"q0": "p0", "q1": "p1", "q2": "p2"}, n_boot=100)
    assert res["n"] == 2


def test_jobs_cover_matrix_and_prompts_differ_only_in_rule_four():
    from edge_llm.rag import prompt as P

    sample = [
        {
            "qid": "a-el",
            "text": "Πότε εμφανίζεται ο δάκος;",
            "set": "in",
            "language": "el",
            "gold": "syn-002",
            "cluster": "p:syn-002",
            "top4": ["syn-001", "syn-002", "syn-003", "syn-004"],
        },
        {
            "qid": "a-gl",
            "text": "Pote emfanizetai o dakos?",
            "set": "in",
            "language": "greeklish",
            "gold": "syn-002",
            "cluster": "p:syn-002",
            "top4": ["syn-002", "syn-001", "syn-003", "syn-004"],
        },
        {
            "qid": "o-en",
            "text": "What is the capital of France?",
            "set": "out",
            "language": "en",
            "gold": None,
            "cluster": "g:geo",
            "top4": ["syn-001", "syn-002", "syn-003", "syn-004"],
        },
    ]
    jobs = rs.make_jobs(sample)
    assert len(jobs) == 2 * (
        2 * 2 * 2 + 2
    )  # models x (answerable: 2 items x 2 ctx x 2 prompts; ooc: 1 item x 2 prompts)
    assert len({j["key"] for j in jobs}) == len(jobs)
    cur = next(j for j in jobs if j["key"] == "qwen3-0.6b|top4|current|o-en")
    soft = next(j for j in jobs if j["key"] == "qwen3-0.6b|top4|softened|o-en")
    assert not any(j["context"] == "gold" and not j["answerable"] for j in jobs)
    a, b = cur["prompt"].split("\n"), soft["prompt"].split("\n")
    assert [i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y] == [
        4
    ]  # system line 4 (after the <|im_start|> line)
    assert cur["prompt"] == P.build_prompt(sample[2]["text"], [rs.passages()[i] for i in sample[2]["top4"]], "qwen3")
    assert [j["context_ids"] for j in jobs if j["key"] == "qwen3-1.7b|gold|current|a-gl"] == [["syn-002"]]
