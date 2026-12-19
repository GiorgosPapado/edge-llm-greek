"""Key facts for the INVENTED retrieval questions (data/eval/synthetic_retrieval/key_facts.jsonl).

Needs nothing (no weights, network or phone). Every fact must be found by answer_metrics.fact_present in its gold
passage and be absent from at least 90% of the other passages (discriminative). Greek, English and Greeklish
questions all carry facts; the Greek facts are matched against the Greek gold passage.
"""

import json
from collections import Counter
from pathlib import Path

import pytest

from edge_llm.eval.answer_metrics import fact_present
from edge_llm.text.normalize import detect_script, normalize

SYN = Path(__file__).resolve().parents[2] / "data" / "eval" / "synthetic_retrieval"
LANGS = ("el", "el_informal", "en", "greeklish")


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


@pytest.fixture(scope="module")
def passages() -> dict[str, str]:
    return {p["id"]: p["text"] for p in _jsonl(SYN / "passages.jsonl")}


@pytest.fixture(scope="module")
def rows() -> list[dict]:
    return _jsonl(SYN / "key_facts.jsonl")


def test_every_answerable_question_has_one_to_three_facts(rows):
    qids = {q["qid"] for q in _jsonl(SYN / "questions.jsonl")}
    qids |= {q["qid"] for q in _jsonl(SYN / "questions_en.jsonl")}
    qids |= {q["qid"] for q in _jsonl(SYN / "questions_el_informal.jsonl")}
    qids |= {q["qid"] + "-gl" for q in _jsonl(SYN / "questions.jsonl")}  # greeklish is rule-generated at load time
    assert {r["qid"] for r in rows} == qids
    assert len({r["qid"] for r in rows}) == len(rows)
    for r in rows:
        assert 1 <= len(r["key_facts"]) <= 3, r["qid"]
        assert len(set(r["key_facts"])) == len(r["key_facts"]), r["qid"]


def test_language_mix_is_kept(rows):
    got = Counter(r["language"] for r in rows)
    assert set(got) == set(LANGS)
    assert got == {"el": 128, "el_informal": 128, "greeklish": 128, "en": 40}


def test_gold_matches_the_question_files(rows):
    gold = {}
    for name in ("questions.jsonl", "questions_en.jsonl", "questions_el_informal.jsonl"):
        gold.update({q["qid"]: q["gold"] for q in _jsonl(SYN / name)})
    for q in _jsonl(SYN / "questions.jsonl"):
        gold[q["qid"] + "-gl"] = q["gold"]
    for r in rows:
        assert r["gold"] == gold[r["qid"]], r["qid"]


def test_every_fact_is_a_substring_and_found_by_fact_present(rows, passages):
    for r in rows:
        text = passages[r["gold"][0]]
        for f in r["key_facts"]:
            assert f == f.strip() and f, (r["qid"], f)
            assert f in text, (r["qid"], f)  # literal Unicode substring
            assert normalize(f) in normalize(text), (r["qid"], f)
            assert fact_present(f, text), (r["qid"], f)


def test_facts_are_discriminative(rows, passages):
    """Each distinct fact is found in at most 10% of the passages other than its gold one."""
    seen: dict[tuple[str, str], int] = {}
    for r in rows:
        gold = r["gold"][0]
        for f in r["key_facts"]:
            if (gold, f) in seen:
                continue
            others = [t for pid, t in passages.items() if pid != gold]
            seen[(gold, f)] = sum(fact_present(f, t) for t in others)
            assert seen[(gold, f)] <= 0.1 * len(others), (r["qid"], f, seen[(gold, f)])


def test_greek_facts_in_greek_passages_and_greeklish_points_at_greek(rows, passages):
    assert all(detect_script(t) == "greek" for t in passages.values())
    greeklish = [r for r in rows if r["language"] == "greeklish"]
    assert greeklish
    for r in greeklish:
        assert r["base_qid"] + "-gl" == r["qid"]
        assert all(detect_script(f) == "greek" for f in r["key_facts"]), r["qid"]  # Latin-letter question, Greek fact


def test_en_and_informal_variants_share_facts_with_their_base(rows):
    by = {r["qid"]: r for r in rows}
    for r in rows:
        if r["language"] in ("el_informal", "greeklish"):
            assert r["key_facts"] == by[r["base_qid"]]["key_facts"]
    assert any(r["language"] == "en" for r in rows)
