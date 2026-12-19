"""Pins tools/greeklish_retrieval.py and the synthetic corpus (sizes, ids, gold, metadata, ordering).

Needs nothing (pure Python, offline; no weights, network or phone).
Run: python -m pytest tests/unit/test_greeklish_retrieval.py
"""
import importlib.util
import json
from pathlib import Path

import pytest

from edge_llm.common.report import MetadataError, write_results

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "eval" / "synthetic_retrieval"


def _load_tool():
    spec = importlib.util.spec_from_file_location("greeklish_retrieval_tool", ROOT / "tools" / "greeklish_retrieval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


tool = _load_tool()
PASSAGES = tool.load_jsonl(DATA / "passages.jsonl")
QUESTIONS = tool.load_jsonl(DATA / "questions.jsonl")


def test_corpus_size_and_ids():
    ids = [p["id"] for p in PASSAGES]
    assert len(PASSAGES) >= 60 and len(QUESTIONS) >= 120
    assert len(set(ids)) == len(ids) and all(i.startswith("syn-") for i in ids)
    assert len({q["qid"] for q in QUESTIONS}) == len(QUESTIONS)


def test_every_gold_id_exists_and_covers_passages():
    ids = {p["id"] for p in PASSAGES}
    gold = {g for q in QUESTIONS for g in q["gold"]}
    assert gold <= ids
    assert len(gold) >= 60


def test_corpus_is_greek_text():
    assert all(any("α" <= c.lower() <= "ω" for c in p["text"]) for p in PASSAGES)
    assert all(any("α" <= c.lower() <= "ω" for c in q["question"]) for q in QUESTIONS)


def test_greeklish_version_deterministic_and_latin():
    q = QUESTIONS[0]
    a = tool.greeklish_version(q["question"], "phonetic", 0, q["qid"])
    b = tool.greeklish_version(q["question"], "phonetic", 0, q["qid"])
    assert a == b
    assert not any("α" <= c.lower() <= "ω" for c in a)


@pytest.mark.parametrize(
    "text",
    ["Πότε κλαδεύω την ελιά;", "When do I prune olive trees?", "pote kladevo tin elia", "Πότε kladevo την elia", ""],
)
def test_rank_never_raises_and_returns_known_ids(text):
    from edge_llm.rag.bm25 import BM25Index

    ids = [p["id"] for p in PASSAGES]
    index = BM25Index.build([p["text"] for p in PASSAGES])
    ranked = tool.rank(index, ids, text)
    assert len(ranked) <= tool.K and set(ranked) <= set(ids)


def test_evaluate_small_subset_shape_and_ordering():
    res = tool.evaluate(PASSAGES, QUESTIONS[:24], n_boot=50)
    head = res["headline_round_robin_schemes"]
    rec = head["recall_at_4"]
    assert set(rec) == set(tool.CONDITIONS)
    for v in rec.values():
        lo, hi = v["ci95"]
        assert 0.0 <= lo <= v["value"] <= hi <= 1.0 and v["n"] == 24
    # raw Latin cannot match Greek-script passages
    assert rec["greeklish_unconverted"]["value"] < rec["greeklish_converted"]["value"]
    assert set(res["by_scheme"]) == set(tool.SCHEMES)
    assert "greeklish_converted_minus_unconverted" in head["paired_difference"]


def test_paired_difference_is_zero_for_identical_series():
    d = tool.paired([1.0, 0.0, 1.0, 1.0], [1.0, 0.0, 1.0, 1.0], n_boot=50)
    assert d["value"] == 0.0 and d["ci95"] == [0.0, 0.0]


def test_metadata_satisfies_report_writer_and_labels(tmp_path):
    meta = tool.metadata(DATA / "passages.jsonl", DATA / "questions.jsonl", len(QUESTIONS), len(PASSAGES), 50)
    jp, mp = write_results(tmp_path / "r", {"x": 1}, meta, tool.CAVEATS)
    payload = json.loads(jp.read_text(encoding="utf-8"))
    assert payload["metadata"]["measurement_kind"] == "desktop_proxy"
    text = mp.read_text(encoding="utf-8")
    assert "desktop proxy, not a phone measurement" in payload["label"]
    assert "synthetic corpus, BM25 only" in text


def test_report_writer_still_refuses_missing_metadata(tmp_path):
    meta = tool.metadata(DATA / "passages.jsonl", DATA / "questions.jsonl", 1, 1, 1)
    del meta["os"]
    with pytest.raises(MetadataError):
        write_results(tmp_path / "r", {}, meta)
