"""Eval schema validation and document-grouped splits, on synthetic items."""
import json

import pytest
from pydantic import ValidationError

from edge_llm.eval.schema import EvalItem, load_items, unresolved_gold_chunks
from edge_llm.eval.splits import SplitError, assert_no_document_overlap, split_by_document


def item(i, doc, **kw):
    """Synthetic answerable item (Greek / English / Greeklish questions are exercised in test_question_languages)."""
    base = dict(id=f"q{i}", domain="agro", question="Πότε κλαδεύεται η ελιά;", type="factual", answerable=True,
                gold_chunk_ids=[f"{doc}#0"], key_facts=["χειμώνας", "μετά τον παγετό"], source_doc_id=doc)
    base.update(kw)
    return EvalItem(**base)


def test_valid_item_and_question_languages():
    """The schema is language-agnostic: Greek, English and Greeklish questions all validate."""
    for q in ("Πότε κλαδεύεται η ελιά;", "When is the olive pruned?", "Pote klathevetai i elia?"):
        assert item(1, "d1", question=q).question == q


@pytest.mark.parametrize(
    "kw",
    [
        dict(key_facts=["one"]),  # too few
        dict(key_facts=list("abcdef")),  # too many
        dict(gold_chunk_ids=[]),  # answerable without gold
        dict(question="  "),
        dict(origin="llm_draft"),  # not human reviewed
        dict(answerable=False),  # unanswerable but carries facts
        dict(extra_field=1),
        dict(gold_spans=[{"chunk_id": "other", "start": 0, "end": 5}]),
        dict(gold_spans=[{"chunk_id": "d1#0", "start": 5, "end": 5}]),
    ],
)
def test_invalid_items_rejected(kw):
    """Each broken item is rejected."""
    with pytest.raises(ValidationError):
        item(1, "d1", **kw)


def test_unanswerable_item_valid():
    """Unanswerable items have no facts or gold chunks."""
    it = item(2, "d1", answerable=False, type="unanswerable", key_facts=[], gold_chunk_ids=[])
    assert not it.answerable


def test_load_items_and_unresolved(tmp_path):
    """JSONL loads, duplicates fail, unresolved gold chunks are listed."""
    a, b = item(1, "d1"), item(2, "d2")
    p = tmp_path / "g.jsonl"
    p.write_text("\n".join(json.dumps(i.model_dump(mode="json"), ensure_ascii=False) for i in (a, b)), encoding="utf-8")
    items = load_items(p)
    assert unresolved_gold_chunks(items, {"d1#0"}) == ["q2:d2#0"]
    p.write_text(p.read_text(encoding="utf-8") + "\n" + json.dumps(a.model_dump(mode="json")), encoding="utf-8")
    with pytest.raises(ValueError):
        load_items(p)


def make_items(n_docs=10, per_doc=4):
    """n_docs documents with per_doc questions each; agro docs share topics in pairs."""
    return [item(f"{d}_{k}", f"doc{d}", topic=f"t{d // 2}") for d in range(n_docs) for k in range(per_doc)]


def test_split_no_overlap_deterministic_and_fraction():
    """No document in both splits; same seed gives the same split; dev is about 60%."""
    items = make_items()
    s1 = split_by_document(items, 0.6, seed=7)
    assert s1 == split_by_document(items, 0.6, seed=7)
    assert_no_document_overlap(items, s1)
    assert 0.5 <= len(s1["dev"]) / len(items) <= 0.8 and s1["test"]
    assert any(split_by_document(items, 0.6, seed=k) != s1 for k in range(10))  # the seed matters


def test_split_keeps_topic_groups_together():
    """Agro documents sharing a topic land on the same side."""
    items = make_items()
    s = split_by_document(items, 0.6, seed=3)
    side = {i: "dev" for i in s["dev"]} | {i: "test" for i in s["test"]}
    for it in items:
        mate = next(o for o in items if o.topic == it.topic and o.source_doc_id != it.source_doc_id)
        assert side[it.id] == side[mate.id]


def test_overlap_detector_catches_leak():
    """A hand-made leaking split is rejected."""
    items = make_items(4, 2)
    bad = {"dev": [i.id for i in items[:5]], "test": [i.id for i in items[5:]]}
    with pytest.raises(SplitError):
        assert_no_document_overlap(items, bad)


def test_split_needs_two_groups():
    """A single document cannot be split."""
    with pytest.raises(SplitError):
        split_by_document([item(1, "d1"), item(2, "d1")])
