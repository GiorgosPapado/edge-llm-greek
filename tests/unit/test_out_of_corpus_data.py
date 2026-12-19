"""Schema and invariants of the INVENTED out-of-corpus set and the informal-Greek in-corpus variants.

Needs nothing (no weights, network or phone). Run: python -m pytest tests/unit/test_out_of_corpus_data.py
"""
import importlib.util
import json
import re
from collections import Counter
from pathlib import Path

import pytest

from edge_llm.text.normalize import greek_ratio, normalize

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "eval"
OOC = DATA / "out_of_corpus" / "questions.jsonl"
SYN = DATA / "synthetic_retrieval"
LANGS = ("el", "el_informal", "en", "greeklish")
KINDS = ("off_domain", "near_domain", "chitchat")
FIELDS = {"qid", "question", "language", "kind", "topic_group", "answerable", "base_id", "script_origin",
          "reviewed_by"}
PHONE_QUERY = "ποια η πρωτευουσα τησ γαλλιασ"


def _tool():
    spec = importlib.util.spec_from_file_location("make_eval_variants_tool", ROOT / "tools" / "make_eval_variants.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


tool = _tool()


def load(path: Path) -> list[dict]:
    """JSONL rows."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.fixture(scope="module")
def rows() -> list[dict]:
    """All out-of-corpus items."""
    return load(OOC)


def test_size_and_languages(rows):
    """At least 120 items and at least 25 per script variant."""
    assert len(rows) >= 120
    counts = Counter(r["language"] for r in rows)
    assert set(counts) == set(LANGS)
    assert all(counts[lang] >= 25 for lang in LANGS)


def test_kind_mix_roughly_40_40_20(rows):
    """Off-domain ~40%, near-domain ~40%, chitchat ~20% (the plan's mix), within five points."""
    shares = {k: sum(r["kind"] == k for r in rows) / len(rows) for k in KINDS}
    assert abs(shares["off_domain"] - 0.4) < 0.05 and abs(shares["near_domain"] - 0.4) < 0.05
    assert abs(shares["chitchat"] - 0.2) < 0.05


def test_schema(rows):
    """Exact field set, types, answerable false, reviewed_by filled, every near-domain item reviewed."""
    for r in rows:
        assert set(r) == FIELDS, r["qid"]
        assert r["answerable"] is False
        assert r["language"] in LANGS and r["kind"] in KINDS
        assert r["question"].strip() and r["topic_group"].strip() and r["reviewed_by"].strip()
        assert r["script_origin"] in ("rule", "hand")
        if r["kind"] == "near_domain":
            assert "INVENTED" in r["reviewed_by"] and "top-4" in r["reviewed_by"]


def test_unique_qids_and_no_overlap_with_synthetic_retrieval(rows):
    """Unique qids; none shared with any synthetic_retrieval question or passage id."""
    qids = [r["qid"] for r in rows]
    assert len(qids) == len(set(qids))
    other = {q["qid"] for f in SYN.glob("questions*.jsonl") for q in load(f)}
    other |= {p["id"] for p in load(SYN / "passages.jsonl")}
    assert not set(qids) & other


def test_no_item_equals_a_passage_or_an_in_corpus_question(rows):
    """No out-of-corpus text equals (after normalisation) a passage or any in-corpus question."""
    known = {normalize(p["text"]) for p in load(SYN / "passages.jsonl")}
    known |= {normalize(q["question"]) for f in SYN.glob("questions*.jsonl") for q in load(f)}
    assert not {normalize(r["question"]) for r in rows} & known


def test_variants_of_a_base_share_topic_group_and_kind(rows):
    """Every base question has all four variants, one topic group and one kind (so splits never leak)."""
    by_base: dict[str, list[dict]] = {}
    for r in rows:
        by_base.setdefault(r["base_id"], []).append(r)
    for base, group in by_base.items():
        assert sorted(g["language"] for g in group) == sorted(LANGS), base
        assert len({g["topic_group"] for g in group}) == 1 and len({g["kind"] for g in group}) == 1


def test_script_properties(rows):
    """el: mostly Greek; el_informal: no tonos, no final sigma, no punctuation; en and greeklish: Latin only."""
    for r in rows:
        q = r["question"]
        if r["language"] == "el":
            assert greek_ratio(q) > 0.8, q
        elif r["language"] == "el_informal":
            assert normalize(q) == q or "ς" not in q, q
            assert "ς" not in q and not re.search(r"[άέήίόύώΐΰ;?!.,]", q), q
        else:
            assert greek_ratio(q) == 0.0, q


def test_phone_query_is_present_verbatim(rows):
    """The S25 test query is kept verbatim as an informal-Greek off-domain item."""
    hit = [r for r in rows if r["question"] == PHONE_QUERY]
    assert len(hit) == 1 and hit[0]["language"] == "el_informal" and hit[0]["kind"] == "off_domain"


def test_committed_files_match_the_generator():
    """The JSONL files are exactly what tools/make_eval_variants.py generates (no hand edits)."""
    assert OOC.read_text(encoding="utf-8") == tool.dump(tool.build_out_of_corpus())
    informal = SYN / "questions_el_informal.jsonl"
    assert informal.read_text(encoding="utf-8") == tool.dump(tool.build_informal_in_corpus())


def test_informal_in_corpus_variants_cover_every_greek_question():
    """One informal variant per Greek in-corpus question, same gold, qid unique, language el_informal."""
    el = load(SYN / "questions.jsonl")
    inf = load(SYN / "questions_el_informal.jsonl")
    assert [q["base_qid"] for q in inf] == [q["qid"] for q in el]
    assert [q["gold"] for q in inf] == [q["gold"] for q in el]
    assert len({q["qid"] for q in inf}) == len(inf) and {q["language"] for q in inf} == {"el_informal"}
    assert all("ς" not in q["question"] for q in inf)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Ποια η πρωτεύουσα της Γαλλίας;", PHONE_QUERY),  # the phone query
        ("Πότε πρέπει να κλαδεύω την ελιά;", "ποτε πρεπει να κλαδευω την ελια"),
        ("Πώς αλλάζω τον κωδικό του wifi;", "πωσ αλλαζω τον κωδικο του wifi"),  # Latin word kept
        ("When should I prune?", "when should i prune"),  # English only loses case and punctuation
        ("ΟΙ ΕΛΙΕΣ ΤΟΥ ΧΩΡΙΟΥ", "οι ελιεσ του χωριου"),  # upper case, final sigma typed as sigma
        ("pote kladevoume tin elia?", "pote kladevoume tin elia"),  # Greeklish passes through
    ],
)
def test_informalise(text, expected):
    """Phone-style typing across Greek, English and Greeklish input."""
    assert tool.informalise(text) == expected
