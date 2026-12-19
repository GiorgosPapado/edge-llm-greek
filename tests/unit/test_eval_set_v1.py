"""Invariants of the fresh INVENTED evaluation set v1 (data/eval/synthetic_retrieval_v1/).

Needs nothing (no weights, network or phone; data/private is never read). Pins: file formats readable like the old
set, all four scripts, 20-30% out-of-corpus, split disjointness, no overlap with the old set (exact, normalised,
token-Jaccard >= JACCARD_MAX), valid key facts, and the ledger registration.
Run: python -m pytest tests/unit/test_eval_set_v1.py
"""

import hashlib
import importlib.util
import json
from collections import Counter
from pathlib import Path

import pytest

from edge_llm.eval.answer_metrics import fact_present
from edge_llm.eval.ledger import TestLedger
from edge_llm.text.normalize import detect_script, normalize, tokenize

ROOT = Path(__file__).resolve().parents[2]
V1 = ROOT / "data" / "eval" / "synthetic_retrieval_v1"
OLD = ROOT / "data" / "eval" / "synthetic_retrieval"
OLD_OOC = ROOT / "data" / "eval" / "out_of_corpus" / "questions.jsonl"
LANGS = ("el", "el_informal", "en", "greeklish")
NOT_FOUND = "Δεν βρήκα αυτή την πληροφορία στις πηγές που διαθέτω."
JACCARD_MAX = (
    0.6  # normalised token sets; two real paraphrases of one question score above this, unrelated ones below 0.4
)
OLD_GATE_LINE_SHA = (
    "a06b799ea5eaaeea7580b873373cc17d74a6c29d83e58b7fa3da60a0ac0629f7"  # results/rag/gate_calibration_ledger.txt
)
OOC_FIELDS = {
    "qid",
    "question",
    "language",
    "kind",
    "topic_group",
    "answerable",
    "base_id",
    "script_origin",
    "reviewed_by",
}


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _tool():
    spec = importlib.util.spec_from_file_location("make_eval_set_v1_tool", ROOT / "tools" / "make_eval_set_v1.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def passages() -> list[dict]:
    return _jsonl(V1 / "passages.jsonl")


@pytest.fixture(scope="module")
def questions() -> dict[str, list[dict]]:
    names = {
        "el": "questions.jsonl",
        "el_informal": "questions_el_informal.jsonl",
        "en": "questions_en.jsonl",
        "greeklish": "questions_greeklish.jsonl",
    }
    out = {lang: _jsonl(V1 / n) for lang, n in names.items()}
    out["ooc"] = _jsonl(V1 / "out_of_corpus" / "questions.jsonl")
    return out


@pytest.fixture(scope="module")
def split() -> dict:
    return json.loads((V1 / "split.json").read_text(encoding="utf-8"))


def _tokset(text: str) -> frozenset[str]:
    return frozenset(tokenize(text))


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def _old_questions() -> list[dict]:
    rows = []
    for name in ("questions.jsonl", "questions_en.jsonl", "questions_el_informal.jsonl"):
        rows += _jsonl(OLD / name)
    return rows + _jsonl(OLD_OOC)


def test_files_match_the_generator():
    tool = _tool()
    for name, text in tool.render().items():
        assert (V1 / name).read_bytes() == text.encode("utf-8"), (
            f"{name} is out of date: rerun tools/make_eval_set_v1.py"
        )


def test_passages_are_invented_greek_with_topic_group(passages):
    assert 38 <= len(passages) <= 42
    assert len({p["id"] for p in passages}) == len(passages)
    for p in passages:
        assert set(p) == {"id", "text", "origin", "topic_group"}
        assert p["origin"] == "invented" and p["topic_group"].strip()
        assert detect_script(p["text"]) == "greek", p["id"]
        assert len(p["text"]) < 300, p["id"]
    assert len({p["topic_group"] for p in passages}) >= 8


def test_language_coverage_and_scripts(questions):
    for lang in LANGS:
        assert questions[lang], lang
        assert {r["language"] for r in questions[lang]} == {lang}
    assert all(detect_script(r["question"]) == "greek" for r in questions["el"])
    assert all(detect_script(r["question"]) == "greek" for r in questions["el_informal"])
    assert all(detect_script(r["question"]) == "latin" for r in questions["en"])
    assert all(detect_script(r["question"]) == "latin" for r in questions["greeklish"])
    assert {r["language"] for r in questions["ooc"]} == set(LANGS)


def test_counts_and_out_of_corpus_share(questions):
    n_in = sum(len(questions[lang]) for lang in LANGS)
    n_out = len(questions["ooc"])
    assert 70 <= n_in + n_out <= 90
    assert 0.20 <= n_out / (n_in + n_out) <= 0.30
    ids = [r["qid"] for k in questions for r in questions[k]]
    assert len(ids) == len(set(ids))
    assert {len(questions[lang]) for lang in LANGS} == {len(questions["el"])}  # every base question in every script


def test_gold_passages_exist_and_ooc_has_none(passages, questions):
    known = {p["id"] for p in passages}
    topic = {p["id"]: p["topic_group"] for p in passages}
    for lang in LANGS:
        for r in questions[lang]:
            assert len(r["gold"]) == 1 and r["gold"][0] in known, r["qid"]
            assert r["topic_group"] == topic[r["gold"][0]], r["qid"]
    for r in questions["ooc"]:
        assert OOC_FIELDS <= set(r) and r["answerable"] is False and r["expected"] == NOT_FOUND
        assert r["kind"] in ("off_domain", "near_domain", "chitchat") and r["reviewed_by"].strip()
    assert any(r["kind"] == "near_domain" for r in questions["ooc"])


def test_ooc_questions_not_answered_by_key_facts(passages, questions):
    """Cheap guard: no out-of-corpus Greek question contains a full answerable key fact as a phrase."""
    facts = {f for r in _jsonl(V1 / "key_facts.jsonl") for f in r["key_facts"]}
    for r in questions["ooc"]:
        if r["language"] == "el":
            assert not any(normalize(f) in normalize(r["question"]) for f in facts), r["qid"]


def test_split_is_passage_grouped_and_disjoint(passages, questions, split):
    assert split["split_id"] == _tool().SPLIT_ID == "inv-v1-seed0-dev0.6"
    assert set(split["passages"]) == {p["id"] for p in passages}
    side = {lang: {} for lang in LANGS}
    for lang in LANGS:
        for r in questions[lang]:
            assert split["qids"][r["qid"]] == split["passages"][r["gold"][0]], r["qid"]
            side[lang].setdefault(r["gold"][0], set()).add(split["qids"][r["qid"]])
    assert all(len(s) == 1 for d in side.values() for s in d.values())  # a passage never straddles
    by_group: dict[str, set[str]] = {}
    for r in questions["ooc"]:
        assert split["qids"][r["qid"]] == split["ooc_topic_groups"][r["topic_group"]]
        by_group.setdefault(r["topic_group"], set()).add(split["qids"][r["qid"]])
    assert all(len(s) == 1 for s in by_group.values())  # a topic_group never straddles
    counts = Counter(split["qids"].values())
    assert set(counts) == {"dev", "test"} and counts["test"] >= 16
    assert set(split["qids"]) == {r["qid"] for k in questions for r in questions[k]}
    assert any(split["qids"][r["qid"]] == "test" for r in questions["ooc"])


def test_key_facts_valid(passages, questions):
    text = {p["id"]: p["text"] for p in passages}
    rows = _jsonl(V1 / "key_facts.jsonl")
    assert {r["qid"] for r in rows} == {r["qid"] for lang in LANGS for r in questions[lang]}
    assert not any(r["qid"] in {o["qid"] for o in questions["ooc"]} for r in rows)
    for r in rows:
        assert 1 <= len(r["key_facts"]) <= 3, r["qid"]
        gold = text[r["gold"][0]]
        others = [t for pid, t in text.items() if pid != r["gold"][0]]
        for f in r["key_facts"]:
            assert f in gold and fact_present(f, gold), (r["qid"], f)
            assert sum(fact_present(f, t) for t in others) <= 0.1 * len(others), (r["qid"], f)
    greeklish = [r for r in rows if r["language"] == "greeklish"]
    assert greeklish and all(detect_script(f) == "greek" for r in greeklish for f in r["key_facts"])


def test_no_overlap_with_old_set_ids_and_passages(passages, questions):
    old_p = _jsonl(OLD / "passages.jsonl")
    new_q = {r["qid"] for k in questions for r in questions[k]}
    old_q = {r["qid"] for r in _old_questions()} | {r["qid"] + "-gl" for r in _jsonl(OLD / "questions.jsonl")}
    assert not new_q & old_q and not {p["id"] for p in passages} & {p["id"] for p in old_p}
    old_norm = {normalize(p["text"]) for p in old_p}
    old_tok = [_tokset(p["text"]) for p in old_p]
    for p in passages:
        assert p["text"] not in {o["text"] for o in old_p} and normalize(p["text"]) not in old_norm, p["id"]
        assert max(_jaccard(_tokset(p["text"]), t) for t in old_tok) < JACCARD_MAX, p["id"]


def test_no_overlap_with_old_questions(questions):
    old = _old_questions() + [{"question": q["question"]} for q in _jsonl(OLD / "questions.jsonl")]
    old_exact = {r["question"] for r in old}
    old_norm = {normalize(r["question"]) for r in old}
    old_tok = [_tokset(r["question"]) for r in old]
    for k in questions:
        for r in questions[k]:
            assert r["question"] not in old_exact and normalize(r["question"]) not in old_norm, r["qid"]
            worst = max(_jaccard(_tokset(r["question"]), t) for t in old_tok)
            assert worst < JACCARD_MAX, (r["qid"], round(worst, 2))


def test_overlap_check_detects_paraphrases_and_unrelated_text():
    """Self-test of the Jaccard rule on Greek, English and Greeklish inputs."""
    pairs = [
        ("Πότε κλαδεύω την ελιά;", "Πότε κλαδεύω την ελιά για φως;", True),
        ("when should olive trees be pruned", "when should olive trees be pruned now", True),
        ("pote kladevo tin elia", "pote kladevo tin elia sto choraphi", True),
        ("Πότε κλαδεύω την ελιά;", "Πόσο ποτίζω το αμπέλι;", False),
    ]
    for a, b, expected in pairs:
        assert (_jaccard(_tokset(a), _tokset(b)) >= JACCARD_MAX) is expected, (a, b)


def test_nothing_from_data_private():
    """Files live outside data/private and nothing in the set points at it (the directory is never read here)."""
    for path in V1.rglob("*"):
        assert "private" not in path.relative_to(ROOT).parts, path
        if path.is_file():
            assert "data/private" not in path.read_text(encoding="utf-8").replace("\\", "/"), path


def test_ledger_registration():
    note = json.loads((V1 / "LEDGER.json").read_text(encoding="utf-8"))
    assert note["split_id"] == _tool().SPLIT_ID
    assert note["data_snapshot_hash"] == _tool().snapshot_hash(), "set files changed after registration"
    ledger = ROOT / "runs" / "test_ledger.jsonl"  # local and gitignored
    if not ledger.exists():
        pytest.skip("runs/test_ledger.jsonl is local and not present here; the committed LEDGER.json holds the hash")
    lines = [x for x in ledger.read_text(encoding="utf-8").splitlines() if x.strip()]
    entries = TestLedger(ledger).entries()
    mine = [e for e in entries if e["split_id"] == note["split_id"]]
    assert len(mine) == 1, "exactly one registration line for the v1 split"
    assert hashlib.sha256(lines[entries.index(mine[0])].encode("utf-8")).hexdigest() == note["ledger_line_sha256"]
    assert mine[0]["config_hash"] == note["config_hash"]
    assert mine[0]["config"]["data_snapshot_hash"] == note["data_snapshot_hash"]
    old = [e for e in entries if e["split_id"] == "gate-cal-seed0-dev0.6"]
    assert len(old) == 1
    assert hashlib.sha256(lines[entries.index(old[0])].encode("utf-8")).hexdigest() == OLD_GATE_LINE_SHA
