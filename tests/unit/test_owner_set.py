"""Owner set (Phase 1): schema, loader refusals, leak check, review application, fixed contexts, privacy guards.

The fixture `tests/fixtures/owner_set_tiny/` holds 6 INVENTED items (el, en, greeklish; one per category). Nothing here
reads data/private. Messages and reports are asserted to carry no question or passage text.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from edge_llm.eval import owner_set as os_
from edge_llm.eval import owner_set_build as osb

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests" / "fixtures" / "owner_set_tiny"
COMMITTED_MANIFEST = ROOT / "data" / "eval" / "owner_set" / "owner_set.v0.manifest.json"
NEAR_DUP = "Poso kostizei ena eisitirio gia to leoforeio tis Athinas tora?"  # one word more than the fixture's os-b-001


def _tool():
    spec = importlib.util.spec_from_file_location("owner_set_tool", ROOT / "tools" / "owner_set.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["owner_set_tool"] = mod
    spec.loader.exec_module(mod)
    return mod


def _fixture_rows() -> tuple[list[os_.Passage], list[os_.Item]]:
    return (
        [os_.passage_from_row(r) for r in os_.read_jsonl(FIXTURE / "passages.jsonl")],
        [os_.item_from_row(r) for r in os_.read_jsonl(FIXTURE / "items.jsonl")],
    )


def _draft_items() -> list[os_.Item]:
    """The fixture items as the agent drafts them: no contexts, no verdicts, disclaimer not derived yet."""
    _, items = _fixture_rows()
    return [replace(i, context_ids=(), review_verdict="") for i in items]


def _refs(
    question: str = "Totally unrelated reference question about wheels", text: str = "wheels and axles"
) -> os_.ReferenceCorpus:
    return os_.ReferenceCorpus({"v1:q1": question}, {"v1:p1": text})


def _copy(tmp_path: Path, sub: str = "set") -> Path:
    dest = tmp_path / sub
    shutil.copytree(FIXTURE, dest)
    return dest


def _refreeze(d: Path, review_status: str = "reviewed") -> None:
    """Rewrite review_status and manifest for the files now in `d` (a test helper for mutated copies)."""
    items = [os_.item_from_row(r) for r in os_.read_jsonl(d / "items.jsonl")]
    review = {"status": review_status, "reviewer": "t", "date": "2026-01-01",
              "items_sha256": os_.sha256_file(d / "items.jsonl"), "n_items": len(items),
              "n_checked": len(items)}  # fmt: skip
    (d / "review_status.json").write_text(json.dumps(review), encoding="utf-8")
    manifest = os_.build_manifest(d, items, {"ok": True}, review, "t", "2026-01-01")
    (d / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def _rewrite_items(d: Path, items: list[os_.Item]) -> None:
    (d / "items.jsonl").write_bytes(os_.dump_jsonl(os_.item_to_row(i) for i in items).encode("utf-8"))


# ---------------------------------------------------------------- load and refusals


def test_fixture_loads_against_the_real_references():
    refs = os_.load_references(ROOT)
    assert not refs.empty, "v1, old set and data/train must be readable for the leak check"
    loaded = os_.load_set(FIXTURE, refs)
    assert not loaded.unreviewed and loaded.label == "reviewed"
    assert {i.language for i in loaded.items} == {"el", "en", "greeklish"}
    assert {i.category for i in loaded.items} == set(os_.CATEGORIES)


def test_missing_manifest_refused(tmp_path):
    d = _copy(tmp_path)
    (d / "manifest.json").unlink()
    with pytest.raises(os_.OwnerSetError, match="not frozen"):
        os_.load_set(d, _refs())


def test_sha_mismatch_refused_and_message_has_no_text(tmp_path):
    d = _copy(tmp_path)
    text = (d / "items.jsonl").read_text(encoding="utf-8")
    (d / "items.jsonl").write_text(text.replace("Athinas", "Patras"), encoding="utf-8")
    with pytest.raises(os_.OwnerSetError, match="changed after it was frozen") as exc:
        os_.load_set(d, _refs())
    assert "Patras" not in str(exc.value)


def test_unreviewed_base_items_refused_unless_allowed(tmp_path):
    d = _copy(tmp_path)
    items = [os_.item_from_row(r) for r in os_.read_jsonl(d / "items.jsonl")]
    items[0] = replace(items[0], review_verdict="")
    _rewrite_items(d, items)
    _refreeze(d)
    with pytest.raises(os_.OwnerSetError, match="unreviewed"):
        os_.load_set(d, _refs())
    loaded = os_.load_set(d, _refs(), allow_unreviewed=True)
    assert loaded.unreviewed and loaded.label == "UNREVIEWED"


def test_review_status_must_match_the_items_bytes(tmp_path):
    d = _copy(tmp_path)
    status = json.loads((d / "review_status.json").read_text(encoding="utf-8"))
    status["status"] = "unreviewed"
    (d / "review_status.json").write_text(json.dumps(status), encoding="utf-8")
    with pytest.raises(os_.OwnerSetError, match="unreviewed"):
        os_.load_set(d, _refs())


def test_leak_failure_refuses_the_load_without_printing_text(tmp_path):
    refs = _refs(question=NEAR_DUP)
    with pytest.raises(os_.OwnerSetError, match="leak check failed") as exc:
        os_.load_set(FIXTURE, refs)
    msg = str(exc.value)
    assert "os-b-001" in msg and "v1:q1" in msg and "Jaccard" in msg
    assert "eisitirio" not in msg and "Athinas" not in msg


def test_empty_references_refuse_the_load():
    with pytest.raises(os_.OwnerSetError, match="cannot run"):
        os_.load_set(FIXTURE, os_.ReferenceCorpus())


def test_owner_real_rows_only_under_data_private(tmp_path):
    d = _copy(tmp_path, "outside")
    items = [os_.item_from_row(r) for r in os_.read_jsonl(d / "items.jsonl")]
    _rewrite_items(d, [replace(items[0], origin="owner-real"), *items[1:]])
    _refreeze(d)
    with pytest.raises(os_.OwnerSetError, match="data/private"):
        os_.load_set(d, _refs())
    private = tmp_path / "data" / "private" / "owner_set" / "v0"
    shutil.copytree(d, private)
    assert os_.is_private_path(private) and not os_.is_private_path(d)
    assert os_.load_set(private, _refs()).items[0].origin == "owner-real"


# ---------------------------------------------------------------- leak check


@pytest.mark.parametrize("question", [
    "Σε ποια θερμοκρασία πρέπει να κρατά ο καλλιεργητής τον θάλαμο των μανιταριών τώρα;",  # el, one word more
    "At what temperature should a mushroom grower keep the growing chamber now?",  # en
    NEAR_DUP,  # greeklish
])  # fmt: skip
def test_near_duplicate_is_caught_by_id_and_score_only(question):
    passages, items = _fixture_rows()
    report = os_.check_leaks(items, passages, _refs(question=question))
    assert not report["ok"]
    joined = " ".join(report["findings"])
    assert "Jaccard" in joined and "v1:q1" in joined
    for it in items:
        assert it.question not in joined


def test_unrelated_reference_passes_and_a_shingle_overlap_is_caught():
    passages, items = _fixture_rows()
    assert os_.check_leaks(items, passages, _refs())["ok"]
    copied = "intro " + passages[0].text + " outro"
    report = os_.check_leaks(items, passages, _refs(text=copied))
    assert not report["ok"] and report["n_shared_shingles"] > 0
    assert any(f.startswith("fx-p1:") and "shingles" in f for f in report["findings"])
    assert passages[0].text[:30] not in " ".join(report["findings"])


def test_near_duplicate_across_two_base_items_of_the_set_is_caught():
    passages, items = _fixture_rows()
    twin = replace(items[2], qid="os-b-009", base_qid="os-b-009", question=NEAR_DUP)
    report = os_.check_leaks([*items, twin], passages, _refs())
    assert any("another base item" in f for f in report["findings"])


def test_template_questions_within_the_set_are_not_near_duplicates():
    # el, en and greeklish templates that differ only in the noun (Jaccard below SELF_JACCARD_LIMIT) are fine
    passages, items = _fixture_rows()
    for q1, q2 in (
        ("Ποια είναι η πρωτεύουσα της Γαλλίας;", "Ποια είναι η πρωτεύουσα της Ιταλίας;"),
        ("What is the capital of Spain?", "What is the capital of Italy?"),
        ("Poia einai i protevousa tis Ellados?", "Poia einai i protevousa tis Italias?"),
    ):
        a = replace(items[2], qid="os-t-001", base_qid="os-t-001", question=q1)
        b = replace(items[2], qid="os-t-002", base_qid="os-t-002", question=q2)
        report = os_.check_leaks([a, b], passages, _refs())
        assert not any("another base item" in f for f in report["findings"]), (q1, q2)


def test_references_load_from_the_repo_and_cover_every_source():
    refs = os_.load_references(ROOT)
    sources = {k.split(":", 1)[0] for k in {**refs.questions, **refs.texts}}
    assert any(s.startswith("eval/synthetic_retrieval_v1/") for s in sources)  # v1 (dev and test sides)
    assert any(s.startswith("eval/synthetic_retrieval/") for s in sources)  # old set
    assert "train/fewshot_examples.v0.jsonl" in sources
    assert any(s.startswith("train/synthetic_sft") for s in sources)


# ---------------------------------------------------------------- validation


def test_validation_catches_schema_problems():
    passages, items = _fixture_rows()
    assert os_.validate(items, passages) == []
    by = {i.qid: i for i in items}
    bad = [
        replace(by["os-a-001"], key_facts=(("zzz-not-there",),)),  # fact absent from the gold passage
        replace(by["os-b-002"], key_facts=(("δεκαεπτά",),)),  # a context passage carries it
        replace(by["os-a-001-en"], context_ids=("fx-p1",)),  # variant drifted from its base
        replace(by["os-c-002"], answer_letter="E"),
        replace(by["os-c-001"], context_ids=("fx-p1",)),
        replace(by["os-b-001"], language="fr"),
        replace(by["os-b-001"], base_qid="os-missing"),
    ]
    problems = " ".join(os_.validate(bad, passages))
    for qid in ("os-a-001", "os-b-002", "os-a-001-en", "os-c-002", "os-c-001", "os-b-001"):
        assert qid in problems
    assert "zzz-not-there" not in problems


def test_facts_round_trip():
    groups = (("a b", "c"), ("d",))
    assert os_.facts_from_str(os_.facts_to_str(groups)) == groups


# ---------------------------------------------------------------- fixed contexts


def test_contexts_are_deterministic_and_match_the_fixture():
    passages, _ = _fixture_rows()
    draft = _draft_items()
    first = osb.build_contexts(draft, passages, seed=0)
    assert first == osb.build_contexts(draft, list(reversed(passages)), seed=0)  # input order never matters
    assert first == osb.build_contexts(draft, passages, seed=0)
    stored = {i.qid: i.context_ids for i in _fixture_rows()[1]}
    assert {i.qid: i.context_ids for i in first} == stored
    by = {i.qid: i for i in first}
    assert by["os-a-001"].context_ids == by["os-a-001-en"].context_ids  # variants copy their base
    assert "fx-p1" in by["os-a-001"].context_ids and len(by["os-a-001"].context_ids) == 4
    assert by["os-b-001"].context_ids == ()  # Greeklish shares no BM25 token with Greek passages
    assert len(by["os-b-002"].context_ids) == 4
    assert os_.validate(first, passages) == []


def test_gold_position_is_seeded():
    passages, _ = _fixture_rows()
    draft = _draft_items()
    positions = {osb.build_contexts(draft, passages, seed=s)[0].context_ids.index("fx-p1") for s in range(12)}
    assert len(positions) > 1  # the position varies with the seed ...
    a = osb.build_contexts(draft, passages, seed=5)[0].context_ids
    assert a == osb.build_contexts(draft, passages, seed=5)[0].context_ids  # ... and is reproducible


# ---------------------------------------------------------------- review application


def _sheet(items, passages, verdicts=None):
    rows = osb.review_rows(items, passages)
    for r in rows:
        r["verdict"] = (verdicts or {}).get(r["qid"], "ok")
    return rows


def test_review_sheet_lists_base_first_and_marks_the_sample():
    passages, items = _fixture_rows()
    rows = osb.review_rows(items, passages)
    assert [r["qid"] for r in rows][:2] == ["os-a-001", "os-a-001-en"]
    assert all(r["sampled"] == "yes" for r in rows if r["qid"] == r["base_qid"])
    assert all(len(r["passages"]) <= 4 * (osb.PASSAGE_CELL_CHARS + 30) for r in rows)


def test_apply_review_ok_edit_drop():
    passages, items = _fixture_rows()
    items = [replace(i, review_verdict="") for i in items]
    rows = _sheet(items, passages, {"os-a-001": "edit", "os-c-001": "drop", "os-b-001": "ok"})
    for r in rows:
        if r["qid"] == "os-a-001":
            r["edited_question"] = "Ποια θερμοκρασία θέλει ο θάλαμος των μανιταριών;"
            r["edited_key_facts"] = "δεκαεπτά | 17 ; μυκήλιο"
    new, status = osb.apply_review(items, rows, "rev", "2026-01-01")
    by = {i.qid: i for i in new}
    assert "os-c-001" not in by and status["n_dropped"] == 1
    assert by["os-a-001"].review_verdict == "edit" and by["os-a-001"].question.startswith("Ποια θερμοκρασία")
    assert by["os-a-001"].key_facts == (("δεκαεπτά", "17"), ("μυκήλιο",))
    assert by["os-a-001-en"].key_facts == by["os-a-001"].key_facts  # variants follow their base
    assert by["os-a-001-en"].question.startswith("At what")  # a base edit leaves variant text alone
    assert by["os-b-001"].review_verdict == "ok"
    assert status["status"] == "reviewed" and status["n_edited"] == 1 and status["reviewer"] == "rev"
    assert os_.validate(new, passages) == []


def test_dropping_a_base_drops_its_variants():
    passages, items = _fixture_rows()
    new, _ = osb.apply_review(items, _sheet(items, passages, {"os-a-001": "drop"}), "rev", "d")
    assert {i.qid for i in new} == {"os-b-001", "os-b-002", "os-c-001", "os-c-002"}


def test_apply_review_is_unreviewed_until_every_base_has_a_verdict():
    passages, items = _fixture_rows()
    rows = _sheet(items, passages)
    next(r for r in rows if r["qid"] == "os-b-002")["verdict"] = ""
    _, status = osb.apply_review([replace(i, review_verdict="") for i in items], rows, "rev", "d")
    assert status["status"] == "unreviewed"


def test_apply_review_rejects_unknown_qid_and_bad_verdict():
    passages, items = _fixture_rows()
    rows = _sheet(items, passages)
    with pytest.raises(os_.OwnerSetError, match="not an item"):
        osb.apply_review(items, [*rows, {**rows[0], "qid": "os-zzz"}], "r", "d")
    rows[0]["verdict"] = "maybe"
    with pytest.raises(os_.OwnerSetError, match="verdict must be"):
        osb.apply_review(items, rows, "r", "d")


def test_variant_sample_is_seeded_and_a_quarter():
    qids = [f"v{n}" for n in range(20)]
    assert len(os_.variant_sample(qids)) == 5
    assert os_.variant_sample(qids) == os_.variant_sample(list(reversed(qids)))


# ---------------------------------------------------------------- the tool end to end


def test_cli_draft_to_frozen_set(tmp_path, capsys):
    tool = _tool()
    d = tmp_path / "data" / "private" / "owner_set" / "v0"
    d.mkdir(parents=True)
    shutil.copy(FIXTURE / "passages.jsonl", d / "passages.jsonl")
    _rewrite_items(d, _draft_items())
    out = tmp_path / "committed.manifest.json"
    run = lambda *a: tool.main([a[0], "--dir", str(d), *a[1:]])  # noqa: E731
    assert run("build-contexts") == 0
    assert run("check") == 0
    assert run("review-sheet") == 0
    rows = osb.read_review_csv(d / "review.csv")
    for r in rows:
        r["verdict"] = "ok"
    osb.write_review_csv(d / "review.csv", rows)
    assert run("review-sheet") == 2  # never overwrites the owner's verdicts
    assert run("apply-review", "--reviewer", "rev") == 0
    assert run("manifest", "--drafted-by", "agent", "--committed-out", str(out)) == 0
    assert out.read_text(encoding="utf-8") == (d / "manifest.json").read_text(encoding="utf-8")
    assert os_.load_set(d, os_.load_references(ROOT)).items
    printed = capsys.readouterr()
    for it in _fixture_rows()[1]:
        assert it.question not in printed.out + printed.err


def test_cli_manifest_refuses_unreviewed_and_edit_after_looks(tmp_path):
    tool = _tool()
    d = tmp_path / "set"
    d.mkdir()
    shutil.copy(FIXTURE / "passages.jsonl", d / "passages.jsonl")
    _rewrite_items(d, osb.build_contexts(_draft_items(), _fixture_rows()[0]))
    out = str(tmp_path / "m.json")
    args = ["manifest", "--dir", str(d), "--drafted-by", "a", "--committed-out", out]
    assert tool.main(args) == 2  # no review
    assert tool.main([*args, "--allow-unreviewed"]) == 0
    assert json.loads((d / "manifest.json").read_text(encoding="utf-8"))["review_label"] == "UNREVIEWED"
    manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    manifest["looks"] = 1
    (d / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    items = [os_.item_from_row(r) for r in os_.read_jsonl(d / "items.jsonl")]
    _rewrite_items(d, [replace(items[0], question=items[0].question + " ακόμη"), *items[1:]])
    assert tool.main([*args, "--allow-unreviewed"]) == 2
    assert tool.main([*args, "--allow-unreviewed", "--accept-edit-after-results"]) == 0
    assert json.loads((d / "manifest.json").read_text(encoding="utf-8"))["edited_after_results"] is True


def test_cli_check_reports_a_leak_without_text(tmp_path, capsys, monkeypatch):
    tool = _tool()
    d = _copy(tmp_path)
    monkeypatch.setattr(os_, "load_references", lambda root: _refs(question=NEAR_DUP))
    assert tool.main(["check", "--dir", str(d)]) == 1
    out = capsys.readouterr().out
    assert "LEAK os-b-001" in out and "eisitirio" not in out


# ---------------------------------------------------------------- privacy and no-tuning guards


def test_manifest_and_committed_files_hold_no_set_text():
    passages, items = _fixture_rows()
    strings = [p.text for p in passages] + [i.question for i in items]
    strings += [t for i in items for _, t in i.options] + [a for i in items for g in i.key_facts for a in g]
    long = [s for s in strings if len(s) > 20]
    assert long
    committed = [FIXTURE / "manifest.json", COMMITTED_MANIFEST, *sorted((ROOT / "results" / "owner_eval").glob("*"))]
    for path in committed:
        if path.is_file():
            body = path.read_text(encoding="utf-8")
            assert not [s for s in long if s in body], f"{path.name} holds set text"
    planted = json.dumps({"x": passages[0].text}, ensure_ascii=False)
    assert [s for s in long if s in planted], "the scan must be able to find text (negative control)"


def test_no_sft_or_prompt_builder_lists_or_mentions_the_owner_set():
    from edge_llm.train import prompt_variants, sft_data

    for allowed in (*sft_data.ALLOWED_INPUTS, *prompt_variants.ALLOWED_INPUTS):
        assert "owner" not in str(allowed).lower() and "private" not in str(allowed).lower()
    files = sorted((ROOT / "src" / "edge_llm" / "train").glob("*.py"))
    files += [ROOT / "tools" / n for n in ("sft_build_data.py", "sft_train.py", "sft_export.py", "fewshot_build.py")]
    assert len(files) > 8
    for f in files:
        text = f.read_text(encoding="utf-8").replace("\\", "/").lower()
        assert "owner_set" not in text and "owner-set" not in text and "data/private" not in text, f.name


def test_private_data_stays_gitignored():
    lines = [ln.strip() for ln in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()]
    assert "data/private/" in lines and "runs/" in lines
