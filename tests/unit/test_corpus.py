"""Pins the Greek corpus splitter (text/corpus.py) and the sources.yaml schema (eval/sources.py).

Pure: no network, weights, corpus download or GPU. Run: python -m pytest tests/unit/test_corpus.py
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import unicodedata
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from edge_llm.eval.sources import SourceRow, load_sources
from edge_llm.text.corpus import (
    Doc,
    FilterStats,
    assert_disjoint,
    assign_splits,
    build_manifest,
    clean_document,
    filter_lines,
    in_sample,
    normalize_text,
    split_counts,
    token_proxy,
)

ROOT = Path(__file__).resolve().parents[2]
GREEK = "Η Ελλάδα είναι χώρα της νοτιοανατολικής Ευρώπης με μακρά ιστορία."


def _docs(n: int) -> list[Doc]:
    return [Doc(f"d{i}", f"{GREEK} Έγγραφο αριθμός {i}. " * 3) for i in range(n)]


@pytest.mark.parametrize(
    ("line", "kept"),
    [
        ("Η Ελλάδα είναι όμορφη χώρα", True),  # Greek
        ("Greece is a country in Europe", False),  # English
        ("I Ellada einai omorfi chora", False),  # Greeklish
        ("Η Ελλάδα (Greece) είναι μια όμορφη χώρα της Ευρώπης", True),  # mixed, mostly Greek
        ("Greece Ελλάδα", False),  # mixed, below threshold
        ("1234 - 5678 ...", False),  # no letters
    ],
)
def test_filter_lines_by_greek_ratio(line, kept):
    assert (filter_lines(line) == line) is kept, f"line {line!r} kept={kept} expected"


def test_nfc_keeps_accents_and_composes():
    composed = "Ελλάδα"
    decomposed = unicodedata.normalize("NFD", composed)
    assert decomposed != composed
    assert normalize_text(decomposed) == composed
    assert "ά" in normalize_text(composed), "tonos must survive normalisation"
    assert normalize_text("Ellada Greece") == "Ellada Greece"  # Latin text untouched (no transliteration)
    assert normalize_text("  Greece   is \t a country ") == "Greece is a country"  # English: whitespace only
    assert normalize_text("I  Ellada   einai\tomorfi") == "I Ellada einai omorfi"  # Greeklish stays Latin
    assert normalize_text("Ελλάδα   Ellada") == "Ελλάδα Ellada"  # mixed script keeps both
    assert normalize_text("ΐ") == "ΐ"  # iota with dialytika and tonos stays


def test_clean_document_length_bounds():
    assert clean_document("short", GREEK) is None
    long_doc = clean_document("ok", (GREEK + "\n") * 30)
    assert long_doc is not None
    assert "Greece" not in clean_document("mix", (GREEK + "\nGreece is a country in Europe\n") * 30).text
    greeklish = "I Ellada einai mia chora tis notioanatolikis Evropis me makra istoria."
    doc = clean_document("greeklish", (GREEK + "\n" + greeklish + "\n") * 30)
    assert doc is not None and "Ellada" not in doc.text, "Greeklish lines dropped, Greek lines kept"
    assert clean_document("only-greeklish", (greeklish + "\n") * 30) is None
    assert clean_document("only-english", "Greece is a country in Europe.\n" * 60) is None


def test_splits_are_disjoint_and_whole_documents():
    docs = _docs(60)
    docs.append(Doc("dup-of-d0", docs[0].text))  # same text under another id must not land in two splits
    result = assign_splits(docs, {"calibration": 300, "heldout_wikipedia_shard2": 150}, seed=0)
    assert_disjoint(result)
    ids = [d.doc_id for ds in result.splits.values() for d in ds]
    assert len(ids) == len(set(ids))
    by_id = {d.doc_id: d for d in docs}
    for ds in result.splits.values():
        for d in ds:
            assert d.text == by_id[d.doc_id].text, "document text must be intact (never split inside a document)"
    cal = {d.doc_id for d in result.splits["calibration"]}
    held = {d.doc_id for d in result.splits["heldout_wikipedia_shard2"]}
    assert cal and held and not (cal & held)


def test_assert_disjoint_detects_overlap():
    d = Doc("x", GREEK)
    bad = assign_splits([d], {"a": 1}, seed=0)
    bad.splits["b"] = [d]
    with pytest.raises(ValueError, match="splits"):
        assert_disjoint(bad)


def test_assignment_is_deterministic_and_seeded():
    docs = _docs(40)
    a = assign_splits(docs, {"c": 200, "h": 100}, seed=0)
    b = assign_splits(list(reversed(docs)), {"c": 200, "h": 100}, seed=0)
    assert [d.doc_id for d in a.splits["c"]] == [d.doc_id for d in b.splits["c"]]
    other = assign_splits(docs, {"c": 200, "h": 100}, seed=1)
    assert [d.doc_id for d in a.splits["c"]] != [d.doc_id for d in other.splits["c"]]


def test_counts_and_manifest_have_no_text():
    result = assign_splits(_docs(30), {"calibration": 200, "heldout_wikipedia_shard2": 100}, seed=0)
    counts = split_counts(result.splits["calibration"])
    assert counts["token_proxy"] == token_proxy(counts["characters"])
    manifest = build_manifest(result, source_id="s", seed=0, extra={})
    blob = json.dumps(manifest, ensure_ascii=False)
    assert "Ελλάδα" not in blob, "manifest must hold ids and counts, not text"
    assert "proxy" in manifest["token_count_kind"]
    assert manifest["text_committed"] is False


def test_in_sample_fraction_is_roughly_one_over_modulus():
    hits = sum(in_sample(f"id{i}", 0, 10) for i in range(2000))
    assert 120 < hits < 280


def _load_raw() -> dict:
    return yaml.safe_load((ROOT / "data/eval/sources.yaml").read_text(encoding="utf-8"))


def test_committed_sources_yaml_is_valid_and_verification_is_human_filled():
    rows = load_sources(ROOT / "data/eval/sources.yaml").sources
    assert rows
    for r in rows:  # a human may verify a row later; then the check date must be filled
        if r.licence != "UNVERIFIED" or r.status != "candidate":
            assert r.licence_checked_on is not None, f"{r.id}: changed without licence_checked_on"
    assert all(not r.text_committed for r in rows)
    wiki = next(r for r in rows if r.hf_repo == "wikimedia/wikipedia")
    assert wiki.training_use == "forbidden"
    assert "sft_candidate" not in wiki.use


def test_sources_schema_rejects_unpinned_hf_source():
    raw = _load_raw()["sources"]
    wiki = next(s for s in raw if s["kind"] == "hf_parquet")
    for field in ("revision", "sha256", "file"):
        bad = copy.deepcopy(wiki)
        bad.pop(field)
        with pytest.raises(ValidationError):
            SourceRow.model_validate(bad)
    branch = copy.deepcopy(wiki)
    branch["revision"] = "main"
    with pytest.raises(ValidationError):
        SourceRow.model_validate(branch)


def test_sources_schema_rejects_committed_text_and_sft_for_forbidden():
    wiki = next(s for s in _load_raw()["sources"] if s["kind"] == "hf_parquet")
    committed = copy.deepcopy(wiki) | {"text_committed": True}
    with pytest.raises(ValidationError):
        SourceRow.model_validate(committed)
    sft = copy.deepcopy(wiki) | {"use": ["calibration", "sft_candidate"]}
    with pytest.raises(ValidationError):
        SourceRow.model_validate(sft)


def test_new_modules_never_reference_private_data():
    for rel in ("src/edge_llm/text/corpus.py", "src/edge_llm/eval/sources.py", "tools/fetch_greek_text.py"):
        assert "data/private" not in (ROOT / rel).read_text(encoding="utf-8"), f"{rel} mentions the private data dir"


def test_manifest_if_present_is_disjoint():
    path = ROOT / "data/eval/corpora/greek_wikipedia_splits.manifest.json"
    if not path.exists():
        pytest.skip("manifest not built (run tools/fetch_greek_text.py build)")
    m = json.loads(path.read_text(encoding="utf-8"))
    sets = [{d["doc_id"] for d in s["documents"]} for s in m["splits"].values()]
    hashes = [{d["text_sha256"] for d in s["documents"]} for s in m["splits"].values()]
    assert not (sets[0] & sets[1]) and not (hashes[0] & hashes[1])


def test_split_shortfall_is_reported_when_documents_run_out():
    """Fewer documents than the target: the split is short; the shortfall is in the result and the manifest."""
    result = assign_splits(_docs(3), {"calibration": 10_000, "heldout_wikipedia_shard2": 5_000}, seed=0)
    short = result.shortfall
    assert short["calibration"] > 0 and short["heldout_wikipedia_shard2"] == 5_000, f"shortfall {short}"
    m = build_manifest(result, source_id="s", seed=0, extra={})
    assert m["shortfall_token_proxy"] == short and m["targets_token_proxy"]["calibration"] == 10_000
    enough = assign_splits(_docs(60), {"calibration": 300, "heldout_wikipedia_shard2": 150}, seed=0)
    assert enough.shortfall == {"calibration": 0, "heldout_wikipedia_shard2": 0}


def test_filter_stats_count_dropped_lines_and_chars():
    """Share of lines/chars dropped by the Greek-ratio filter, with Greek, English and Greeklish lines."""
    stats = FilterStats()
    stats.add(GREEK + "\nGreece is a country in Europe\nI Ellada einai omorfi chora\n\n" + GREEK)
    d = stats.as_dict()
    assert d["lines"] == 4 and d["lines_kept"] == 2 and d["share_lines_dropped"] == 0.5
    assert 0 < d["share_chars_dropped"] < 0.5
    assert FilterStats().as_dict()["share_lines_dropped"] is None


def _fetch_module():
    spec = importlib.util.spec_from_file_location("fetch_under_test", ROOT / "tools" / "fetch_greek_text.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _wiki_row(**kw) -> SourceRow:
    return SourceRow.model_validate(next(s for s in _load_raw()["sources"] if s["kind"] == "hf_parquet") | kw)


def test_fetch_deletes_a_download_with_the_wrong_sha256(tmp_path, monkeypatch, capsys):
    """SHA mismatch: exit 1, the bad file and its hub metadata are deleted (the download is stubbed)."""
    mod, row = _fetch_module(), _wiki_row()
    monkeypatch.setattr(mod, "CORPORA", tmp_path)
    monkeypatch.setattr(mod, "_row", lambda: row)
    target = tmp_path / mod.SOURCE_ID
    meta = target / ".cache" / "huggingface" / "download" / f"{row.file}.metadata"
    meta.parent.mkdir(parents=True)
    meta.write_text("x", encoding="utf-8")

    def fake_download(r, t):
        path = t / r.file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"corrupt")
        return path

    monkeypatch.setattr(mod, "_download", fake_download)
    assert mod.cmd_fetch() == 1
    assert not (target / row.file).exists(), "the mismatching download must be deleted"
    assert not meta.exists(), "its hub metadata must go too"
    assert "MISMATCH" in capsys.readouterr().err


def test_fetch_keeps_a_download_with_the_right_sha256(tmp_path, monkeypatch):
    """The matching file is kept and cmd_fetch returns 0."""
    mod, row = _fetch_module(), _wiki_row(sha256=hashlib.sha256(b"ok").hexdigest())
    monkeypatch.setattr(mod, "CORPORA", tmp_path)
    monkeypatch.setattr(mod, "_row", lambda: row)

    def fake_download(r, t):
        path = t / "shard.parquet"
        path.write_bytes(b"ok")
        return path

    monkeypatch.setattr(mod, "_download", fake_download)
    assert mod.cmd_fetch() == 0
    assert (tmp_path / mod.SOURCE_ID / "shard.parquet").exists()
