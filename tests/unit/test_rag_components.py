"""Pins the RAG reference components: chunking, BM25, RRF, dense search, guards, bundle, pipeline, and the
committed conformance vectors (tests/fixtures/conformance). Pure: no weights, network or phone.
Run: pytest tests/unit/test_rag_components.py
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from edge_llm.rag import guards
from edge_llm.rag.bm25 import BM25Index, tokenize
from edge_llm.rag.bundle import BundleMismatch, build_bundle, load_bundle, save_bundle
from edge_llm.rag.chunking import chunk_text
from edge_llm.rag.dense import DenseIndex
from edge_llm.rag.fusion import rrf
from edge_llm.rag.gate import GateConfig
from edge_llm.rag.pipeline import RagPipeline
from edge_llm.text import greeklish
from edge_llm.text.normalize import normalize

CONF = Path(__file__).resolve().parents[1] / "fixtures" / "conformance"

DOCS = [
    "Ο δάκος της ελιάς προσβάλλει τους καρπούς το καλοκαίρι.",
    "Ο ψεκασμός της ελιάς γίνεται με κατάλληλο σκεύασμα.",
    "Το σιτάρι σπέρνεται τον Νοέμβριο.",
    "psekasmos elias me hali",
    "Olive fly control in summer.",
]


def _load_generator():
    spec = importlib.util.spec_from_file_location("conformance_generate", CONF / "generate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fake_embedder(texts: list[str]) -> np.ndarray:
    """Deterministic bag-of-folded-words hashing embedder (64 dims)."""
    out = np.zeros((len(texts), 64), dtype=np.float32)
    for r, t in enumerate(texts):
        for w in tokenize(t):
            out[r, sum(ord(c) for c in w) % 64] += 1.0
    return out


# --- chunking ---------------------------------------------------------------------------------------------

def test_chunk_defaults_overlap_and_coverage():
    text = "α" * 2000
    chunks = chunk_text(text, "d")
    assert all(len(c.text) <= 900 for c in chunks)
    assert chunks[1].start == 780 and chunks[0].end - chunks[1].start == 120
    assert chunks[-1].end == 2000
    assert chunks[0].chunk_id == "d#0"


def test_chunk_configurable_and_invalid():
    assert [c.text for c in chunk_text("abcdefghij", size=4, overlap=1)] == ["abcd", "defg", "ghij"]
    assert chunk_text("   ") == []
    for size, overlap in ((0, 0), (10, 10), (10, -1)):
        with pytest.raises(ValueError):
            chunk_text("x", size=size, overlap=overlap)


# --- BM25 -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("query", "expected_top"),
    [("δακος ελιας", 0), ("Ψεκασμός ελιάς", 1), ("psekasmos elias", 3), ("olive fly", 4)],
)
def test_bm25_greek_english_greeklish_top_hit(query, expected_top):
    top = BM25Index.build(DOCS).top_k(query, 1)
    assert top and top[0][0] == expected_top, f"{query!r} -> {top}"


def test_bm25_accent_fold_option_and_no_match():
    folded = BM25Index.build(DOCS, fold_accents=True)
    exact = BM25Index.build(DOCS, fold_accents=False)
    assert folded.scores("δακος")[0] > 0
    assert exact.scores("δακος")[0] == 0.0  # unaccented query does not hit accented doc without folding
    assert folded.top_k("τίποτα", 3) == []


def test_bm25_roundtrip_and_formula():
    idx = BM25Index.build(["a a b", "b c"])
    again = BM25Index.from_dict(json.loads(json.dumps(idx.to_dict())))
    assert again.scores("a b") == idx.scores("a b")
    # N=2, df(a)=1, tf=2, dl=3, avgdl=2.5
    idf = np.log(1 + 1.5 / 1.5)
    norm = 1.5 * (0.25 + 0.75 * 3 / 2.5)
    assert idx.scores("a")[0] == pytest.approx(idf * 2 * 2.5 / (2 + norm))


# --- RRF --------------------------------------------------------------------------------------------------

def test_rrf_order_scores_and_ties():
    fused = rrf([["a", "b", "c"], ["c", "a"]])
    assert [i for i, _ in fused] == ["a", "c", "b"]
    assert fused[0][1] == pytest.approx(1 / 61 + 1 / 62)
    assert [i for i, _ in rrf([[1, 2], [2, 1]])] == [1, 2]  # exact tie -> first seen
    assert rrf([]) == [] and len(rrf([["a", "b", "c"]], top_k=2)) == 2


# --- dense ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", ["fp32", "fp16", "int8"])
def test_dense_exact_search_all_dtypes(dtype):
    rng = np.random.default_rng(0)
    vecs = rng.normal(size=(50, 32)).astype(np.float32)
    idx = DenseIndex.from_vectors(vecs, dtype)
    assert idx.matrix.dtype == {"fp32": np.float32, "fp16": np.float16, "int8": np.int8}[dtype]
    for target in (0, 17, 49):
        hits = idx.top_k(vecs[target], 3)
        assert hits[0][0] == target
        assert hits[0][1] == pytest.approx(1.0, abs=0.02)


def test_dense_embedder_injected_and_invalid_dtype():
    idx = DenseIndex.from_texts(DOCS, fake_embedder)
    assert idx.search("olive fly", fake_embedder, 1)[0][0] == 4
    with pytest.raises(ValueError):
        DenseIndex.from_vectors(np.ones((2, 2)), "fp8")


# --- guards -----------------------------------------------------------------------------------------------

CTX = "ο δάκος της ελιάς προσβάλλει τους καρπούς το καλοκαίρι και απαιτεί έγκαιρο ψεκασμό των δέντρων"


def test_degenerate_repetition_cases():
    assert guards.degenerate_repetition("το φυτό " * 12)
    assert not guards.degenerate_repetition("Ο ψεκασμός γίνεται νωρίς το πρωί όταν δεν φυσά.")
    assert not guards.degenerate_repetition("spray early in the morning when there is no wind")
    assert not guards.degenerate_repetition("o psekasmos ginetai noris")


def test_context_dump():
    assert guards.context_dump(CTX, CTX, min_words=10)
    other = "Ο ψεκασμός γίνεται νωρίς το πρωί όταν δεν φυσά και η θερμοκρασία είναι χαμηλή"
    assert not guards.context_dump(other, CTX, min_words=5)
    assert not guards.context_dump("", CTX)


@pytest.mark.parametrize(
    ("text", "ok"),
    [("Ο ψεκασμός γίνεται νωρίς.", True), ("Spray early in the morning.", False), ("O psekasmos ginetai.", False),
     ("", False)],
)
def test_greek_script_guard(text, ok):
    assert guards.greek_script_ok(text) is ok


def test_lexical_overlap_accent_fold_and_miss():
    assert guards.lexical_overlap_with_context("Ο ΔΑΚΟΣ ΤΗΣ ΕΛΙΑΣ ΠΡΟΣΒΑΛΛΕΙ", CTX)
    assert not guards.lexical_overlap_with_context("το σιτάρι σπέρνεται τον Νοέμβριο", CTX)
    assert not guards.lexical_overlap_with_context("olive fly", CTX)


def test_old_citation_name_is_a_deprecated_alias():
    assert guards.cites_context_fragment is guards.lexical_overlap_with_context
    # a paraphrase with the same facts but no shared 4-gram is NOT overlap: the guard is not a grounding check
    assert not guards.lexical_overlap_with_context("η ελιά προσβάλλεται από δάκο το καλοκαίρι", CTX)


def test_not_found_gate_boundaries():
    assert guards.not_found(None, 0.3) and guards.not_found(0.29, 0.3)
    assert not guards.not_found(0.3, 0.3)


# --- bundle -----------------------------------------------------------------------------------------------

def _bundle(dtype="int8"):
    chunks = [c for i, d in enumerate(DOCS) for c in chunk_text(d, f"d{i}")]
    return build_bundle(chunks, fake_embedder([c.text for c in chunks]), "fake-embed", "rev1", dtype)


@pytest.mark.parametrize("dtype", ["fp32", "fp16", "int8"])
def test_bundle_roundtrip(tmp_path, dtype):
    b = _bundle(dtype)
    save_bundle(b, tmp_path)
    loaded = load_bundle(tmp_path, "fake-embed", "rev1")
    assert loaded.chunks == b.chunks and loaded.manifest == b.manifest
    assert np.array_equal(loaded.dense.matrix, b.dense.matrix)
    assert loaded.bm25.scores("ελιας") == b.bm25.scores("ελιας")


@pytest.mark.parametrize(("emb", "rev"), [("other", "rev1"), ("fake-embed", "rev2")])
def test_bundle_refuses_mismatched_embedder(tmp_path, emb, rev):
    save_bundle(_bundle(), tmp_path)
    with pytest.raises(BundleMismatch, match="embedder"):
        load_bundle(tmp_path, emb, rev)


def test_bundle_refuses_tampered_corpus_and_normaliser(tmp_path):
    save_bundle(_bundle(), tmp_path)
    chunks = json.loads((tmp_path / "chunks.json").read_text(encoding="utf-8"))
    chunks[0]["text"] += "x"
    (tmp_path / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(BundleMismatch, match="fingerprint"):
        load_bundle(tmp_path, "fake-embed", "rev1")
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    manifest["normaliser_version"] = "old"
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(BundleMismatch, match="normaliser"):
        load_bundle(tmp_path, "fake-embed", "rev1")


# --- pipeline ---------------------------------------------------------------------------------------------

def _pipeline(generator=None, min_score=0.3):
    return RagPipeline(_bundle("fp32"), fake_embedder, generator, top_k=2, min_dense_score=min_score)


@pytest.mark.parametrize(
    ("question", "expected_doc"),
    [("δακος ελιας", "d0"), ("ψεκασμός ελιάς", "d1"), ("psekasmos elias", "d3"), ("olive fly control", "d4")],
)
def test_pipeline_retrieves_greek_greeklish_english(question, expected_doc):
    res = _pipeline().run(question)
    assert not res.not_found
    assert expected_doc in {h.doc_id for h in res.hits}, f"{question!r} -> {[h.doc_id for h in res.hits]}"


def test_pipeline_not_found_gate_skips_generator():
    calls = []
    res = _pipeline(lambda q, p: calls.append(q) or "x").run("zzz qqq ξξξ")
    assert res.not_found and res.hits == [] and calls == []
    assert _pipeline(min_score=1.0).run("δακος ελιας").not_found  # cosine bound is (0, 1]; was 2.0


def test_pipeline_records_gate_threshold_as_placeholder_by_default():
    p = _pipeline()
    assert p.settings()["min_dense_score_calibrated"] is False and p.settings()["min_dense_score"] == 0.3
    assert p.settings()["gate_status"] == "placeholder" and p.settings()["gate_score"] == "cosine"
    g = p.run("δακος ελιας").gate
    assert g["status"] == "placeholder" and g["calibrated"] is False and g["min_dense_score"] == 0.3
    assert g["score_name"] == "cosine" and g["score"] is not None
    assert p.run("zzz qqq ξξξ").gate["calibrated"] is False  # also on refusals


def test_legacy_threshold_calibrated_bool_is_retired():
    with pytest.raises(ValueError, match="retired"):
        RagPipeline(_bundle("fp32"), fake_embedder, None, min_dense_score=0.42, threshold_calibrated=True)
    real = GateConfig("cosine", 0.42, "calibrated", "results/real.json", 50, "real Greek sources",
                      results_sha256="ab" * 32)
    cal = RagPipeline(_bundle("fp32"), fake_embedder, None, gate=real)
    assert cal.settings()["min_dense_score"] == 0.42 and cal.run("δακος ελιας").gate["calibrated"] is True


def test_margin_gate_uses_manifest_block_and_old_bundle_keeps_placeholder(tmp_path):
    fp = _bundle("fp32").manifest.corpus_fingerprint
    block = GateConfig("margin", 0.2, "provisional_synthetic", "results/x.json", 10, "INVENTED",
                       corpus_fingerprint=fp).to_dict()
    b = build_bundle(_bundle("fp32").chunks, fake_embedder([c.text for c in _bundle("fp32").chunks]), "fake-embed",
                     "rev1", "fp32", gate=block)
    save_bundle(b, tmp_path)
    loaded = load_bundle(tmp_path, "fake-embed", "rev1")
    p = RagPipeline(loaded, fake_embedder, None, top_k=2)
    g = p.run("δακος ελιας").gate
    got = (g["score_name"], g["threshold"], g["status"], g["calibrated"])
    assert got == ("margin", 0.2, "provisional_synthetic", False)
    assert "min_dense_score" not in g and g["results_file"] == "results/x.json"
    old = RagPipeline(_bundle("fp32"), fake_embedder, None, top_k=2)
    assert old.gate == GateConfig.placeholder()
    save_bundle(_bundle("fp32"), tmp_path / "old")
    assert "gate" not in json.loads((tmp_path / "old" / "manifest.json").read_text())


def test_gate_block_for_another_index_falls_back_to_the_placeholder_and_says_so(tmp_path):
    chunks = _bundle("fp32").chunks
    vectors = fake_embedder([c.text for c in chunks])
    other = GateConfig("margin", 0.2, "provisional_synthetic", "results/x.json", 10, "INVENTED",
                       corpus_fingerprint="ef" * 32).to_dict()
    missing = {k: v for k, v in other.items() if k != "corpus_fingerprint"}
    for name, block, why in (("mismatch", other, "corpus_fingerprint_mismatch"),
                             ("missing", missing, "corpus_fingerprint_missing")):
        save_bundle(build_bundle(chunks, vectors, "fake-embed", "rev1", "fp32", gate=block), tmp_path / name)
        p = RagPipeline(load_bundle(tmp_path / name, "fake-embed", "rev1"), fake_embedder, None, top_k=2)
        assert p.gate == GateConfig.placeholder() and p.gate_fallback == why
        assert p.run("δακος ελιας").gate["fallback"] == why and p.settings()["gate_fallback"] == why


def test_in_memory_bundle_with_invalid_gate_block_raises_bundle_mismatch_not_a_raw_gate_error():
    bad = {"score": "margin", "threshold": 0.2, "status": "calibrated"}
    chunks = _bundle("fp32").chunks
    b = build_bundle(chunks, fake_embedder([c.text for c in chunks]), "fake-embed", "rev1", "fp32", gate=bad)
    with pytest.raises(BundleMismatch, match="gate"):
        RagPipeline(b, fake_embedder, None)


def test_bundle_with_invalid_gate_block_is_refused(tmp_path):
    bad = {"score": "margin", "threshold": 0.2, "status": "calibrated"}  # claims calibrated, names no results
    chunks = _bundle("fp32").chunks
    vectors = fake_embedder([c.text for c in chunks])
    save_bundle(build_bundle(chunks, vectors, "fake-embed", "rev1", "fp32", gate=bad), tmp_path)
    with pytest.raises(BundleMismatch, match="gate"):
        load_bundle(tmp_path, "fake-embed", "rev1")


def test_pipeline_generator_and_guard_flags():
    res = _pipeline(lambda q, p: "Ο δάκος της ελιάς προσβάλλει τους καρπούς").run("δάκος ελιάς")
    assert res.answer and res.guard_flags == {
        "degenerate_repetition": False, "context_dump": False, "non_greek": False, "no_context_overlap": False,
    }
    bad = _pipeline(lambda q, p: "totally unrelated english text here").run("δάκος ελιάς")
    assert bad.guard_flags["non_greek"] and bad.guard_flags["no_context_overlap"]


@pytest.mark.parametrize(
    ("greeklish_query", "expected_doc", "plain_misses"),
    # plain_misses: the untransformed pipeline fails this query (the fake hash embedder can collide on others)
    [("dakos elias", "d0", False), ("o psekasmos tis elias", "d1", True), ("sitari", "d2", True),
     ("ΨΕΚΑΣΜΟΣ ελιας", "d1", False)],  # fmt: skip
)
def test_greeklish_queries_through_pipeline_with_query_transform(greeklish_query, expected_doc, plain_misses):
    vocab = greeklish.Vocabulary.from_texts(DOCS)

    def transform(q: str) -> list[str]:
        return list(greeklish.process(q, vocab).matching_texts)

    plain = _pipeline().run(greeklish_query)
    res = RagPipeline(_bundle("fp32"), fake_embedder, None, top_k=2, query_transform=transform).run(greeklish_query)
    assert expected_doc in {h.doc_id for h in res.hits}, f"{greeklish_query!r} -> {res.query_variants}"
    assert res.query_variants and res.query_variants != [greeklish_query]
    if plain_misses:
        assert expected_doc not in {h.doc_id for h in plain.hits}, "transform adds nothing for this query"


def test_query_transform_english_and_none_are_unchanged():
    vocab = greeklish.Vocabulary.from_texts(DOCS)
    base = _pipeline().run("olive fly control")
    via = RagPipeline(
        _bundle("fp32"), fake_embedder, None, top_k=2, min_dense_score=0.3,
        query_transform=lambda q: greeklish.process(q, vocab).matching_texts,
    ).run("olive fly control")  # fmt: skip
    assert [h.doc_id for h in via.hits] == [h.doc_id for h in base.hits]
    assert base.query_variants == ["olive fly control"]
    assert RagPipeline(_bundle("fp32"), fake_embedder, query_transform=lambda q: [" "]).retrieve("δακος ελιας")[0]


# --- conformance vectors ----------------------------------------------------------------------------------

def test_conformance_files_match_reference_output():
    built = _load_generator().build()
    for name, expected in built.items():
        stored = json.loads((CONF / f"{name}.json").read_text(encoding="utf-8"))
        assert stored == json.loads(json.dumps(expected)), f"{name}.json drifted: rerun generate.py on purpose"


def test_conformance_normalise_known_answers():
    stored = json.loads((CONF / "normalise.json").read_text(encoding="utf-8"))
    assert stored, "no normalise vectors"
    for case in stored:
        assert normalize(case["in"], fold_accents=case["fold"]) == case["out"]
    assert any(c["in"] == "psekasmos elias" and c["out"] == "psekasmos elias" for c in stored)
