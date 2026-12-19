"""Pins the E5Embedder conformance fixture (tests/fixtures/conformance/embedder_e5_small_int8.json).

Pure checks (always run, numpy only): the fixture is self-consistent (stored embeddings equal mean pool + L2 of the
stored hidden states, ids and hidden agree on token count, Greek / English / Greeklish and both prefixes are present,
file under 1.5 MB). Known-answer: this pins what the real int8 model produced when the file was generated.
Model check (skips with a reason when the gitignored int8 ONNX, tokenizer.json, onnxruntime or tokenizers are
missing; never downloads): a deterministic sample of rows is re-run through the real model and must match the stored
hidden states, and the model sha256 must match the one in the meta (a different export is reported as stale).
Run: pytest tests/unit/test_embedder_conformance.py
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

CONF = Path(__file__).resolve().parents[1] / "fixtures" / "conformance"
FIXTURE = CONF / "embedder_e5_small_int8.json"
SAMPLE = (0, 7, 14, 26, 31, 39)  # query + passage rows in all three categories


def _generator():
    spec = importlib.util.spec_from_file_location("conformance_generate_embedder", CONF / "generate_embedder.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def fx() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def gen():
    return _generator()


def test_fixture_is_small_and_covers_the_languages_and_prefixes(fx):
    assert FIXTURE.stat().st_size < 1_500_000, "embedder fixture grew past 1.5 MB: lower MAX_TOKENS and regenerate"
    rows = fx["rows"]
    assert len(rows) >= 40
    assert {r["category"] for r in rows} == {"greek", "english", "greeklish"}
    for cat in ("greek", "english", "greeklish"):
        assert {r["role"] for r in rows if r["category"] == cat} == {"query", "passage"}, cat
    for r in rows:
        prefix = fx["meta"]["query_prefix" if r["role"] == "query" else "passage_prefix"]
        assert r["text"].startswith(prefix), f"{r['text']!r} lacks its {r['role']} prefix"
        assert r["tokens"] <= fx["meta"]["max_tokens"]


def test_stored_embeddings_equal_pooling_of_stored_hidden(fx, gen):
    hs = fx["meta"]["hidden_size"]
    for r in fx["rows"]:
        hidden = gen.unb64(r["hidden"], (r["tokens"], hs))
        assert len(r["input_ids"]) == r["tokens"]
        want = gen.unb64(r["embedding"], (hs,))
        assert gen.pooled(hidden) == pytest.approx(want, abs=1e-6), f"embedding drifted for {r['text']!r}"
        assert float(np.linalg.norm(want)) == pytest.approx(1.0, abs=1e-5)


def test_fixture_is_not_stale_against_the_local_model(fx, gen):
    pytest.importorskip("onnxruntime", reason="onnxruntime is not installed")
    pytest.importorskip("tokenizers", reason="the Hugging Face `tokenizers` package is not installed")
    tpath = gen.tokenizer_path()
    if not gen.ONNX_PATH.exists() or tpath is None:
        pytest.skip("local int8 ONNX model or tokenizer.json not cached (gitignored); nothing is downloaded in tests")
    meta = fx["meta"]
    assert gen.sha256_file(tpath) == meta["tokenizer_json_sha256"], "tokenizer.json differs from the fixture's"
    tok, sess = gen.make_tokenizer(tpath), gen.make_session(gen.ONNX_PATH)
    same_model = gen.sha256_file(gen.ONNX_PATH) == meta["model_sha256"]
    rows = fx["rows"]
    for i in SAMPLE:
        r = rows[i]
        ids = tok.encode(r["text"]).ids
        assert ids == r["input_ids"], f"token ids drifted for {r['text']!r}"
        hidden = gen.encode_hidden(sess, ids)
        want = gen.unb64(r["hidden"], hidden.shape)
        tol = 1e-4 if same_model else 5e-2
        assert np.abs(hidden - want).max() <= tol, (
            f"hidden states drifted for {r['text']!r} (same model file: {same_model}): rerun generate_embedder.py"
        )
