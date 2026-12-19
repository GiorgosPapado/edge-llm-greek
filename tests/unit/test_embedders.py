"""Offline tests for rag/embedders.py, rag/build.py, the embedder registry and the build-index CLI.

Pins: registry honesty (pinned revisions, unverified licences, remote-code model not evaluated), prefix roles,
pooling, batching, no import-time heavy loads, corpus reading + chunking + bundle with mobile export, English
question fixture integrity. Needs nothing (no weights, network, torch or onnx). Text is Greek, English and Greeklish.
Run: pytest tests/unit/test_embedders.py
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from edge_llm.cli import main
from edge_llm.rag import embedders as emb
from edge_llm.rag.build import build_index, chunk_corpus, read_corpus
from edge_llm.rag.bundle import load_bundle
from edge_llm.rag.pipeline import RagPipeline

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "eval" / "synthetic_retrieval"
DIM = 64
TEXTS = ["Ο δάκος της ελιάς", "Olive fruit fly traps", "O dakos tis elias", "Η άδεια μητρότητας"]


def _fake_encoder(seen: list[list[str]] | None = None) -> emb.Encoder:
    """Hash words into DIM buckets (accent/case-folded by lower only): deterministic, no model."""

    def encode(texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        if seen is not None:
            seen.append(list(texts))
        words = [re.findall(r"\w+", t.lower()) or ["_"] for t in texts]
        t_max = max(len(w) for w in words)
        hidden = np.zeros((len(texts), t_max, DIM), dtype=np.float32)
        mask = np.zeros((len(texts), t_max), dtype=np.int64)
        for i, ws in enumerate(words):
            for j, w in enumerate(ws):
                hidden[i, j, sum(map(ord, w)) % DIM] = 1.0
                mask[i, j] = 1
        return hidden, mask

    return encode


def test_registry_pins_and_honesty():
    specs = emb.load_specs()
    assert {"multilingual-e5-small", "bge-m3", "embeddinggemma-300m", "gte-multilingual-base"} <= set(specs)
    for s in specs.values():
        assert s.licence_status == "unverified"
    for s in (specs["multilingual-e5-small"], specs["bge-m3"]):
        assert s.evaluated and re.fullmatch(r"[0-9a-f]{40}", s.revision)
    e5 = specs["multilingual-e5-small"]
    assert (e5.query_prefix, e5.passage_prefix, e5.pooling) == ("query: ", "passage: ", "mean")
    assert specs["bge-m3"].pooling == "cls"
    assert specs["gte-multilingual-base"].status == (
        "not evaluated: requires remote code, needs a reviewed/pinned-source decision by the owner"
    )
    assert specs["embeddinggemma-300m"].status.startswith("not evaluated: gated")
    with pytest.raises(ValueError, match="not evaluable"):
        emb.download_model(specs["gte-multilingual-base"], Path("unused"))


def test_registry_matches_licence_register_ids():
    import yaml

    register = {r["id"] for r in yaml.safe_load((ROOT / "data/registry/licences.yaml").read_text("utf-8"))["rows"]}
    assert {s.id for s in emb.load_specs().values()} <= register


def test_never_trusts_remote_code_or_cuda():
    src = (ROOT / "src/edge_llm/rag/embedders.py").read_text(encoding="utf-8")
    assert "trust_remote_code=True" not in src
    assert ".cuda(" not in src
    assert emb.resolve_device() == "cpu"


def test_import_has_no_heavy_side_effects():
    heavy = "('torch', 'transformers', 'onnxruntime')"
    code = f"import sys, edge_llm.rag.embedders; print(any(m in sys.modules for m in {heavy}))"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60,
                          env={**__import__("os").environ, "PYTHONPATH": str(ROOT / "src")}, check=True)  # fmt: skip
    assert done.stdout.strip() == "False"


def test_pool_mean_ignores_padding_and_cls_takes_first():
    hidden = np.array([[[1.0, 0.0], [3.0, 4.0], [100.0, 100.0]]], dtype=np.float32)
    mask = np.array([[1, 1, 0]])
    assert np.allclose(emb.pool(hidden, mask, "mean"), [[2.0, 2.0]])
    assert np.allclose(emb.pool(hidden, mask, "cls"), [[1.0, 0.0]])
    with pytest.raises(ValueError):
        emb.pool(hidden, mask[:, :2], "mean")
    with pytest.raises(ValueError):
        emb.pool(hidden, mask, "max")


def test_l2_normalise_unit_rows_and_zero_row():
    out = emb.l2_normalise(np.array([[3.0, 4.0], [0.0, 0.0]]))
    assert np.allclose(np.linalg.norm(out[0]), 1.0) and np.allclose(out[1], 0.0)


def test_prefix_roles_and_batching_preserve_order():
    seen: list[list[str]] = []
    e = emb.TextEmbedder(_fake_encoder(seen), "mean", "query: ", "passage: ", batch_size=3)
    p = e.embed_passages(TEXTS + ["extra"])
    assert [len(b) for b in seen] == [3, 2]
    assert all(t.startswith("passage: ") for b in seen for t in b)
    q = e(TEXTS)
    assert seen[-2][0] == "query: " + TEXTS[0]
    assert p.shape == (5, DIM) and q.shape == (4, DIM)
    assert np.allclose(np.linalg.norm(p, axis=1), 1.0)
    single = e.embed_passages([TEXTS[1]])
    assert np.allclose(single[0], p[1], atol=1e-6)  # batch composition must not change a row
    assert e.embed_queries([]).shape[0] == 0


def test_cosine_parity_identical_and_orthogonal():
    a = np.eye(3, dtype=np.float32)
    assert emb.cosine_parity(a, a)["min"] == pytest.approx(1.0)
    assert emb.cosine_parity(a, np.roll(a, 1, axis=1))["mean"] == pytest.approx(0.0)
    with pytest.raises(ValueError):
        emb.cosine_parity(a, a[:2])


def test_model_bytes_counts_sidecars(tmp_path):
    (tmp_path / "model.onnx").write_bytes(b"x" * 10)
    (tmp_path / "model.onnx_data").write_bytes(b"y" * 5)
    assert emb.model_bytes(tmp_path / "model.onnx") == 15


def test_english_questions_fixture_integrity():
    ids = {json.loads(line)["id"] for line in (DATA / "passages.jsonl").read_text("utf-8").splitlines() if line}
    rows = [json.loads(line) for line in (DATA / "questions_en.jsonl").read_text("utf-8").splitlines() if line]
    assert len(rows) == 40 and len({r["qid"] for r in rows}) == 40
    assert all(r["gold"] and set(r["gold"]) <= ids and r["language"] == "en" for r in rows)


def _corpus(tmp_path: Path) -> Path:
    c = tmp_path / "corpus"
    (c / "sub").mkdir(parents=True)
    (c / "a.txt").write_text("Ο δάκος της ελιάς εμφανίζεται το καλοκαίρι. " * 40, encoding="utf-8")
    (c / "sub" / "b.md").write_text("# Olive fruit fly\nTraps with pheromone help monitoring.", encoding="utf-8")
    rows = [{"id": "g1", "text": "O dakos tis elias kai oi pagides"}, {"text": "Η άδεια μητρότητας"}, {"text": "  "}]
    (c / "c.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n\n", encoding="utf-8")
    (c / "ignored.bin").write_bytes(b"\x00")
    return c


def test_read_corpus_sorted_ids_and_skips_blank(tmp_path):
    docs = read_corpus(_corpus(tmp_path))
    assert [d for d, _ in docs] == ["a.txt", "g1", "c.jsonl:2", "sub/b.md"]
    chunks = chunk_corpus(docs)
    assert max(len(c.text) for c in chunks) <= 900
    assert sum(c.doc_id == "a.txt" for c in chunks) > 1


def test_read_corpus_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_corpus(tmp_path / "nope")
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="no non-empty"):
        read_corpus(tmp_path / "empty")
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "x.jsonl").write_text('{"id": "a"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="'text'"):
        read_corpus(bad)


@pytest.mark.parametrize("dtype", ["fp32", "int8"])
def test_build_index_roundtrip_and_mobile_files(tmp_path, dtype):
    e = emb.TextEmbedder(_fake_encoder(), "mean", "", "passage: ", batch_size=2)
    out = tmp_path / "bundle"
    b = build_index(_corpus(tmp_path), out, e, "fake-embedder", "rev-1", dtype, batch_size=2)
    manifest = json.loads((out / "manifest.json").read_text("utf-8"))
    assert manifest["vectors_dtype"] == ("float32" if dtype == "fp32" else "int8")
    cells = b.manifest.n_chunks * b.manifest.dim
    assert (out / "vectors.bin").stat().st_size == cells * (4 if dtype == "fp32" else 1)
    assert (out / "scales.bin").exists() == (dtype == "int8")
    again = load_bundle(out, "fake-embedder", "rev-1")
    assert again.manifest.corpus_fingerprint == b.manifest.corpus_fingerprint
    hits, _ = RagPipeline(again, e).retrieve("O dakos tis elias")
    assert hits and hits[0].doc_id in {"g1", "a.txt"}  # Greeklish query finds the Greeklish passage by BM25/dense


def test_cli_build_index_refuses_unusable_embedders(tmp_path, capsys):
    base = ["build-index", "--corpus", str(tmp_path), "--out", str(tmp_path / "o")]
    assert main([*base, "--embedder", "gte-multilingual-base"]) == 2
    assert "requires remote code" in capsys.readouterr().err
    assert main([*base, "--embedder", "embeddinggemma-300m"]) == 2
    assert main([*base, "--embedder", "does-not-exist"]) == 2
