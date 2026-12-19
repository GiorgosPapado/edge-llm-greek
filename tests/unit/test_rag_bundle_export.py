import json
import struct
from pathlib import Path

import numpy as np
import pytest

from edge_llm.rag.bundle import build_bundle, export_for_mobile, load_bundle, save_bundle
from edge_llm.rag.chunking import Chunk

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "conformance"
CHUNKS = [Chunk("δ", 0, 0, 9, "Ο δάκος"), Chunk("g", 1, 0, 9, "psekasmos"), Chunk("e", 2, 0, 9, "Olive fly")]
VECS = np.array([[1.0, 2.0, 3.0], [3.0, -1.0, 0.5], [0.0, 1.0, 0.0]], dtype=np.float32)


def test_fp32_bytes_little_endian_and_manifest(tmp_path):
    b = build_bundle(CHUNKS, VECS, "emb", "r1", "fp32")
    save_bundle(b, tmp_path)
    raw = (tmp_path / "vectors.bin").read_bytes()
    assert len(raw) == 3 * 3 * 4
    assert struct.unpack("<9f", raw) == tuple(b.dense.matrix.ravel().tolist())
    m = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert (m["vectors_dtype"], m["vectors_rows"], m["vectors_dim"], m["byte_order"]) == ("float32", 3, 3, "little")
    assert m["scales_file"] is None
    assert not (tmp_path / "scales.bin").exists()


def test_int8_bytes_and_scales(tmp_path):
    b = build_bundle(CHUNKS, VECS, "emb", "r1", "int8")
    save_bundle(b, tmp_path)
    assert (tmp_path / "vectors.bin").read_bytes() == b.dense.matrix.tobytes()
    assert struct.unpack("<3f", (tmp_path / "scales.bin").read_bytes()) == tuple(b.dense.scales.tolist())
    assert json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))["scales_file"] == "scales.bin"


def test_npz_still_loads_with_extra_manifest_keys(tmp_path):
    b = build_bundle(CHUNKS, VECS, "emb", "r1", "int8")
    save_bundle(b, tmp_path)
    loaded = load_bundle(tmp_path, "emb", "r1")
    assert np.array_equal(loaded.dense.matrix, b.dense.matrix)


def test_fp16_refused_not_mis_written(tmp_path):
    b = build_bundle(CHUNKS, VECS, "emb", "r1", "fp16")
    with pytest.raises(ValueError, match="fp16"):
        export_for_mobile(b, tmp_path / "out")
    save_bundle(b, tmp_path / "s")
    assert (tmp_path / "s" / "vectors.npz").exists()
    assert not (tmp_path / "s" / "vectors.bin").exists()


def test_committed_fixture_matches_python():
    exp = json.loads((FIXTURES / "bundle_expected.json").read_text(encoding="utf-8"))
    for dtype in ("fp32", "int8"):
        d = FIXTURES / f"bundle_{dtype}"
        b = load_bundle(d, exp["embedder_id"], exp["embedder_revision"])
        assert b.manifest.corpus_fingerprint == exp[dtype]["fingerprint"]
        sims = b.dense.similarities(np.array(exp["query"], dtype=np.float32))
        assert np.allclose(sims, exp[dtype]["similarities"], atol=1e-6)
        raw = np.fromfile(d / "vectors.bin", dtype="<f4" if dtype == "fp32" else "i1")
        assert np.array_equal(raw.reshape(b.dense.matrix.shape), b.dense.matrix)
