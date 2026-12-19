"""Opt-in integration test (marker `model`): a real multilingual-e5-small, never run by `make test`.

Pins: the pinned local model embeds Greek, English and Greeklish sensibly (dim 384, unit norm, the relevant passage
ranks first), and `build_index` produces a loadable bundle with mobile files from it.
Needs: `embed` extra (torch, transformers) and the model in models/embed/multilingual-e5-small at the revision in
data/registry/embedders.yaml; otherwise it skips with the reason.
Run: python -m pytest -q -rs -m model tests/integration/test_embedders_real.py
"""
from pathlib import Path

import numpy as np
import pytest

from edge_llm.rag import embedders as emb
from edge_llm.rag.build import build_index
from edge_llm.rag.bundle import load_bundle

MODEL_DIR = Path(__file__).resolve().parents[2] / "models" / "embed" / "multilingual-e5-small"
PASSAGES = [
    "Ο δάκος της ελιάς εμφανίζεται συνήθως το καλοκαίρι. Οι παγίδες με φερομόνη βοηθούν στην παρακολούθηση.",
    "Η άδεια μητρότητας διαρκεί εννέα μήνες και το επίδομα καταβάλλεται από τον ΕΦΚΑ.",
    "Το τρακτέρ πρέπει να έχει ετήσιο τεχνικό έλεγχο και ασφάλιση.",
]
QUERIES = [  # (query, index of the relevant passage)
    ("Πώς παρακολουθώ τον δάκο της ελιάς;", 0),
    ("How long is maternity leave?", 1),
    ("o dakos tis elias pagides", 0),
]


def _embedder() -> emb.TextEmbedder:
    pytest.importorskip("torch", reason="needs the `embed` extra (torch)")
    pytest.importorskip("transformers", reason="needs the `embed` extra (transformers)")
    if not (MODEL_DIR / "config.json").is_file():
        pytest.skip(f"model not downloaded: {MODEL_DIR} (see data/registry/embedders.yaml for the pinned revision)")
    spec = emb.load_specs()["multilingual-e5-small"]
    return emb.embedder_from_spec(spec, emb.torch_encoder(MODEL_DIR, spec.max_length, threads=4))


@pytest.mark.model
def test_real_e5_embeds_and_ranks_greek_english_greeklish():
    e = _embedder()
    p = e.embed_passages(PASSAGES)
    assert p.shape == (3, 384) and np.allclose(np.linalg.norm(p, axis=1), 1.0, atol=1e-4)
    q = e.embed_queries([t for t, _ in QUERIES])
    for i, (text, want) in enumerate(QUERIES):
        assert int(np.argmax(p @ q[i])) == want, f"wrong top passage for {text!r}"


@pytest.mark.model
def test_real_e5_build_index_roundtrip(tmp_path):
    e = _embedder()
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "p.txt").write_text("\n\n".join(PASSAGES), encoding="utf-8")
    spec = emb.load_specs()["multilingual-e5-small"]
    b = build_index(corpus, tmp_path / "bundle", e, spec.id, spec.revision, "int8")
    assert b.manifest.dim == 384 and (tmp_path / "bundle" / "vectors.bin").is_file()
    assert load_bundle(tmp_path / "bundle", spec.id, spec.revision).manifest.n_chunks == b.manifest.n_chunks
