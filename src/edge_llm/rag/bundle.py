"""Versioned index bundle: chunks, vectors, BM25 stats and a manifest. The loader refuses a mismatched embedder.

Layout of a bundle directory: manifest.json, chunks.json, bm25.json, vectors.npz (no pickles).

Mobile export (fp32 and int8 bundles; written by ``save_bundle`` and ``export_for_mobile``) adds raw files that
the Dart loader reads without numpy:

- ``vectors.bin``: row-major matrix, ``n_chunks * dim`` cells, little-endian, no header.
  fp32: IEEE-754 float32 (4 bytes per cell). int8: signed int8 (1 byte per cell).
- ``scales.bin`` (int8 only): ``n_chunks`` little-endian float32 per-row scales (dequantised = int8 * scale).
- ``manifest.json`` records ``vectors_file``, ``vectors_dtype`` (``float32``/``int8``), ``vectors_rows``,
  ``vectors_dim``, ``byte_order`` (``little``) and ``scales_file`` (null for fp32).

fp16 matrices are refused by ``export_for_mobile`` (the device has no fp16 reader); ``save_bundle`` still writes
their npz and simply omits the raw files.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from edge_llm.rag.bm25 import BM25Index
from edge_llm.rag.chunking import Chunk
from edge_llm.rag.dense import DenseIndex
from edge_llm.rag.gate import GateConfig, GateConfigError

BUNDLE_VERSION = 1
NORMALISER_VERSION = "normalize-v1"  # bump when edge_llm.text.normalize changes behaviour


class BundleMismatch(ValueError):
    """The bundle cannot be used with the installed embedder / normaliser, or it is corrupt."""


@dataclass(frozen=True)
class Manifest:
    bundle_version: int
    embedder_id: str
    embedder_revision: str
    normaliser_version: str
    corpus_fingerprint: str
    dense_dtype: str
    n_chunks: int
    dim: int
    gate: dict | None = None  # optional not-found gate block (see rag/gate.py GateConfig); absent -> placeholder


def manifest_dict(m: Manifest) -> dict:
    """Manifest as JSON data; an absent gate block is omitted (old bundles stay byte-identical)."""
    return {k: v for k, v in asdict(m).items() if not (k == "gate" and v is None)}


@dataclass
class Bundle:
    manifest: Manifest
    chunks: list[Chunk]
    bm25: BM25Index
    dense: DenseIndex


def corpus_fingerprint(chunks: list[Chunk]) -> str:
    """SHA-256 over chunk ids and texts, length-prefixed so boundaries cannot collide."""
    h = hashlib.sha256()
    for c in chunks:
        for part in (c.chunk_id, c.text):
            data = part.encode("utf-8")
            h.update(len(data).to_bytes(8, "big"))
            h.update(data)
    return h.hexdigest()


def build_bundle(
    chunks: list[Chunk], vectors: np.ndarray, embedder_id: str, embedder_revision: str, dense_dtype: str = "fp32",
    fold_accents: bool = True, gate: dict | None = None,
) -> Bundle:
    if len(chunks) != len(vectors):
        raise ValueError("one vector per chunk required")
    dense = DenseIndex.from_vectors(vectors, dense_dtype)
    manifest = Manifest(
        BUNDLE_VERSION, embedder_id, embedder_revision, NORMALISER_VERSION, corpus_fingerprint(chunks),
        dense_dtype, len(chunks), int(np.asarray(vectors).shape[1]), gate,
    )
    bm25 = BM25Index.build([c.text for c in chunks], fold_accents=fold_accents)
    return Bundle(manifest, chunks, bm25, dense)


def save_bundle(bundle: Bundle, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "manifest.json").write_text(json.dumps(manifest_dict(bundle.manifest), indent=2), encoding="utf-8")
    (directory / "chunks.json").write_text(
        json.dumps([asdict(c) for c in bundle.chunks], ensure_ascii=False), encoding="utf-8"
    )
    (directory / "bm25.json").write_text(json.dumps(bundle.bm25.to_dict(), ensure_ascii=False), encoding="utf-8")
    if bundle.dense.dtype in MOBILE_DTYPES:
        export_for_mobile(bundle, directory)
    arrays = {"matrix": bundle.dense.matrix}
    if bundle.dense.scales is not None:
        arrays["scales"] = bundle.dense.scales
    np.savez(directory / "vectors.npz", **arrays)


MOBILE_DTYPES = ("fp32", "int8")


def export_for_mobile(bundle: Bundle, directory: Path) -> None:
    """Write vectors.bin (+ scales.bin for int8) and record the layout in manifest.json. fp16 is refused."""
    dense = bundle.dense
    if dense.dtype not in MOBILE_DTYPES:
        raise ValueError(f"mobile export supports {MOBILE_DTYPES}, not {dense.dtype}; re-embed or convert first")
    m = bundle.manifest
    want = np.float32 if dense.dtype == "fp32" else np.int8
    matrix = np.asarray(dense.matrix)
    if matrix.dtype != want or matrix.shape != (m.n_chunks, m.dim):
        raise ValueError(f"matrix {matrix.dtype}{matrix.shape} != manifest {dense.dtype} ({m.n_chunks}, {m.dim})")
    directory.mkdir(parents=True, exist_ok=True)
    little = np.ascontiguousarray(matrix).astype(matrix.dtype.newbyteorder("<"))
    (directory / "vectors.bin").write_bytes(little.tobytes())
    scales_file = None
    if dense.dtype == "int8":
        scales = np.asarray(dense.scales, dtype="<f4")
        if scales.shape != (m.n_chunks,):
            raise ValueError("int8 export needs one scale per row")
        (directory / "scales.bin").write_bytes(scales.tobytes())
        scales_file = "scales.bin"
    data = manifest_dict(m)
    data.update(
        vectors_file="vectors.bin", vectors_dtype="float32" if dense.dtype == "fp32" else "int8",
        vectors_rows=m.n_chunks, vectors_dim=m.dim, byte_order="little", scales_file=scales_file,
    )
    (directory / "manifest.json").write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_bundle(directory: Path, embedder_id: str, embedder_revision: str) -> Bundle:
    """Load a bundle; raise BundleMismatch on a different embedder id/revision, normaliser, version or corpus."""
    raw = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    manifest = Manifest(**{k: raw[k] for k in Manifest.__dataclass_fields__ if k in raw})
    if manifest.bundle_version != BUNDLE_VERSION:
        raise BundleMismatch(f"bundle version {manifest.bundle_version} != {BUNDLE_VERSION}")
    if (manifest.embedder_id, manifest.embedder_revision) != (embedder_id, embedder_revision):
        have = f"{manifest.embedder_id}@{manifest.embedder_revision}"
        raise BundleMismatch(f"embedder {have} != installed {embedder_id}@{embedder_revision}")
    if manifest.normaliser_version != NORMALISER_VERSION:
        raise BundleMismatch(f"normaliser {manifest.normaliser_version} != {NORMALISER_VERSION}")
    if manifest.gate is not None:
        try:
            GateConfig.from_dict(manifest.gate)
        except (GateConfigError, TypeError) as e:
            raise BundleMismatch(f"invalid gate block: {e}") from e
    chunks = [Chunk(**c) for c in json.loads((directory / "chunks.json").read_text(encoding="utf-8"))]
    if len(chunks) != manifest.n_chunks or corpus_fingerprint(chunks) != manifest.corpus_fingerprint:
        raise BundleMismatch("corpus fingerprint mismatch (chunks changed or corrupt)")
    bm25 = BM25Index.from_dict(json.loads((directory / "bm25.json").read_text(encoding="utf-8")))
    with np.load(directory / "vectors.npz", allow_pickle=False) as z:
        matrix = z["matrix"]
        scales = z["scales"] if "scales" in z.files else None
    if matrix.shape != (manifest.n_chunks, manifest.dim):
        raise BundleMismatch("vector matrix shape does not match manifest")
    return Bundle(manifest, chunks, bm25, DenseIndex(matrix, manifest.dense_dtype, scales))
