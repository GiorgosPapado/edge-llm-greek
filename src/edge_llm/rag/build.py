"""Build a retrieval bundle from a corpus directory: read .txt/.md/.jsonl, chunk 900/120, embed, save + mobile export.

The embedder is injected (anything with ``embed_passages(list[str]) -> ndarray``), so this module needs no model and
the offline test uses a fake. The corpus must be public/synthetic text: private farmer data stays out of bundles
unless the caller points at ``data/private/`` on purpose.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

import numpy as np

from edge_llm.rag.bundle import Bundle, build_bundle, save_bundle
from edge_llm.rag.chunking import DEFAULT_OVERLAP, DEFAULT_SIZE, Chunk, chunk_text

TEXT_SUFFIXES = (".txt", ".md")
SUFFIXES = (*TEXT_SUFFIXES, ".jsonl")


class PassageEmbedder(Protocol):
    def embed_passages(self, texts: list[str]) -> np.ndarray: ...


def _jsonl_docs(path: Path, doc_prefix: str) -> list[tuple[str, str]]:
    docs = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or "text" not in row:
            raise ValueError(f"{path}:{n}: each JSONL line needs a 'text' field")
        docs.append((str(row.get("id", f"{doc_prefix}:{n}")), str(row["text"])))
    return docs


def read_corpus(corpus_dir: Path) -> list[tuple[str, str]]:
    """(doc_id, text) for every .txt/.md/.jsonl file under ``corpus_dir``, in sorted path order (deterministic).

    A text file's doc id is its POSIX path relative to the corpus; a JSONL row's id is its ``id`` field (or
    ``<file>:<line>``). Raises if the directory has no usable document.
    """
    root = Path(corpus_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"corpus directory not found: {root}")
    docs: list[tuple[str, str]] = []
    for path in sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in SUFFIXES):
        rel = path.relative_to(root).as_posix()
        if path.suffix.lower() == ".jsonl":
            docs += _jsonl_docs(path, rel)
        else:
            docs.append((rel, path.read_text(encoding="utf-8")))
    docs = [(i, t) for i, t in docs if t.strip()]
    if not docs:
        raise ValueError(f"no non-empty .txt/.md/.jsonl documents under {root}")
    return docs


def chunk_corpus(docs: list[tuple[str, str]], size: int = DEFAULT_SIZE, overlap: int = DEFAULT_OVERLAP) -> list[Chunk]:
    """Chunk every document (900/120 by default)."""
    return [c for doc_id, text in docs for c in chunk_text(text, doc_id, size, overlap)]


def build_index(
    corpus_dir: Path, out_dir: Path, embedder: PassageEmbedder, embedder_id: str, embedder_revision: str,
    dtype: str = "fp32", size: int = DEFAULT_SIZE, overlap: int = DEFAULT_OVERLAP, batch_size: int = 64,
) -> Bundle:
    """Corpus -> chunks -> passage embeddings -> bundle in ``out_dir`` (fp32/int8 also write the mobile files)."""
    chunks = chunk_corpus(read_corpus(corpus_dir), size, overlap)
    if not chunks:
        raise ValueError("corpus produced no chunks")
    parts = [
        embedder.embed_passages([c.text for c in chunks[i : i + batch_size]])
        for i in range(0, len(chunks), batch_size)
    ]
    vectors = np.concatenate(parts)
    bundle = build_bundle(chunks, vectors, embedder_id, embedder_revision, dtype)
    save_bundle(bundle, Path(out_dir))
    return bundle
