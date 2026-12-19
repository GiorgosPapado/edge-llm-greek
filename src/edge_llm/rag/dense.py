"""Exact cosine search over an fp32 / fp16 / int8 matrix. The embedder is injected (no model download here)."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

Embedder = Callable[[list[str]], np.ndarray]
DTYPES = ("fp32", "fp16", "int8")


def _unit_rows(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float32)
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.where(norms == 0, 1.0, norms)


class DenseIndex:
    """Rows are L2-normalised on build; int8 uses one scale per row (scale = max|x| / 127)."""

    def __init__(self, matrix: np.ndarray, dtype: str, scales: np.ndarray | None = None) -> None:
        if dtype not in DTYPES:
            raise ValueError(f"dtype must be one of {DTYPES}")
        if dtype == "int8" and scales is None:
            raise ValueError("int8 matrix needs scales")
        self.matrix = matrix
        self.dtype = dtype
        self.scales = scales

    @classmethod
    def from_vectors(cls, vectors: np.ndarray, dtype: str = "fp32") -> DenseIndex:
        unit = _unit_rows(vectors)
        if dtype == "fp32":
            return cls(unit, dtype)
        if dtype == "fp16":
            return cls(unit.astype(np.float16), dtype)
        if dtype == "int8":
            scales = np.abs(unit).max(axis=1) / 127.0
            scales = np.where(scales == 0, 1.0, scales).astype(np.float32)
            q = np.clip(np.rint(unit / scales[:, None]), -127, 127).astype(np.int8)
            return cls(q, dtype, scales)
        raise ValueError(f"dtype must be one of {DTYPES}")

    @classmethod
    def from_texts(cls, texts: list[str], embedder: Embedder, dtype: str = "fp32") -> DenseIndex:
        return cls.from_vectors(embedder(texts), dtype)

    def __len__(self) -> int:
        return int(self.matrix.shape[0])

    def dequantized(self) -> np.ndarray:
        m = self.matrix.astype(np.float32)
        if self.dtype == "int8":
            m = m * self.scales[:, None]
        return m

    def similarities(self, query_vec: np.ndarray) -> np.ndarray:
        q = _unit_rows(np.asarray(query_vec, dtype=np.float32).reshape(1, -1))[0]
        return self.dequantized() @ q

    def top_k(self, query_vec: np.ndarray, k: int = 10) -> list[tuple[int, float]]:
        sims = self.similarities(query_vec)
        order = sorted(range(len(sims)), key=lambda i: (-float(sims[i]), i))[:k]
        return [(i, float(sims[i])) for i in order]

    def search(self, query: str, embedder: Embedder, k: int = 10) -> list[tuple[int, float]]:
        return self.top_k(embedder([query])[0], k)
