"""Own BM25 (Okapi, k1=1.5, b=0.75) over normalised text, with an accent-fold option."""
from __future__ import annotations

import math
import re
from collections import Counter

from edge_llm.text.normalize import normalize

_WORD = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str, fold_accents: bool = True) -> list[str]:
    """Normalise (optionally folding accents) then split on word characters."""
    return _WORD.findall(normalize(text, fold_accents=fold_accents))


class BM25Index:
    """BM25 with idf = ln(1 + (N - df + 0.5) / (df + 0.5)) (never negative)."""

    def __init__(self, k1: float = 1.5, b: float = 0.75, fold_accents: bool = True) -> None:
        self.k1 = k1
        self.b = b
        self.fold_accents = fold_accents
        self.doc_len: list[int] = []
        self.df: dict[str, int] = {}
        self.postings: dict[str, dict[int, int]] = {}

    @classmethod
    def build(cls, texts: list[str], k1: float = 1.5, b: float = 0.75, fold_accents: bool = True) -> BM25Index:
        idx = cls(k1, b, fold_accents)
        for i, text in enumerate(texts):
            tokens = tokenize(text, fold_accents)
            idx.doc_len.append(len(tokens))
            for term, tf in Counter(tokens).items():
                idx.postings.setdefault(term, {})[i] = tf
        idx.df = {t: len(p) for t, p in idx.postings.items()}
        return idx

    @property
    def n_docs(self) -> int:
        return len(self.doc_len)

    @property
    def avgdl(self) -> float:
        return sum(self.doc_len) / len(self.doc_len) if self.doc_len else 0.0

    def idf(self, term: str) -> float:
        df = self.df.get(term, 0)
        return math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))

    def scores(self, query: str) -> list[float]:
        """Score of every document for ``query`` (0.0 for docs sharing no term)."""
        out = [0.0] * self.n_docs
        avgdl = self.avgdl or 1.0
        for term in dict.fromkeys(tokenize(query, self.fold_accents)):
            post = self.postings.get(term)
            if not post:
                continue
            idf = self.idf(term)
            for doc, tf in post.items():
                norm = self.k1 * (1.0 - self.b + self.b * self.doc_len[doc] / avgdl)
                out[doc] += idf * tf * (self.k1 + 1.0) / (tf + norm)
        return out

    def top_k(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        """Top-k (doc index, score) with score > 0, ties broken by lower index."""
        ranked = sorted(((i, s) for i, s in enumerate(self.scores(query)) if s > 0), key=lambda x: (-x[1], x[0]))
        return ranked[:k]

    def to_dict(self) -> dict:
        return {
            "k1": self.k1,
            "b": self.b,
            "fold_accents": self.fold_accents,
            "doc_len": self.doc_len,
            "postings": {t: {str(d): tf for d, tf in p.items()} for t, p in self.postings.items()},
        }

    @classmethod
    def from_dict(cls, data: dict) -> BM25Index:
        idx = cls(data["k1"], data["b"], data["fold_accents"])
        idx.doc_len = list(data["doc_len"])
        idx.postings = {t: {int(d): tf for d, tf in p.items()} for t, p in data["postings"].items()}
        idx.df = {t: len(p) for t, p in idx.postings.items()}
        return idx
