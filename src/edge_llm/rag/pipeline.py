"""Reference pipeline (the specification the mobile code must match): linear, no graph, no retries.

[optional query_transform] -> normalise -> hybrid retrieve (BM25 + dense, RRF) -> not-found gate ->
generate (injected) -> cheap guards.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from edge_llm.rag import gate as gates
from edge_llm.rag import guards
from edge_llm.rag.bundle import Bundle, BundleMismatch
from edge_llm.rag.chunking import Chunk
from edge_llm.rag.dense import Embedder
from edge_llm.rag.fusion import rrf
from edge_llm.rag.gate import DEFAULT_COSINE_THRESHOLD, GateConfig, GateConfigError
from edge_llm.text.normalize import normalize

# Placeholder from the reference server; NOT calibrated on Greek agronomy data. The gate (score kind, threshold, status)
# normally comes from the bundle manifest (rag/gate.py GateConfig); a bundle without a block keeps this placeholder.
DEFAULT_MIN_DENSE_SCORE = DEFAULT_COSINE_THRESHOLD

Generator = Callable[[str, list[str]], str]  # (question, context passages) -> answer
# Optional query rewriting for retrieval ONLY (e.g. Greeklish -> Greek: text/greeklish.py `process(q).matching_texts`).
# Returns one query or several variants; all are retrieved and fused. The generator still sees the original question.
QueryTransform = Callable[[str], str | Sequence[str]]


@dataclass
class RagResult:
    query_normalised: str
    hits: list[Chunk]
    best_score: float | None
    not_found: bool
    answer: str | None = None
    guard_flags: dict[str, bool] = field(default_factory=dict)
    # gate used: score_name, score (None = no hit), threshold, status, results_file; plus legacy `calibrated` bool
    gate: dict[str, object] = field(default_factory=dict)
    query_variants: list[str] = field(default_factory=list)  # queries actually retrieved with


class RagPipeline:
    def __init__(
        self, bundle: Bundle, embedder: Embedder, generator: Generator | None = None, *,
        top_k: int = 4, candidates: int = 20, min_dense_score: float | None = None,
        threshold_calibrated: bool = False, query_transform: QueryTransform | None = None,
        gate: GateConfig | None = None,
    ) -> None:
        """Gate precedence: explicit ``gate`` > legacy ``min_dense_score`` (placeholder status) > the bundle's block >
        placeholder 0.3 cosine. ``threshold_calibrated`` (legacy bool) can no longer assert calibration by itself:
        pass ``gate=GateConfig(status='calibrated', ...)`` with real-data provenance instead."""
        if threshold_calibrated:
            raise ValueError(
                "threshold_calibrated is retired: pass gate=GateConfig(status='calibrated', results_file=..., ...)"
            )
        self.bundle = bundle
        self.embedder = embedder
        self.generator = generator
        self.top_k = top_k
        self.candidates = candidates
        self.gate_fallback: str | None = None  # why the bundle's gate block was not used (gate.FALLBACK_*), if so
        if gate is not None:
            self.gate = gate
        elif min_dense_score is not None:
            self.gate = GateConfig.placeholder(min_dense_score)
        else:
            try:
                self.gate, self.gate_fallback = gates.resolve_bundle_gate(
                    bundle.manifest.gate, bundle.manifest.corpus_fingerprint)
            except GateConfigError as exc:  # same error type as load_bundle for an in-memory Bundle
                raise BundleMismatch(f"invalid gate block: {exc}") from exc
        self.query_transform = query_transform

    @property
    def min_dense_score(self) -> float:
        """Legacy alias of the gate threshold (a cosine only when the gate score is `cosine`)."""
        return self.gate.threshold

    def settings(self) -> dict[str, object]:
        """Parameters to record in a run manifest. Gate status says how far the threshold can be trusted."""
        g = self.gate
        return {
            "top_k": self.top_k,
            "candidates": self.candidates,
            "gate_score": g.score,
            "gate_threshold": g.threshold,
            "gate_status": g.status,
            "gate_results_file": g.results_file,
            "gate_fallback": self.gate_fallback,
            "min_dense_score": g.threshold,  # legacy, kept for one release
            "min_dense_score_calibrated": g.calibrated,  # legacy, derived from the status
        }

    def _gate(self, score: float | None) -> dict[str, object]:
        g = self.gate
        out: dict[str, object] = {
            "score_name": g.score, "score": score, "threshold": g.threshold, "status": g.status,
            "results_file": g.results_file, "calibrated": g.calibrated,  # `calibrated`: legacy, derived
            "fallback": self.gate_fallback,
        }
        if g.score == gates.SCORE_COSINE:
            out["min_dense_score"] = g.threshold  # legacy, kept for one release
        return out

    def _variants(self, question: str) -> list[str]:
        if self.query_transform is None:
            return [question]
        out = self.query_transform(question)
        variants = [out] if isinstance(out, str) else list(out)
        return [v for v in dict.fromkeys(variants) if v.strip()] or [question]

    def retrieve(self, question: str) -> tuple[list[Chunk], float | None]:
        """Hybrid retrieval; returns the top-k chunks and the best dense cosine (the not-found gate score).

        With a `query_transform`, every variant is searched and all rankings are fused (RRF); the gate score is
        the best dense cosine over variants.
        """
        return self._retrieve(self._variants(question))

    def _retrieve(self, variants: list[str]) -> tuple[list[Chunk], float | None]:
        hits, best, _ = self._retrieve_scored(variants)
        return hits, best

    def _retrieve_scored(self, variants: list[str]) -> tuple[list[Chunk], float | None, float | None]:
        """(top-k chunks, best dense cosine over variants, gate score over variants)."""
        # BM25 normalises internally; the embedder gets the raw query (the corpus was embedded raw too).
        rankings: list[list[int]] = []
        per_variant: list[list[float]] = []
        for q in variants:
            rankings.append([i for i, _ in self.bundle.bm25.top_k(q, self.candidates)])
            dense_hits = self.bundle.dense.search(q, self.embedder, self.candidates)
            rankings.append([i for i, _ in dense_hits])
            per_variant.append([float(s) for _, s in dense_hits])
        fused = rrf(rankings, top_k=self.top_k)
        return (
            [self.bundle.chunks[int(i)] for i, _ in fused],
            gates.best_over_variants([gates.best_cosine(c) for c in per_variant]),
            gates.gate_score(self.gate, per_variant),
        )

    def run(self, question: str) -> RagResult:
        variants = self._variants(question)
        hits, best, score = self._retrieve_scored(variants)
        q_norm = normalize(question, fold_accents=self.bundle.bm25.fold_accents)
        gate = self._gate(score)
        if gates.refuses(score, self.gate.threshold) or not hits:
            return RagResult(q_norm, [], best, True, gate=gate, query_variants=variants)
        if self.generator is None:
            return RagResult(q_norm, hits, best, False, gate=gate, query_variants=variants)
        passages = [h.text for h in hits]
        answer = self.generator(question, passages)
        context = "\n".join(passages)
        flags = {
            "degenerate_repetition": guards.degenerate_repetition(answer),
            "context_dump": guards.context_dump(answer, context),
            "non_greek": not guards.greek_script_ok(answer),
            "no_context_overlap": not guards.lexical_overlap_with_context(answer, context),
        }
        return RagResult(q_norm, hits, best, False, answer, flags, gate, variants)
