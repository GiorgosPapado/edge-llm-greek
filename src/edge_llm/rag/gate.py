"""Not-found gate scores (pure functions over cosine lists). Higher score = more likely answerable.

S1 best dense cosine (what `RagPipeline.retrieve` returns today), S2 margin of the best cosine over the mean of the
next ones, S3 z-score of the best cosine among all passage cosines. With several query variants (Greeklish
transform) each score is computed per variant and the best over variants is used, like S1 in the pipeline.
Whether S2/S3 beat S1 is measured in tools/gate_calibration.py; the score functions carry no threshold.
`GateConfig` (bottom) is the threshold + status block that travels in the bundle manifest.

Honest status of the shipped S2 gate (results/rag/gate_calibration.md, desktop proxy, INVENTED corpus): on the test
split the S2 minus S1 AUC delta is +0.023 with a 95% CI (-0.0006, 0.0476) that includes 0; test false-accept is 26.9%
(CI 13.5-42.3%) at a false-reject of about 4%; English is weak (4 of 14 in-corpus English questions are refused at the
dev threshold; results/rag/gate_calibration.json, results/test/chosen_score_per_language/en, n=14, 95% CI 0.07-0.57:
a small sample). The corpus is invented, so the status can only be `provisional_synthetic`, never `calibrated`.
"""
from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass

TAIL = 19  # S2 compares the best cosine with the mean of the next 19 (candidates=20 in the pipeline)


def best_cosine(cosines: Sequence[float]) -> float | None:
    """S1: the best cosine, None for no hits."""
    return max(cosines) if len(cosines) else None


def margin(cosines: Sequence[float], tail: int = TAIL) -> float | None:
    """S2: best cosine minus the mean of the next ``tail`` cosines; None with fewer than two cosines."""
    if len(cosines) < 2:
        return None
    ranked = sorted(cosines, reverse=True)
    rest = ranked[1 : 1 + tail]
    return ranked[0] - sum(rest) / len(rest)


def zscore(cosines: Sequence[float]) -> float | None:
    """S3: (best - mean) / population std over all cosines; None with fewer than two cosines or zero spread."""
    if len(cosines) < 2:
        return None
    mean = sum(cosines) / len(cosines)
    std = math.sqrt(sum((c - mean) ** 2 for c in cosines) / len(cosines))
    if std < 1e-12:
        return None
    return (max(cosines) - mean) / std


def best_over_variants(per_variant: Sequence[float | None]) -> float | None:
    """Highest score over query variants, ignoring variants without a score; None if there is none."""
    real = [v for v in per_variant if v is not None]
    return max(real) if real else None


# --- gate configuration (travels in the bundle manifest) ---------------------------------------------------

PLACEHOLDER = "placeholder"
PROVISIONAL = "provisional_synthetic"
CALIBRATED = "calibrated"
STATUSES = (PLACEHOLDER, PROVISIONAL, CALIBRATED)
SCORE_COSINE = "cosine"  # S1, best dense cosine
SCORE_MARGIN = "margin"  # S2
SCORES = (SCORE_COSINE, SCORE_MARGIN)
DEFAULT_COSINE_THRESHOLD = 0.3  # placeholder from the reference server, NOT calibrated
_SYNTHETIC_WORDS = ("invented", "synthetic")
_HEX64 = re.compile(r"[0-9a-f]{64}")
# Sane open/closed ranges per score kind (exclusive lower bound, inclusive upper bound): a margin of a cosine pair is
# below 0.5 in practice, a cosine threshold is in (0, 1]. A wild value in a manifest block is refused, not obeyed.
THRESHOLD_BOUNDS = {SCORE_COSINE: (0.0, 1.0, True), SCORE_MARGIN: (0.0, 0.5, False)}
FALLBACK_MISSING = "corpus_fingerprint_missing"
FALLBACK_MISMATCH = "corpus_fingerprint_mismatch"


class GateConfigError(ValueError):
    """The gate block is malformed or claims more than its evidence supports."""


@dataclass(frozen=True)
class GateConfig:
    """Which score the not-found gate uses, its threshold, and how far the threshold can be trusted.

    ``status``: ``placeholder`` (never measured), ``provisional_synthetic`` (chosen on an INVENTED corpus; says nothing
    about real Greek sources), ``calibrated`` (chosen on a real dev split; needs ``results_file`` and a corpus label
    that is not invented/synthetic). Absent block in a bundle -> ``GateConfig.placeholder()``.
    """

    score: str = SCORE_COSINE
    threshold: float = DEFAULT_COSINE_THRESHOLD
    status: str = PLACEHOLDER
    results_file: str | None = None
    n: int | None = None
    calibration_corpus: str | None = None
    n_clusters: int | None = None  # independent clusters (gold passages / topic groups) behind ``n``
    corpus_fingerprint: str | None = None  # fingerprint of the index the threshold was chosen for
    results_sha256: str | None = None  # sha256 of the ``results_file`` content; required for `calibrated`

    def __post_init__(self) -> None:
        if self.score not in SCORES:
            raise GateConfigError(f"gate score {self.score!r} not in {SCORES}")
        if self.status not in STATUSES:
            raise GateConfigError(f"gate status {self.status!r} not in {STATUSES}")
        if isinstance(self.threshold, bool) or not isinstance(self.threshold, (int, float)) \
                or not math.isfinite(self.threshold):
            raise GateConfigError("gate threshold must be a finite number")
        for name in ("results_file", "calibration_corpus"):
            if getattr(self, name) is not None and not isinstance(getattr(self, name), str):
                raise GateConfigError(f"gate {name} must be a string")
        lo, hi, hi_inclusive = THRESHOLD_BOUNDS[self.score]
        if not (lo < self.threshold <= hi if hi_inclusive else lo < self.threshold < hi):
            raise GateConfigError(f"gate threshold {self.threshold} outside the sane range for {self.score!r}")
        if self.corpus_fingerprint is not None and not (
            isinstance(self.corpus_fingerprint, str) and _HEX64.fullmatch(self.corpus_fingerprint)
        ):
            raise GateConfigError("corpus_fingerprint must be 64 lowercase hex characters")
        if self.status == CALIBRATED:
            corpus = (self.calibration_corpus or "").lower()
            if not self.results_file or not corpus or any(w in corpus for w in _SYNTHETIC_WORDS) \
                    or any(w in self.results_file.lower() for w in _SYNTHETIC_WORDS):
                raise GateConfigError(
                    "status 'calibrated' needs results_file and a non-synthetic calibration_corpus"
                )
            if not isinstance(self.results_sha256, str) or not _HEX64.fullmatch(self.results_sha256):
                raise GateConfigError("status 'calibrated' needs results_sha256 (64 lowercase hex characters)")

    @classmethod
    def placeholder(cls, threshold: float = DEFAULT_COSINE_THRESHOLD) -> GateConfig:
        return cls(SCORE_COSINE, threshold, PLACEHOLDER)

    @classmethod
    def from_dict(cls, raw: dict) -> GateConfig:
        known = {k: raw[k] for k in cls.__dataclass_fields__ if k in raw}
        if "score" not in known or "threshold" not in known or "status" not in known:
            raise GateConfigError("gate block needs score, threshold and status")
        try:
            return cls(**known)
        except (TypeError, AttributeError) as exc:  # e.g. a non-string results_file
            raise GateConfigError(f"malformed gate block: {exc}") from exc

    def to_dict(self) -> dict[str, object]:
        return {k: v for k, v in asdict(self).items() if v is not None}

    @property
    def calibrated(self) -> bool:
        """Legacy bool (kept for one release): true only for status 'calibrated'."""
        return self.status == CALIBRATED


def resolve_bundle_gate(raw: dict | None, bundle_fingerprint: str) -> tuple[GateConfig, str | None]:
    """The gate a bundle should use and why it fell back, if it did.

    No block -> placeholder, no reason. A block that is not `placeholder` must carry the fingerprint of the index it
    was chosen for: a different or missing one means the threshold may not fit these vectors, so the placeholder 0.3
    cosine gate is used and the reason (``FALLBACK_*``) is returned for display. An invalid block raises
    ``GateConfigError``.
    """
    if raw is None:
        return GateConfig.placeholder(), None
    cfg = GateConfig.from_dict(raw)
    if cfg.status == PLACEHOLDER:
        return cfg, None
    if cfg.corpus_fingerprint is None:
        return GateConfig.placeholder(), FALLBACK_MISSING
    if cfg.corpus_fingerprint != bundle_fingerprint:
        return GateConfig.placeholder(), FALLBACK_MISMATCH
    return cfg, None


def gate_score(config: GateConfig, per_variant_cosines: Sequence[Sequence[float]]) -> float | None:
    """The gate score of a question: per-variant S1 or S2 over the dense candidate cosines, best over variants."""
    fn = best_cosine if config.score == SCORE_COSINE else margin
    return best_over_variants([fn(c) for c in per_variant_cosines])


def refuses(score: float | None, threshold: float) -> bool:
    """Not found: no score, or score strictly below the threshold (equal passes)."""
    return score is None or score < threshold


def provisional_from_study(
    study: dict, results_file: str, score_key: str = "S2", corpus_fingerprint: str | None = None,
    results_sha256: str | None = None,
) -> GateConfig:
    """Gate block from a committed calibration study (`results/rag/gate_calibration.json` content).

    Takes the raw dev threshold of ``score_key`` at the study's FRR operating point and labels it
    ``provisional_synthetic`` with corpus ``INVENTED``: the study corpus is invented, so this can never be `calibrated`.
    """
    point = study["results"]["pre_test"]["dev"]["operating_points"][score_key]
    score = {"S1": SCORE_COSINE, "S2": SCORE_MARGIN}[score_key]
    rates = study["results"]["pre_test"]["dev"]["placeholder_0.3"]  # same dev items; carries the cluster counts
    n_clusters = int(rates["false_accept_rate"]["n_clusters"]) + int(rates["false_reject_rate"]["n_clusters"])
    return GateConfig(
        score=score, threshold=float(point["threshold"]), status=PROVISIONAL, results_file=results_file,
        n=int(point["n_in_corpus"]) + int(point["n_out_of_corpus"]), calibration_corpus="INVENTED",
        n_clusters=n_clusters, corpus_fingerprint=corpus_fingerprint, results_sha256=results_sha256,
    )
