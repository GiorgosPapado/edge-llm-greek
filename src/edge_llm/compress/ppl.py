"""Intrinsic-eval helpers (phase C3): parse `llama-perplexity` output, bits-per-character, RAM estimate. Pure.

Format facts (recorded from llama.cpp b13024, fixtures in tests/fixtures/ppl/, never assumed):
- the final estimate and the `calculating perplexity over N chunks, n_ctx=C` line go to stderr, the per-chunk running
  perplexities `[1]4.7140,[2]4.9851,` go to stdout; callers pass stdout and stderr joined (any order);
- only the SECOND HALF of each non-overlapping n_ctx window is scored: `n_ctx - 1 - n_ctx // 2` targets per chunk
  (255 at ctx 512), so the scored token count is `n_chunks * 255`, not the number of tokens in the file;
- `--kl-divergence` prints a per-chunk table, then the PPL, KLD and token-probability statistics of the run against
  the logits saved with `--kl-divergence-base`.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from edge_llm.predictor.select import Candidate, estimate_ram_gb

PM = r"(?:±|\+/-|\ufffd+|Â±)"  # the plus-minus sign as printed, or mangled by a wrong console codec
NUM = r"(-?\d+(?:\.\d+)?)"
CHUNKS_RE = re.compile(r"(?:calculating perplexity over|kl_divergence: computing over) (\d+) chunks, n_ctx=(\d+)")
FINAL_RE = re.compile(rf"Final estimate: PPL = {NUM} \+/- {NUM}")
RUNNING_RE = re.compile(rf"\[(\d+)\]{NUM},")
PCT_KLD_RE = re.compile(rf"^\s*{NUM}%\s+KLD:\s+{NUM}\s*$", re.MULTILINE)
DELTA = r"(?:Δ|�+|Î”|Î”)"  # the capital delta as printed, or mangled by a wrong console codec
KLD_PERCENTILES = ("99.9", "99.0", "95.0", "90.0", "10.0", "5.0", "1.0", "0.1")


class PplParseError(ValueError):
    """The output is not llama-perplexity output of the expected shape (wrong tool, crash, truncated)."""


def scored_tokens_per_chunk(ctx: int) -> int:
    """Targets scored per window: the second half of the window, `ctx - 1 - ctx // 2`."""
    if ctx < 4:
        raise ValueError("ctx too small")
    return ctx - 1 - ctx // 2


@dataclass(frozen=True)
class PerplexityRun:
    """Parsed `llama-perplexity` perplexity run."""

    ppl: float
    ppl_stderr: float
    n_chunks: int
    ctx: int
    running_ppl: list[float] = field(default_factory=list)  # perplexity over chunks 1..i, as printed

    @property
    def scored_tokens(self) -> int:
        return self.n_chunks * scored_tokens_per_chunk(self.ctx)


def _chunks_line(text: str) -> tuple[int, int]:
    m = CHUNKS_RE.search(text)
    if m is None:
        raise PplParseError("no 'calculating perplexity over N chunks, n_ctx=C' line (not llama-perplexity output?)")
    return int(m.group(1)), int(m.group(2))


def parse_perplexity(text: str) -> PerplexityRun:
    """Parse a perplexity run (stdout + stderr). Raises PplParseError when the final estimate is missing."""
    n_chunks, ctx = _chunks_line(text)
    final = FINAL_RE.search(text)
    if final is None:
        raise PplParseError("no 'Final estimate: PPL = x +/- y' line (run crashed or was cut off)")
    running = [float(v) for _, v in RUNNING_RE.findall(text)]
    if len(running) != n_chunks:
        raise PplParseError(f"{len(running)} per-chunk values but {n_chunks} chunks announced")
    ppl = float(final.group(1))
    if not math.isfinite(ppl) or ppl <= 0:
        raise PplParseError(f"unusable perplexity {ppl}")
    if abs(running[-1] - ppl) > 1e-3 * max(1.0, ppl):
        raise PplParseError(f"last running value {running[-1]} disagrees with the final estimate {ppl}")
    return PerplexityRun(ppl, float(final.group(2)), n_chunks, ctx, running)


def _pair(text: str, label: str) -> tuple[float, float]:
    """`<label> : value ± err` -> (value, err)."""
    m = re.search(rf"^{re.escape(label)}\s*:\s*{NUM}\s*{PM}\s*{NUM}", text, re.MULTILINE)
    if m is None:
        raise PplParseError(f"missing line {label!r}")
    return float(m.group(1)), float(m.group(2))


def _single(text: str, label: str) -> float:
    m = re.search(rf"^{re.escape(label)}\s*:\s*{NUM}\s*%?\s*$", text, re.MULTILINE)
    if m is None:
        raise PplParseError(f"missing line {label!r}")
    return float(m.group(1))


@dataclass(frozen=True)
class KldRun:
    """Parsed `llama-perplexity --kl-divergence` statistics of one artefact against the saved base logits."""

    n_chunks: int
    ctx: int
    ppl_q: float
    ppl_q_stderr: float
    ppl_base: float
    ppl_base_stderr: float
    kld_mean: float
    kld_mean_stderr: float
    kld_max: float
    kld_min: float
    kld_median: float
    kld_percentiles: dict[str, float]  # "99.0" -> value, keys of KLD_PERCENTILES
    dp_mean_pct: float
    dp_rms_pct: float
    dp_rms_stderr_pct: float
    same_top_p_pct: float
    same_top_p_stderr_pct: float
    ln_ppl_ratio: float
    ln_ppl_ratio_stderr: float

    @property
    def kld_p99(self) -> float:
        return self.kld_percentiles["99.0"]

    @property
    def scored_tokens(self) -> int:
        return self.n_chunks * scored_tokens_per_chunk(self.ctx)


def parse_kld(text: str) -> KldRun:
    """Parse a `--kl-divergence` run (stdout + stderr). Raises PplParseError when a statistic is missing."""
    n_chunks, ctx = _chunks_line(text)
    q, q_err = _pair(text, "Mean PPL(Q)")
    base, base_err = _pair(text, "Mean PPL(base)")
    ratio, ratio_err = _pair(text, "Mean ln(PPL(Q)/PPL(base))")
    kld, kld_err = _pair(text, "Mean    KLD")
    pcts = {f"{float(p):.1f}": float(v) for p, v in PCT_KLD_RE.findall(text)}
    missing = [p for p in KLD_PERCENTILES if p not in pcts]
    if missing:
        raise PplParseError(f"missing KLD percentiles {missing}")
    dp_mean = re.search(rf"^Mean\s+{DELTA}p:\s*{NUM}\s*{PM}\s*{NUM}\s*%", text, re.MULTILINE)
    rms = re.search(rf"^RMS {DELTA}p\s*:\s*{NUM}\s*{PM}\s*{NUM}\s*%", text, re.MULTILINE)
    top = re.search(rf"^Same top p:\s*{NUM}\s*{PM}\s*{NUM}\s*%", text, re.MULTILINE)
    if dp_mean is None or rms is None or top is None:
        raise PplParseError("missing 'Mean Δp', 'RMS Δp' or 'Same top p' line")
    return KldRun(
        n_chunks=n_chunks, ctx=ctx, ppl_q=q, ppl_q_stderr=q_err, ppl_base=base, ppl_base_stderr=base_err,
        kld_mean=kld, kld_mean_stderr=kld_err, kld_max=_single(text, "Maximum KLD"),
        kld_min=_single(text, "Minimum KLD"), kld_median=_single(text, "Median  KLD"),
        kld_percentiles={p: pcts[p] for p in KLD_PERCENTILES}, dp_mean_pct=float(dp_mean.group(1)),
        dp_rms_pct=float(rms.group(1)), dp_rms_stderr_pct=float(rms.group(2)), same_top_p_pct=float(top.group(1)),
        same_top_p_stderr_pct=float(top.group(2)), ln_ppl_ratio=ratio, ln_ppl_ratio_stderr=ratio_err,
    )  # fmt: skip


def count_chars(text: str) -> int:
    """Characters = Unicode code points of the text as scored (no normalisation: NFC 'ά' is 1, NFD 'α'+U+0301 is 2)."""
    return len(text)


def scored_char_count(offsets: list[tuple[int, int]], n_chunks: int, ctx: int) -> int:
    """Characters of the text that llama-perplexity scored, from the (start, end) character offsets of every token.

    Window c covers tokens [c*ctx, (c+1)*ctx); its scored targets are the tokens at window positions
    `ctx//2 + 1 .. ctx - 1`. The characters are the span from the start of the first to the end of the last
    scored token (byte-level tokens that split a character share its offsets, so the character is counted once).
    """
    first = ctx // 2 + 1
    if n_chunks <= 0 or len(offsets) < n_chunks * ctx:
        raise ValueError(f"{len(offsets)} tokens are fewer than {n_chunks} chunks of {ctx}")
    total = 0
    for c in range(n_chunks):
        lo, hi = offsets[c * ctx + first][0], offsets[c * ctx + ctx - 1][1]
        if hi < lo:
            raise ValueError(f"window {c}: scored span ends ({hi}) before it starts ({lo}): offsets are not in order")
        total += hi - lo
    return total


def bits_per_char(ppl: float, scored_tokens: int, chars: int) -> float:
    """Bits per character = total NLL / ln 2 / characters, with total NLL = scored_tokens * ln(ppl)."""
    if ppl <= 0 or scored_tokens <= 0 or chars <= 0:
        raise ValueError("ppl, scored_tokens and chars must be positive")
    return scored_tokens * math.log(ppl) / math.log(2) / chars


def ram_estimate_gb(
    name: str, file_bytes: int, n_layers: int, n_kv_heads: int, head_dim: int, ctx: int, kv_bits: float = 16.0
) -> float:
    """predictor.select.estimate_ram_gb with the weights taken as the real GGUF size.

    `Candidate` wants params and bits per weight; params_b=1.0 with bits_per_weight = bytes*8/1e9 makes
    weights = file size exactly. An estimate (weights + KV + 0.5 GB overhead), not a measurement.
    """
    cand = Candidate(name, 1.0, file_bytes * 8 / 1e9, n_layers, n_kv_heads, head_dim, kv_bits)
    return estimate_ram_gb(cand, ctx)
