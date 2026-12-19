"""llama.cpp backend via the `llama-bench` binary (subprocess with timeout, pinned release tag from config).

ASSUMPTION (unverified, no real binary was available): `llama-bench -o json` prints a JSON list whose entries have
`n_prompt`, `n_gen` and `avg_ts` (tokens/s). If the real schema differs, `parse_bench_json` must be adjusted.
llama-bench times synthetic tokens, so prompts are NOT Greek-shaped on this path, and decode runs from an empty
context (optimistic versus decode after a long prompt).
"""
from __future__ import annotations

import json
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import psutil

from edge_llm.bench.protocol import BackendError, DecodeResult, PrefillResult

Runner = Callable[[list[str], float], tuple[str, int]]  # (cmd, timeout_s) -> (stdout, peak_rss_bytes)


@dataclass(frozen=True)
class LlamaCppConfig:
    """Everything needed to run llama-bench for one model."""

    llama_bench: Path
    model: Path
    release: str  # pinned llama.cpp release tag/commit, recorded as runtime_version
    threads: int = 4
    timeout_s: float = 900.0


def default_runner(cmd: list[str], timeout_s: float) -> tuple[str, int]:
    """Run `cmd`, poll peak RSS (process + children, ~50 ms sampling, may miss short spikes), enforce the timeout."""
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    except OSError as e:
        raise BackendError(f"cannot start {cmd[0]}: {e}") from e
    ps = psutil.Process(proc.pid)
    peak, start = 0, time.monotonic()
    while proc.poll() is None:
        if time.monotonic() - start > timeout_s:
            proc.kill()
            proc.communicate()
            raise BackendError(f"timeout after {timeout_s}s: {cmd[0]}")
        try:
            rss = ps.memory_info().rss + sum(c.memory_info().rss for c in ps.children(recursive=True))
            peak = max(peak, rss)
        except psutil.Error:
            pass
        time.sleep(0.05)
    out, err = proc.communicate()
    if proc.returncode != 0:
        raise BackendError(f"{cmd[0]} exited {proc.returncode}: {err.strip()[:200]}")
    return out, peak


def parse_bench_json(stdout: str, n_prompt: int, n_gen: int) -> float:
    """Return avg tokens/s of the entry with the requested (n_prompt, n_gen); raise BackendError if absent."""
    start = stdout.find("[")
    if start < 0:
        raise BackendError("no JSON list in llama-bench output")
    try:
        entries = json.loads(stdout[start:])
    except json.JSONDecodeError as e:
        raise BackendError(f"unparsable llama-bench JSON: {e}") from e
    for e in entries:
        if e.get("n_prompt") == n_prompt and e.get("n_gen") == n_gen and float(e.get("avg_ts", 0)) > 0:
            return float(e["avg_ts"])
    raise BackendError(f"no entry for n_prompt={n_prompt}, n_gen={n_gen}")


class LlamaCppBackend:
    """Backend over llama-bench: each prefill/decode call is one single-repeat llama-bench invocation."""

    name = "llama.cpp"

    def __init__(self, cfg: LlamaCppConfig, runner: Runner = default_runner):
        if not cfg.release.strip() or cfg.release.strip().upper().startswith("PLACEHOLDER"):
            raise BackendError("llama.cpp release must be pinned (tag or commit); refusing to run unpinned")
        self.cfg, self._run, self._peak = cfg, runner, 0
        self.version = cfg.release

    def _bench(self, n_prompt: int, n_gen: int) -> float:
        """One llama-bench call; returns tokens/s and updates peak RSS."""
        c = self.cfg
        cmd = [str(c.llama_bench), "-m", str(c.model), "-p", str(n_prompt), "-n", str(n_gen),
               "-t", str(c.threads), "-r", "1", "-o", "json"]  # fmt: skip
        out, rss = self._run(cmd, c.timeout_s)
        self._peak = max(self._peak, rss)
        return parse_bench_json(out, n_prompt, n_gen)

    def load(self) -> float:
        """Check files exist; llama-bench loads the model per call, so load time is not separately measured (0.0)."""
        for p in (self.cfg.llama_bench, self.cfg.model):
            if not Path(p).exists():
                raise BackendError(f"missing file: {p}")
        return 0.0

    def prefill(self, n_prompt_tokens: int) -> PrefillResult:
        """Prefill speed from `-p N -n 0`; seconds = N / tokens-per-second."""
        return PrefillResult(n_prompt_tokens, n_prompt_tokens / self._bench(n_prompt_tokens, 0))

    def decode(self, n_tokens: int) -> DecodeResult:
        """Decode speed from `-p 0 -n N`; seconds = N / tokens-per-second."""
        return DecodeResult(n_tokens, n_tokens / self._bench(0, n_tokens))

    def rss_bytes(self) -> int:
        """Peak sampled RSS of the llama-bench process tree."""
        return self._peak

    def close(self) -> None:
        """Nothing persistent to release."""
