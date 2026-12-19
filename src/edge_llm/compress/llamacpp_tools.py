"""Wrappers for the llama.cpp conversion tools (phase C2): convert_hf_to_gguf.py, llama-imatrix, llama-quantize.

Command construction is pure; execution goes through a `Runner` (cmd, timeout) -> (stdout, peak_rss) and every call has
a timeout. Binaries are found only in an explicit directory (never on PATH), so the pinned build is the one used.

`bench.backends.llamacpp.default_runner` is the stock runner (RSS polling, kill on timeout), but it pipes stdout and
stderr without draining them while it polls: a tool that writes more than the OS pipe buffer to stderr (the converter
logs one line per tensor) blocks and runs into the timeout, and on success it drops stderr, which is where llama.cpp
prints its warnings. `LoggedRunner` keeps its contract (Runner signature, BackendError, RSS polling) but redirects
stdout and stderr to log files instead.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import psutil

from edge_llm.bench.backends.llamacpp import Runner
from edge_llm.bench.protocol import BackendError

CONVERT_TIMEOUT_S = 1800.0
IMATRIX_TIMEOUT_S = 3600.0
QUANTIZE_TIMEOUT_S = 1800.0
LOAD_CHECK_TIMEOUT_S = 120.0
WARNING_RE = re.compile(r"\b(warn(ing)?|error|fail(ed)?|unknown|not supported|deprecated)\b", re.IGNORECASE)
MAX_WARNINGS = 20
KILL_WAIT_S = 30.0


class ToolError(RuntimeError):
    """A llama.cpp binary or script is missing, or a tool failed."""


def find_tool(llama_dir: Path, name: str) -> Path:
    """Locate `name` (with the platform's executable suffix) in `llama_dir` only; raise ToolError when absent.

    No PATH or current-directory lookup (shutil.which searches the cwd first on Windows): the file must be
    `<llama_dir>/<name>[.exe]` and a regular file.
    """
    path = Path(llama_dir) / (f"{name}.exe" if sys.platform == "win32" else name)
    if not path.is_file():
        raise ToolError(f"{name} not found in {llama_dir}")
    return path


def converter_env() -> dict[str, str]:
    """Environment of the converter call: the current one plus PYTHONUTF8=1 (the script prints non-cp1252 text)."""
    return {**os.environ, "PYTHONUTF8": "1"}


def convert_cmd(python: Path, script: Path, model_dir: Path, outfile: Path, outtype: str = "bf16") -> list[str]:
    """`python convert_hf_to_gguf.py <model_dir> --outfile <gguf> --outtype bf16`."""
    return [str(python), str(script), str(model_dir), "--outfile", str(outfile), "--outtype", outtype]


def imatrix_cmd(
    exe: Path, model: Path, text: Path, out: Path, ctx: int = 512, ngl: int = 0, chunks: int | None = None
) -> list[str]:
    """`llama-imatrix -m model -f text -o out -c ctx -ngl n [--chunks n]`."""
    cmd = [str(exe), "-m", str(model), "-f", str(text), "-o", str(out), "-c", str(ctx), "-ngl", str(ngl)]
    return cmd + (["--chunks", str(chunks)] if chunks is not None else [])


def quantize_cmd(
    exe: Path, src: Path, dst: Path, quant: str, imatrix: Path | None = None, threads: int | None = None
) -> list[str]:
    """`llama-quantize [--imatrix f] src dst TYPE [nthreads]` (options come before the positional arguments)."""
    cmd = [str(exe)] + (["--imatrix", str(imatrix)] if imatrix is not None else [])
    cmd += [str(src), str(dst), quant]
    return cmd + ([str(threads)] if threads is not None else [])


def load_check_cmd(exe: Path, model: Path, prompt: str, n_predict: int = 8, ngl: int = 0) -> list[str]:
    """`llama-completion` load check (b13024 ships no llama-cli.exe): tiny prompt, few tokens, no chat mode."""
    return [
        str(exe), "-m", str(model), "-p", prompt, "-n", str(n_predict), "-ngl", str(ngl),
        "--no-display-prompt", "-no-cnv", "--temp", "0", "--seed", "1",
    ]  # fmt: skip


class LoggedRunner:
    """Runner that sends stdout and stderr of each call to files in `log_dir`, polls peak RSS, enforces the timeout."""

    def __init__(self, log_dir: Path):
        self.log_dir = Path(log_dir)
        self.calls = 0
        self.last_stderr = ""

    def __call__(self, cmd: list[str], timeout_s: float, env: dict[str, str] | None = None) -> tuple[str, int]:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.calls += 1
        stem = self.log_dir / f"{self.calls:02d}-{Path(cmd[0]).stem}"
        out_p, err_p = stem.with_name(stem.name + ".out.log"), stem.with_name(stem.name + ".err.log")
        with out_p.open("wb") as fo, err_p.open("wb") as fe:
            peak = self._wait(cmd, timeout_s, fo, fe, env)
        self.last_stderr = err_p.read_text(encoding="utf-8", errors="replace")
        out = out_p.read_text(encoding="utf-8", errors="replace")
        return out, peak

    def _wait(self, cmd: list[str], timeout_s: float, fo, fe, env: dict[str, str] | None = None) -> int:
        """Start `cmd`, poll until it exits or times out; returns peak RSS. BackendError on failure or timeout.

        On timeout or any exception (KeyboardInterrupt included) the child and its descendants are killed.
        """
        try:
            proc = subprocess.Popen(cmd, stdout=fo, stderr=fe, stdin=subprocess.DEVNULL, env=env)
        except OSError as e:
            raise BackendError(f"cannot start {cmd[0]}: {e}") from e
        ps: psutil.Process | None = None
        peak, start, timed_out = 0, time.monotonic(), False
        try:
            try:
                ps = psutil.Process(proc.pid)
            except psutil.NoSuchProcess:
                ps = None  # already exited: the normal fast path
            while proc.poll() is None:
                if time.monotonic() - start > timeout_s:
                    timed_out = True
                    break
                peak = max(peak, _tree_rss(ps))
                time.sleep(0.05)
        finally:
            if proc.poll() is None:
                _kill_tree(proc, ps)
        if timed_out:
            raise BackendError(f"timeout after {timeout_s}s: {Path(cmd[0]).name}")
        if proc.returncode != 0:
            fe.flush()
            tail = Path(fe.name).read_text(encoding="utf-8", errors="replace").strip()[-300:]
            raise BackendError(f"{Path(cmd[0]).name} exited {proc.returncode}: {tail}")
        return peak


def _tree_rss(ps: psutil.Process | None) -> int:
    """RSS of the process and its descendants; 0 when it is gone or unreadable."""
    if ps is None:
        return 0
    try:
        return ps.memory_info().rss + sum(c.memory_info().rss for c in ps.children(recursive=True))
    except psutil.Error:
        return 0


def _kill_tree(proc: subprocess.Popen, ps: psutil.Process | None) -> None:
    """Collect the descendants BEFORE killing (they are orphaned once the parent dies), kill them, then the parent."""
    children: list[psutil.Process] = []
    if ps is not None:
        try:
            children = ps.children(recursive=True)
        except psutil.Error:
            children = []
    for child in children:
        try:
            child.kill()
        except psutil.Error:
            pass
    proc.kill()
    proc.wait(timeout=KILL_WAIT_S)
    psutil.wait_procs(children, timeout=KILL_WAIT_S)


@dataclass(frozen=True)
class ToolRun:
    """Result of one tool call."""

    cmd: list[str]
    seconds: float
    peak_rss_bytes: int
    stdout: str
    warnings: list[str]


def extract_warnings(text: str) -> list[str]:
    """Lines that mention a warning or an error, trimmed, duplicates removed, at most MAX_WARNINGS."""
    seen: list[str] = []
    for line in text.splitlines():
        s = line.strip()
        if s and WARNING_RE.search(s) and s[:200] not in seen:
            seen.append(s[:200])
    return seen[:MAX_WARNINGS]


def run_tool(
    cmd: list[str], timeout_s: float, runner: Runner | Callable[..., tuple[str, int]], env: dict[str, str] | None = None
) -> ToolRun:
    """Run one command through `runner` (always with a timeout) and collect the warnings it printed.

    `env` is passed to the runner only when given, so a plain (cmd, timeout) runner keeps working.
    """
    if timeout_s <= 0:
        raise ToolError("timeout must be positive")
    start = time.monotonic()
    out, peak = runner(cmd, timeout_s) if env is None else runner(cmd, timeout_s, env=env)
    stderr = getattr(runner, "last_stderr", "")
    return ToolRun(cmd, time.monotonic() - start, peak, out, extract_warnings(stderr + "\n" + out))


def convert_to_gguf(
    python: Path, script: Path, model_dir: Path, outfile: Path, runner: Runner, timeout_s: float = CONVERT_TIMEOUT_S
) -> ToolRun:
    """HF safetensors directory -> BF16 GGUF, run with PYTHONUTF8=1."""
    return run_tool(convert_cmd(python, script, model_dir, outfile), timeout_s, runner, env=converter_env())


def make_imatrix(
    llama_dir: Path, model: Path, text: Path, out: Path, runner: Runner, ctx: int = 512, ngl: int = 0,
    chunks: int | None = None, timeout_s: float = IMATRIX_TIMEOUT_S,
) -> ToolRun:  # fmt: skip
    """GGUF + calibration text -> importance matrix."""
    return run_tool(
        imatrix_cmd(find_tool(llama_dir, "llama-imatrix"), model, text, out, ctx, ngl, chunks), timeout_s, runner
    )


def quantize(
    llama_dir: Path, src: Path, dst: Path, quant: str, runner: Runner, imatrix: Path | None = None,
    timeout_s: float = QUANTIZE_TIMEOUT_S,
) -> ToolRun:  # fmt: skip
    """BF16 GGUF -> quantised GGUF, optionally with an importance matrix."""
    return run_tool(quantize_cmd(find_tool(llama_dir, "llama-quantize"), src, dst, quant, imatrix), timeout_s, runner)


def load_check(
    llama_dir: Path, model: Path, runner: Runner, prompt: str = "Hello", timeout_s: float = LOAD_CHECK_TIMEOUT_S
) -> ToolRun:
    """Load the GGUF in llama-completion and generate a few tokens. A load check only: not a quality result."""
    return run_tool(load_check_cmd(find_tool(llama_dir, "llama-completion"), model, prompt), timeout_s, runner)
