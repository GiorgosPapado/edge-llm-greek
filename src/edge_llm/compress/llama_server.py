"""llama.cpp generation client for the task evals (plan C4a): one model load per config, greedy, byte-stable.

Two backends behind one interface (`GenerationBackend`): a `llama-server` process (preferred: one load serves all
generations) and, when `llama-server` is missing from the build folder, `llama-completion` once per prompt.
`open_backend` picks the first one available and records the choice in `metadata()`.

Everything that builds a command, a payload or parses a response is pure and unit-tested with fakes (an HTTP
transport, a Popen factory, a runner). Nothing starts a process or touches the network at import time. The server
binds 127.0.0.1 only (there is no host parameter), every start and request has a timeout, and the process tree is
killed on close or on a timeout. A desktop proxy for the app's runtime, not a phone measurement.
"""

from __future__ import annotations

import json
import re
import socket
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import psutil

from edge_llm.compress.llamacpp_tools import ToolError, _kill_tree, find_tool
from edge_llm.compress.toolchain import probe_nvidia_smi

HOST = "127.0.0.1"
CTX = 4096
N_PREDICT = 384  # was 160: too many answers were cut at the limit (review of the first C4c dev run); in the cache key
SEED = 0
STOP_LIMIT, STOP_EOS, STOP_UNKNOWN = "limit", "eos", "unknown"  # per-generation stop types recorded by the task eval
START_TIMEOUT_S = 120.0
REQUEST_TIMEOUT_S = 120.0
HEALTH_POLL_S = 0.5
DEFAULT_NGL = 99
END_OF_TEXT_MARKER = "[end of text]"
DEVICE_RE = re.compile(r"^CUDA(\d+)$")

Transport = Callable[[str, str, dict[str, Any] | None, float], tuple[int, dict[str, Any]]]
Runner = Callable[..., tuple[str, int]]


class ServerError(ToolError):
    """llama-server failed to start, timed out, or returned something unusable."""


class DeviceError(ToolError):
    """The requested compute device is not usable; the message says what to do."""


@dataclass(frozen=True)
class GenerationResult:
    """One greedy generation. `hit_limit` is True when it stopped at n_predict rather than at EOS. `stop_type` is
    "limit", "eos", "other" (a stop word) or "unknown" (the llama-completion fallback does not report it)."""

    text: str
    tokens_predicted: int
    tokens_evaluated: int
    hit_limit: bool
    stop_type: str = STOP_UNKNOWN


def stop_type_of(resp: dict[str, Any]) -> str:
    """Stop type of a `/completion` reply: limit (n_predict reached), eos, other (stop word) or unknown."""
    if resp.get("stopped_limit") or resp.get("stop_type") == "limit":
        return STOP_LIMIT
    if resp.get("stopped_eos") or resp.get("stop_type") == "eos":
        return STOP_EOS
    if resp.get("stopped_word") or resp.get("stop_type") == "word":
        return "other"
    return STOP_UNKNOWN


# ----------------------------------------------------------------------------- device selection


def list_gpus() -> list[str]:
    """Names of the NVIDIA GPUs from nvidia-smi, in index order (CUDA0, CUDA1, ...). Empty when none is usable."""
    probe = probe_nvidia_smi()
    return [g["name"] for g in probe.get("gpus", [])] if probe.get("ok") else []


def validate_device(device: str | None, ngl: int, gpus: list[str]) -> str | None:
    """Return the `--device` value to use: None for pure CPU (ngl 0), else a validated `CUDA<n>`.

    Explicit by design: -ngl > 0 without a device is refused, and a CUDA index that does not exist (or no GPU at
    all) raises DeviceError with the fix, instead of llama.cpp silently falling back to the CPU.
    """
    if ngl < 0:
        raise DeviceError(f"-ngl must be >= 0, got {ngl}")
    if ngl == 0:
        if device not in (None, "", "cpu", "CPU", "none"):
            raise DeviceError(f"device {device!r} with -ngl 0 is contradictory: use --ngl > 0 for a GPU, or no device")
        return None
    if not device:
        raise DeviceError("GPU offload (-ngl > 0) needs an explicit device, e.g. --device CUDA0 (or -ngl 0 for CPU)")
    m = DEVICE_RE.match(device)
    if m is None:
        raise DeviceError(f"unsupported device {device!r}: expected CUDA<index> (e.g. CUDA0) or -ngl 0 for CPU")
    if not gpus:
        raise DeviceError(f"device {device} requested but nvidia-smi lists no GPU: check the driver or use -ngl 0")
    if int(m.group(1)) >= len(gpus):
        raise DeviceError(f"device {device} does not exist: nvidia-smi lists {len(gpus)} GPU(s): {', '.join(gpus)}")
    return device


# ----------------------------------------------------------------------------- pure builders and parsers


def server_cmd(
    exe: Path, model: Path, port: int, device: str | None, ngl: int, ctx: int = CTX, threads: int | None = None
) -> list[str]:
    """`llama-server` command: loopback only, one slot, explicit device and -ngl (`--device none` for the CPU)."""
    cmd = [
        str(exe), "-m", str(model), "--host", HOST, "--port", str(port), "-c", str(ctx), "-np", "1",
        "-ngl", str(ngl), "--device", device if device else "none", "--no-webui",
    ]  # fmt: skip
    return cmd + (["-t", str(threads)] if threads is not None else [])


def completion_payload(prompt: str, n_predict: int = N_PREDICT, seed: int = SEED) -> dict[str, Any]:
    """`/completion` body: greedy, seeded, no prompt cache (so a job never depends on the previous one)."""
    return {
        "prompt": prompt, "temperature": 0, "n_predict": n_predict, "seed": seed, "cache_prompt": False,
        "stream": False,
    }  # fmt: skip


def tokenize_payload(text: str) -> dict[str, Any]:
    """`/tokenize` body: special tokens parsed (chatml markers), no BOS (Qwen3 adds none)."""
    return {"content": text, "add_special": False, "parse_special": True}


def parse_completion(resp: dict[str, Any]) -> GenerationResult:
    """Fields of a `/completion` reply; ServerError when it carries no `content`."""
    if not isinstance(resp.get("content"), str):
        raise ServerError(f"unexpected /completion reply, keys: {sorted(resp)[:8]}")
    return GenerationResult(
        text=resp["content"],
        tokens_predicted=int(resp.get("tokens_predicted", 0)),
        tokens_evaluated=int(resp.get("tokens_evaluated", 0)),
        hit_limit=bool(resp.get("stopped_limit")) or resp.get("stop_type") == "limit",
        stop_type=stop_type_of(resp),
    )


def parse_tokenize(resp: dict[str, Any]) -> list[int]:
    """Token ids of a `/tokenize` reply."""
    toks = resp.get("tokens")
    if not isinstance(toks, list) or not all(isinstance(t, int) for t in toks):
        raise ServerError(f"unexpected /tokenize reply, keys: {sorted(resp)[:8]}")
    return list(toks)


def completion_cmd(
    exe: Path, model: Path, prompt_file: Path, device: str | None, ngl: int, ctx: int = CTX,
    n_predict: int = N_PREDICT, seed: int = SEED, threads: int | None = None,
) -> list[str]:  # fmt: skip
    """`llama-completion` fallback: prompt from a UTF-8 file (argv encoding is unreliable on Windows), greedy."""
    cmd = [
        str(exe), "-m", str(model), "-f", str(prompt_file), "-n", str(n_predict), "-c", str(ctx), "-ngl", str(ngl),
        "--device", device if device else "none", "--no-display-prompt", "-no-cnv", "--temp", "0",
        "--seed", str(seed),
    ]  # fmt: skip
    return cmd + (["-t", str(threads)] if threads is not None else [])


def tokenize_cmd(exe: Path, model: Path, prompt_file: Path) -> list[str]:
    """`llama-tokenize` printing ids only: no BOS, special tokens parsed (its default)."""
    return [str(exe), "-m", str(model), "-f", str(prompt_file), "--ids", "--no-bos", "--log-disable"]


def parse_token_ids(out: str) -> list[int]:
    """Ids from `llama-tokenize --ids` output, a Python-style list such as `[1, 2, 3]`."""
    m = re.search(r"\[([\d,\s-]*)\]", out)
    if m is None:
        raise ToolError(f"no token id list in llama-tokenize output: {out[:120]!r}")
    return [int(t) for t in m.group(1).replace(",", " ").split()]


def clean_completion_output(out: str) -> str:
    """Generated text from llama-completion stdout: drop a trailing end-of-text marker llama.cpp may print."""
    text = out.rstrip()
    if text.endswith(END_OF_TEXT_MARKER):
        text = text[: -len(END_OF_TEXT_MARKER)].rstrip(" ")
    return text


def free_port() -> int:
    """A currently free TCP port on the loopback interface (a short race window is acceptable for a local tool)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((HOST, 0))
        return int(s.getsockname()[1])


# ----------------------------------------------------------------------------- transport


def url_transport(
    method: str, url: str, payload: dict[str, Any] | None, timeout_s: float
) -> tuple[int, dict[str, Any]]:
    """Default HTTP transport (stdlib, UTF-8 JSON, always with a timeout). Returns (status, parsed body)."""
    if timeout_s <= 0:
        raise ServerError("timeout must be positive")
    data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})  # noqa: S310
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as r:  # noqa: S310  the url is built from HOST (loopback), http only
            status, raw = r.status, r.read()
    except urllib.error.HTTPError as e:
        status, raw = e.code, e.read()
    return status, _parse_json(raw)


def _parse_json(raw: bytes) -> dict[str, Any]:
    try:
        body = json.loads(raw.decode("utf-8"))
    except ValueError:
        return {}
    return body if isinstance(body, dict) else {}


# ----------------------------------------------------------------------------- backends


class GenerationBackend(Protocol):
    """What the task eval needs from a llama.cpp backend."""

    def generate(self, prompt: str) -> GenerationResult: ...

    def tokenize(self, text: str) -> list[int]: ...

    def metadata(self) -> dict[str, Any]: ...

    def close(self) -> None: ...


def _default_kill(proc: subprocess.Popen) -> None:
    try:
        ps: psutil.Process | None = psutil.Process(proc.pid)
    except psutil.Error:
        ps = None
    _kill_tree(proc, ps)


class ServerBackend:
    """A `llama-server` process on 127.0.0.1, started lazily by `start()` and killed by `close()` (context manager)."""

    name = "llama-server"

    def __init__(
        self, exe: Path, model: Path, log_dir: Path, device: str | None, ngl: int, threads: int | None = None,
        ctx: int = CTX, transport: Transport = url_transport, spawn: Callable[..., Any] = subprocess.Popen,
        kill: Callable[[Any], None] = _default_kill, port: Callable[[], int] = free_port,
        clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep,
        start_timeout_s: float = START_TIMEOUT_S, request_timeout_s: float = REQUEST_TIMEOUT_S,
    ) -> None:  # fmt: skip
        self.exe, self.model, self.log_dir, self.device, self.ngl = exe, model, log_dir, device, ngl
        self.threads, self.ctx = threads, ctx
        self._transport, self._spawn, self._kill, self._port = transport, spawn, kill, port
        self._clock, self._sleep = clock, sleep
        self.start_timeout_s, self.request_timeout_s = start_timeout_s, request_timeout_s
        self._proc: Any = None
        self._log: Any = None
        self._base = ""
        self.cmd: list[str] = []

    def __enter__(self) -> ServerBackend:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def start(self) -> None:
        """Spawn the server and wait (at most `start_timeout_s`) for /health to answer 200; kill it on any failure."""
        if self._proc is not None:
            return
        port = self._port()
        self._base = f"http://{HOST}:{port}"
        self.cmd = server_cmd(self.exe, self.model, port, self.device, self.ngl, self.ctx, self.threads)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._log = open(self.log_dir / f"llama-server-{port}.log", "wb")  # noqa: SIM115  closed in close()
        try:
            self._proc = self._spawn(self.cmd, stdout=self._log, stderr=subprocess.STDOUT)
            self._wait_ready()
        except BaseException:
            self.close()
            raise

    def _wait_ready(self) -> None:
        deadline = self._clock() + self.start_timeout_s
        while self._clock() < deadline:
            if self._proc.poll() is not None:
                raise ServerError(
                    f"llama-server exited with code {self._proc.poll()} while loading (see {self.log_dir})"
                )
            try:
                status, _ = self._transport("GET", f"{self._base}/health", None, min(5.0, self.start_timeout_s))
            except (OSError, ServerError):  # not listening yet (URLError and timeouts are OSErrors)
                status = 0
            if status == 200:
                return
            self._sleep(HEALTH_POLL_S)
        raise ServerError(f"llama-server not ready after {self.start_timeout_s:.0f} s (see {self.log_dir})")

    def _call(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        if self._proc is None:
            raise ServerError("llama-server is not running: call start() or use it as a context manager")
        try:
            status, body = self._transport("POST", f"{self._base}{path}", payload, self.request_timeout_s)
        except (OSError, ServerError) as e:  # timeout or connection loss: the slot may be stuck, so kill the tree
            self.close()
            raise ServerError(f"{path} failed ({type(e).__name__}: {e}); server killed") from e
        if status != 200:
            raise ServerError(f"{path} returned HTTP {status}: {str(body)[:200]}")
        return body

    def generate(self, prompt: str) -> GenerationResult:
        return parse_completion(self._call("/completion", completion_payload(prompt)))

    def tokenize(self, text: str) -> list[int]:
        return parse_tokenize(self._call("/tokenize", tokenize_payload(text)))

    def metadata(self) -> dict[str, Any]:
        return {
            "backend": self.name, "executable": self.exe.name, "ctx": self.ctx, "slots": 1, "host": HOST,
            "device": self.device or "cpu", "ngl": self.ngl, "threads": self.threads,
            "decoding": {"temperature": 0, "n_predict": N_PREDICT, "seed": SEED, "cache_prompt": False},
        }  # fmt: skip

    def close(self) -> None:
        proc, self._proc = self._proc, None
        try:
            if proc is not None and proc.poll() is None:
                self._kill(proc)
        finally:
            if self._log is not None:
                self._log.close()
                self._log = None


class CompletionBackend:
    """Fallback: `llama-completion` once per prompt (the model is reloaded every call: slow, but same decoding)."""

    name = "llama-completion"

    def __init__(
        self, exe: Path, model: Path, work_dir: Path, runner: Runner, device: str | None, ngl: int,
        threads: int | None = None, ctx: int = CTX, tokenizer_exe: Path | None = None,
        timeout_s: float = REQUEST_TIMEOUT_S,
    ) -> None:  # fmt: skip
        self.exe, self.model, self.work_dir, self.runner = exe, model, work_dir, runner
        self.device, self.ngl, self.threads, self.ctx = device, ngl, threads, ctx
        self.tokenizer_exe, self.timeout_s = tokenizer_exe, timeout_s
        self._n = 0

    def _prompt_file(self, text: str) -> Path:
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self._n += 1
        path = self.work_dir / f"prompt-{self._n}.txt"
        path.write_bytes(text.encode("utf-8"))
        return path

    def generate(self, prompt: str) -> GenerationResult:
        cmd = completion_cmd(
            self.exe, self.model, self._prompt_file(prompt), self.device, self.ngl, self.ctx, threads=self.threads
        )
        out, _peak = self.runner(cmd, self.timeout_s)
        text = clean_completion_output(out)
        return GenerationResult(
            text=text, tokens_predicted=0, tokens_evaluated=0, hit_limit=False, stop_type=STOP_UNKNOWN
        )

    def tokenize(self, text: str) -> list[int]:
        if self.tokenizer_exe is None:
            raise ToolError("llama-tokenize is not in the llama.cpp folder: the fallback cannot tokenize")
        out, _peak = self.runner(tokenize_cmd(self.tokenizer_exe, self.model, self._prompt_file(text)), self.timeout_s)
        return parse_token_ids(out)

    def metadata(self) -> dict[str, Any]:
        return {
            "backend": self.name, "executable": self.exe.name, "ctx": self.ctx, "host": None,
            "device": self.device or "cpu", "ngl": self.ngl, "threads": self.threads,
            "decoding": {"temperature": 0, "n_predict": N_PREDICT, "seed": SEED, "cache_prompt": False},
            "note": "token counts and hit_limit are not reported by this backend",
        }  # fmt: skip

    def close(self) -> None:  # nothing persistent: each call is its own process
        return None


def open_backend(
    llama_dir: Path, model: Path, log_dir: Path, device: str | None, ngl: int = DEFAULT_NGL,
    threads: int | None = None, runner: Runner | None = None, gpus: list[str] | None = None,
) -> tuple[GenerationBackend, dict[str, Any]]:  # fmt: skip
    """Validate the device, then return (backend, backend metadata): llama-server, else llama-completion.

    The server is started here (a start failure raises; it does not fall back, a broken server is not a missing
    one). `runner` is the fallback's (cmd, timeout) -> (stdout, peak_rss) callable, e.g. a `LoggedRunner`.
    `gpus` defaults to `list_gpus()` and is only read when ngl > 0.
    """
    chosen = validate_device(device, ngl, list_gpus() if gpus is None and ngl > 0 else (gpus or []))
    try:
        server = ServerBackend(find_tool(llama_dir, "llama-server"), model, log_dir, chosen, ngl, threads)
    except ToolError as missing:
        if runner is None:
            raise ToolError(f"{missing}; a runner is needed for the llama-completion fallback") from missing
        try:
            tok: Path | None = find_tool(llama_dir, "llama-tokenize")
        except ToolError:
            tok = None
        fallback = CompletionBackend(
            find_tool(llama_dir, "llama-completion"),
            model,
            log_dir / "prompts",
            runner,
            chosen,
            ngl,
            threads,
            tokenizer_exe=tok,
        )
        meta = fallback.metadata() | {"fallback_reason": str(missing)}
        return fallback, meta
    server.start()
    return server, server.metadata() | {"fallback_reason": None}
