"""compress/llama_server.py: command, payload and parsing are pure; process handling runs on fakes (no model, no GPU).

Every text case runs on Greek, English and Greeklish. The real-binary checks are in
tests/integration/test_task_eval_real.py.
"""

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from edge_llm.compress import llama_server as LS
from edge_llm.compress.llamacpp_tools import ToolError

PROMPTS = {
    "el": "Πότε ραντίζω την ελιά για τον δάκο;",
    "en": "When do I spray olive trees against the olive fly?",
    "greeklish": "Pote rantizo tin elia gia ton dako?",
}
EXE, MODEL = Path("llama-server.exe"), Path("m.gguf")


# ----------------------------------------------------------------------------- device


def test_cpu_needs_no_device():
    assert LS.validate_device(None, 0, []) is None
    assert LS.validate_device("cpu", 0, []) is None


def test_cpu_with_a_cuda_device_is_contradictory():
    with pytest.raises(LS.DeviceError, match="contradictory"):
        LS.validate_device("CUDA0", 0, ["RTX 3060"])


def test_gpu_offload_needs_an_explicit_device():
    with pytest.raises(LS.DeviceError, match="explicit device"):
        LS.validate_device(None, 99, ["RTX 3060"])


def test_valid_cuda_device():
    assert LS.validate_device("CUDA1", 99, ["a", "b"]) == "CUDA1"


@pytest.mark.parametrize(
    ("device", "gpus", "fragment"),
    [("CUDA0", [], "no GPU"), ("CUDA2", ["a", "b"], "does not exist"), ("Vulkan0", ["a"], "unsupported device")],
)
def test_missing_or_unknown_gpu_gives_an_actionable_error(device, gpus, fragment):
    with pytest.raises(LS.DeviceError, match=fragment):
        LS.validate_device(device, 99, gpus)


def test_negative_ngl_rejected():
    with pytest.raises(LS.DeviceError):
        LS.validate_device(None, -1, [])


# ----------------------------------------------------------------------------- pure builders


def test_server_cmd_is_loopback_single_slot_with_explicit_device():
    cmd = LS.server_cmd(EXE, MODEL, 8123, "CUDA0", 99, threads=8)
    assert cmd[cmd.index("--host") + 1] == "127.0.0.1"
    assert cmd[cmd.index("-np") + 1] == "1"
    assert cmd[cmd.index("-c") + 1] == "4096"
    assert cmd[cmd.index("--device") + 1] == "CUDA0"
    assert cmd[cmd.index("-ngl") + 1] == "99"
    assert cmd[cmd.index("--port") + 1] == "8123"
    assert cmd[-2:] == ["-t", "8"]
    assert "0.0.0.0" not in cmd  # noqa: S104  the builder has no host parameter at all


def test_server_cmd_cpu_uses_device_none_and_ngl_zero():
    cmd = LS.server_cmd(EXE, MODEL, 1, None, 0)
    assert cmd[cmd.index("--device") + 1] == "none"
    assert cmd[cmd.index("-ngl") + 1] == "0"
    assert "-t" not in cmd


@pytest.mark.parametrize("prompt", PROMPTS.values(), ids=PROMPTS)
def test_completion_payload_is_greedy_seeded_uncached(prompt):
    p = LS.completion_payload(prompt)
    assert LS.N_PREDICT == 384  # raised from 160 after the review of the first dev run (answers hit the limit)
    assert p == {
        "prompt": prompt, "temperature": 0, "n_predict": 384, "seed": 0, "cache_prompt": False, "stream": False,
    }  # fmt: skip
    assert json.loads(json.dumps(p, ensure_ascii=False).encode("utf-8").decode("utf-8")) == p


def test_tokenize_payload_parses_special_without_bos():
    assert LS.tokenize_payload("<|im_start|>user\nΓεια<|im_end|>") == {
        "content": "<|im_start|>user\nΓεια<|im_end|>", "add_special": False, "parse_special": True,
    }  # fmt: skip


@pytest.mark.parametrize("prompt", PROMPTS.values(), ids=PROMPTS)
def test_completion_cmd_reads_the_prompt_from_a_file_not_argv(prompt):
    cmd = LS.completion_cmd(Path("llama-completion.exe"), MODEL, Path("p.txt"), None, 0, threads=4)
    assert prompt not in cmd
    assert cmd[cmd.index("-f") + 1] == "p.txt"
    assert cmd[cmd.index("--temp") + 1] == "0"
    assert cmd[cmd.index("--seed") + 1] == "0"
    assert cmd[cmd.index("-n") + 1] == "384"
    assert cmd[cmd.index("--device") + 1] == "none"
    assert "-no-cnv" in cmd


def test_parse_completion():
    r = LS.parse_completion(
        {"content": "Τον Ιούνιο.", "tokens_predicted": 5, "tokens_evaluated": 300, "stop_type": "eos"}
    )
    assert (r.text, r.tokens_predicted, r.tokens_evaluated, r.hit_limit) == ("Τον Ιούνιο.", 5, 300, False)
    assert LS.parse_completion({"content": "x", "stopped_limit": True}).hit_limit is True
    assert LS.parse_completion({"content": "x", "stop_type": "limit"}).hit_limit is True


def test_parse_completion_rejects_an_error_body():
    with pytest.raises(LS.ServerError, match="unexpected"):
        LS.parse_completion({"error": {"code": 500}})


def test_parse_tokenize():
    assert LS.parse_tokenize({"tokens": [1, 2, 3]}) == [1, 2, 3]
    for bad in ({}, {"tokens": ["a"]}, {"tokens": "x"}):
        with pytest.raises(LS.ServerError):
            LS.parse_tokenize(bad)


def test_parse_token_ids_and_output_cleanup():
    assert LS.parse_token_ids("[198, 4710, 25]\n") == [198, 4710, 25]
    assert LS.parse_token_ids("[]") == []
    with pytest.raises(ToolError):
        LS.parse_token_ids("nothing")
    assert LS.clean_completion_output("Καλημέρα. [end of text]\n") == "Καλημέρα."
    assert LS.clean_completion_output("Hello there\n") == "Hello there"


def test_free_port_is_bindable_range():
    assert 0 < LS.free_port() < 65536


# ----------------------------------------------------------------------------- process handling on fakes


class FakeProc:
    def __init__(self, exits_with: int | None = None):
        self.pid = 4242
        self.code = exits_with

    def poll(self):
        return self.code


class Rig:
    """Scripted transport + spawn + clock. `health` is the list of statuses /health returns, in order."""

    def __init__(self, health=(200,), completion=None, proc=None, raise_on=None):
        self.health = list(health)
        self.completion = completion or {"content": "ok", "tokens_predicted": 2, "tokens_evaluated": 9}
        self.proc = proc or FakeProc()
        self.raise_on = raise_on
        self.calls: list[tuple[str, str, dict | None, float]] = []
        self.spawned: list[list[str]] = []
        self.killed: list[FakeProc] = []
        self.now = 0.0

    def transport(self, method, url, payload, timeout):
        self.calls.append((method, url, payload, timeout))
        if self.raise_on and url.endswith(self.raise_on):
            raise TimeoutError("timed out")
        if url.endswith("/health"):
            return (self.health.pop(0) if len(self.health) > 1 else self.health[0]), {}
        if url.endswith("/completion"):
            return 200, self.completion
        if url.endswith("/tokenize"):
            return 200, {"tokens": [7, 8]}
        return 404, {}

    def spawn(self, cmd, **kwargs):
        self.spawned.append(cmd)
        assert kwargs["stderr"] is not None
        return self.proc

    def backend(self, tmp_path, **kw):
        return LS.ServerBackend(
            EXE, MODEL, tmp_path / "logs", "CUDA0", 99, 4, transport=self.transport, spawn=self.spawn,
            kill=self.killed.append, port=lambda: 5555, clock=lambda: self.now, sleep=self._sleep, **kw,
        )  # fmt: skip

    def _sleep(self, s):
        self.now += s


def test_start_waits_for_health_then_generates(tmp_path):
    rig = Rig(health=(503, 503, 200))
    with rig.backend(tmp_path) as srv:
        for prompt in PROMPTS.values():
            assert srv.generate(prompt).text == "ok"
        assert srv.tokenize(PROMPTS["greeklish"]) == [7, 8]
    health = [c for c in rig.calls if c[1].endswith("/health")]
    assert len(health) == 3
    assert all(c[1].startswith("http://127.0.0.1:5555/") for c in rig.calls)
    posts = [c for c in rig.calls if c[0] == "POST"]
    assert [c[2]["prompt"] for c in posts if c[1].endswith("/completion")] == list(PROMPTS.values())
    assert all(c[3] == 120.0 for c in posts)  # per-request timeout
    assert rig.killed == [rig.proc]  # closed on exit: tree killed
    assert rig.spawned[0][rig.spawned[0].index("--host") + 1] == "127.0.0.1"


def test_start_timeout_kills_the_process(tmp_path):
    rig = Rig(health=(503,))
    srv = rig.backend(tmp_path)
    with pytest.raises(LS.ServerError, match="not ready after 120"):
        srv.start()
    assert rig.killed == [rig.proc]
    assert rig.now >= 120.0


def test_server_that_exits_while_loading_is_reported(tmp_path):
    rig = Rig(proc=FakeProc(exits_with=3))
    with pytest.raises(LS.ServerError, match="exited with code 3"):
        rig.backend(tmp_path).start()
    assert rig.killed == []  # nothing left to kill


def test_request_timeout_kills_the_server(tmp_path):
    rig = Rig(raise_on="/completion")
    srv = rig.backend(tmp_path)
    srv.start()
    with pytest.raises(LS.ServerError, match="server killed"):
        srv.generate(PROMPTS["el"])
    assert rig.killed == [rig.proc]
    with pytest.raises(LS.ServerError, match="not running"):
        srv.generate(PROMPTS["en"])


def test_http_error_status_is_reported_without_killing(tmp_path):
    rig = Rig()
    with rig.backend(tmp_path) as srv:
        rig.transport = lambda m, u, p, t: (200, {}) if u.endswith("/health") else (500, {"error": "boom"})
        srv._transport = rig.transport
        with pytest.raises(LS.ServerError, match="HTTP 500"):
            srv.generate(PROMPTS["en"])
        assert rig.killed == []


def test_close_is_idempotent_and_metadata_records_the_choice(tmp_path):
    rig = Rig()
    srv = rig.backend(tmp_path)
    srv.start()
    meta = srv.metadata()
    assert meta["backend"] == "llama-server" and meta["device"] == "CUDA0" and meta["slots"] == 1
    assert meta["decoding"]["seed"] == 0
    srv.close()
    srv.close()
    assert len(rig.killed) == 1


def test_url_transport_round_trips_utf8_over_loopback():
    seen: list[bytes] = []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            seen.append(self.rfile.read(int(self.headers["Content-Length"])))
            body = json.dumps({"content": "Ναι"}, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    httpd = HTTPServer((LS.HOST, 0), H)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        status, body = LS.url_transport(
            "POST", f"http://{LS.HOST}:{httpd.server_address[1]}/completion", {"prompt": PROMPTS["el"]}, 5.0
        )
    finally:
        httpd.shutdown()
        httpd.server_close()
    assert status == 200 and body == {"content": "Ναι"}
    assert json.loads(seen[0].decode("utf-8")) == {"prompt": PROMPTS["el"]}


def test_url_transport_needs_a_positive_timeout():
    with pytest.raises(LS.ServerError):
        LS.url_transport("GET", "http://127.0.0.1:1/health", None, 0)


# ----------------------------------------------------------------------------- fallback and selection


def _touch(d: Path, *names: str) -> None:
    for n in names:
        (d / (f"{n}.exe" if sys.platform == "win32" else n)).write_bytes(b"")


def test_fallback_to_llama_completion_when_server_missing(tmp_path):
    _touch(tmp_path, "llama-completion", "llama-tokenize")
    calls = []

    def runner(cmd, timeout_s):
        calls.append((cmd, timeout_s))
        text = Path(cmd[cmd.index("-f") + 1]).read_text(encoding="utf-8") if "-f" in cmd else ""
        return ("[5, 6]" if "--ids" in cmd else f"{text[::-1]} [end of text]"), 0

    backend, meta = LS.open_backend(tmp_path, MODEL, tmp_path / "log", None, 0, runner=runner)
    assert meta["backend"] == "llama-completion"
    assert "llama-server not found" in meta["fallback_reason"]
    for prompt in PROMPTS.values():
        assert backend.generate(prompt).text == prompt[::-1]  # file round trip kept Greek intact
    assert backend.tokenize(PROMPTS["greeklish"]) == [5, 6]
    assert all(t == 120.0 for _, t in calls)


def test_fallback_without_runner_or_tool_is_an_error(tmp_path):
    with pytest.raises(ToolError, match="runner is needed"):
        LS.open_backend(tmp_path, MODEL, tmp_path / "log", None, 0)
    with pytest.raises(ToolError, match="llama-completion"):
        LS.open_backend(tmp_path, MODEL, tmp_path / "log", None, 0, runner=lambda c, t: ("", 0))


def test_fallback_tokenize_without_tool_says_so(tmp_path):
    _touch(tmp_path, "llama-completion")
    backend, _ = LS.open_backend(tmp_path, MODEL, tmp_path / "log", None, 0, runner=lambda c, t: ("", 0))
    with pytest.raises(ToolError, match="llama-tokenize"):
        backend.tokenize(PROMPTS["en"])


def test_open_backend_validates_the_device_before_anything_else(tmp_path):
    with pytest.raises(LS.DeviceError, match="no GPU"):
        LS.open_backend(tmp_path, MODEL, tmp_path / "log", "CUDA0", 99, gpus=[])
    with pytest.raises(LS.DeviceError, match="explicit device"):
        LS.open_backend(tmp_path, MODEL, tmp_path / "log", None, 99, gpus=["RTX"])
