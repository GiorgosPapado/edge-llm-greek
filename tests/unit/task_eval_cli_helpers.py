"""Shared fixtures of the task-eval driver tests (C4c / T1): tiny manifests with fake GGUF files, a fake llama.cpp
backend, an injected `Env`. No GPU, model, network or llama.cpp binary; everything lives under tmp_path.

The eval set is the committed, read-only data/eval/synthetic_retrieval_v1; the test ledger is always a temporary one
(`root=tmp_path`, never the real data/eval ledger notes or runs/test_ledger.jsonl).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from edge_llm.compress.llama_server import GenerationResult, ServerError
from edge_llm.eval.ledger import TestLedger

ROOT = Path(__file__).resolve().parents[2]
V1 = ROOT / "data" / "eval" / "synthetic_retrieval_v1"
GREEK = "Η απάντηση βρίσκεται στο κείμενο [1]."
ENGLISH = "The answer is in the document [1]."
GREEKLISH = "H apantisi vrisketai sto keimeno [1]."
LADDER = (("BF16", "none"), ("Q8_0", "none"), ("Q4_K_M", "none"), ("Q4_K_M", "greek"), ("Q2_K", "none"))
MODELS = ("qwen3-0.6b", "qwen3-1.7b")


def load_tool() -> Any:
    spec = importlib.util.spec_from_file_location("task_eval_tool_under_test", ROOT / "tools" / "task_eval.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def make_manifest(directory: Path, model_id: str, ladder=LADDER) -> Path:
    """A valid ladder manifest whose artefacts are small fake files (content = their name), hashes real."""
    directory.mkdir(parents=True, exist_ok=True)
    arts = []
    for quant, imat in ladder:
        name = f"{model_id}-{quant}" + ("" if imat == "none" else f"-imat-{imat}") + ".gguf"
        data = f"fake gguf {name}".encode()
        (directory / name).write_bytes(data)
        arts.append({
            "name": name, "quant": quant, "imatrix_id": imat, "sha256": hashlib.sha256(data).hexdigest(),
            "size_bytes": len(data), "commands": [],
            **({} if imat == "none" else {"imatrix_sha256": "a" * 64, "imatrix_source": "greek wikipedia"}),
        })  # fmt: skip
    man = {
        "model_id": model_id, "base_hf_repo": f"Qwen/{model_id.upper()}", "base_revision": "rev-" + model_id,
        "licence_register_id": "qwen3-0.6b-1.7b-4b", "llamacpp_tag": "b13024", "llamacpp_commit": "2ed8d09",
        "llamacpp_commit_source": "test", "convert_script_source": "test", "tool_builds": {}, "created": "2026-12-13",
        "artefacts": arts,
    }  # fmt: skip
    path = directory / "manifest.json"
    path.write_text(json.dumps(man), encoding="utf-8")
    return path


def make_manifests(root: Path) -> list[Path]:
    return [make_manifest(root / "quant" / m, m) for m in MODELS]


class FakeBackend:
    """A `GenerationBackend`: the answer depends on the artefact name (Q2_K answers in English: fails the floor)."""

    def __init__(self, rung, answer: Callable[[Any], str], fail_after: int | None = None) -> None:
        self.rung, self._answer, self.fail_after = rung, answer, fail_after
        self.calls = 0
        self.closed = False

    def generate(self, prompt: str) -> GenerationResult:
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise ServerError("fake server died")
        return GenerationResult(self._answer(self.rung), 12, len(prompt) // 4, False, "eos")

    def tokenize(self, text: str) -> list[int]:
        return []

    def metadata(self) -> dict[str, Any]:
        return {"backend": "fake-server", "executable": "llama-server.exe", "slots": 1, "host": "127.0.0.1",
                "decoding": {"temperature": 0, "n_predict": 384, "seed": 0}, "fallback_reason": None}  # fmt: skip

    def close(self) -> None:
        self.closed = True


def default_answer(rung) -> str:
    return ENGLISH if rung.key.quant == "Q2_K" else GREEK


class FakeWorld:
    """Collects what the driver did: backends opened, output lines. `fail_after` maps an artefact name to a limit."""

    def __init__(self, answer: Callable[[Any], str] = default_answer) -> None:
        self.answer, self.fail_after = answer, {}
        self.backends: list[FakeBackend] = []
        self.lines: list[str] = []

    def open_backend(self, llama_dir, rung, log_dir, device, ngl, threads):
        b = FakeBackend(rung, self.answer, self.fail_after.get(rung.name))
        b.opened_with = (Path(llama_dir).parent.name, device, ngl, threads)
        self.backends.append(b)
        return b, b.metadata()

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


def make_env(tool, tmp_path: Path, world: FakeWorld, code_version: str = "abc1234", gpus=("RTX 3060",)):
    return tool.Env(
        root=tmp_path,
        code_version=lambda: code_version,
        binary_sha=lambda d: "b" * 64,
        dll_sha=lambda d: {"ggml-base.dll": "d" * 64, "ggml-cuda.dll": "e" * 64},
        gpus=lambda: list(gpus),
        machine=lambda: "NVIDIA GeForce RTX 3060 12 GB desktop",
        hw=lambda: {"soc": "AMD64 test soc", "os": "Windows test", "ram_gb": 63.0},
        open_backend=world.open_backend,
        today=lambda: "2026-12-13",
        out=world.lines.append,
    )


def common_args(tmp_path: Path, manifests: list[Path], tag: str = "t1") -> list[str]:
    out = ["--tag", tag, "--data-dir", str(V1)]
    for m in manifests:
        out += ["--manifest", str(m)]
    return out


def cuda_dir(tmp_path: Path) -> str:
    return str(tmp_path / "runs" / "llama.cpp" / "b13024-cuda" / "bin")


def cpu_dir(tmp_path: Path) -> str:
    return str(tmp_path / "runs" / "llama.cpp" / "b13024-cpu" / "bin")


def run_dev(tool, tmp_path: Path, world: FakeWorld, manifests: list[Path], tag: str = "t1") -> int:
    argv = ["run", *common_args(tmp_path, manifests, tag), "--llama-dir", cuda_dir(tmp_path), "--device", "CUDA0"]
    return tool.main(argv, make_env(tool, tmp_path, world))


def write_registration(root: Path, ledger_path: Path) -> None:
    """A temporary ledger holding one registration line, plus the LEDGER.json note that commits to its hash (the
    layout the real continuity guard checks). Everything under `root` (a tmp_path)."""
    led = TestLedger(ledger_path, root=None)
    led.record({"code_commit": "reg", "data_snapshot_hash": "d" * 8, "prompt_hash": "p" * 8, "kind": "registration"},
               {}, split_id="inv-v1-seed0-dev0.6")  # fmt: skip
    line = ledger_path.read_text(encoding="utf-8").splitlines()[0]
    note = root / "data" / "eval" / "tmpset" / "LEDGER.json"
    note.parent.mkdir(parents=True, exist_ok=True)
    note.write_text(
        json.dumps({"ledger_line_sha256": hashlib.sha256(line.encode("utf-8")).hexdigest()}), encoding="utf-8"
    )
