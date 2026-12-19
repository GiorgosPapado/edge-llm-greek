"""Opt-in (markers `model` and `gpu`): the real llama.cpp generation client (plan C4a), never run by `make test`.

Checks, with a real Qwen3-0.6B GGUF: the backend's token ids for an el, an en and a greeklish prompt equal the HF
tokenizer's ids of the same string (special tokens parsed, no BOS), and each prompt gets one greedy answer.
Needs: the b13024 binaries (default runs/llama.cpp/b13024-cuda/bin, or EDGE_LLM_LLAMA_DIR), a GGUF (default
runs/quant/qwen3-0.6b-Q4_K_M.gguf, or EDGE_LLM_TEST_GGUF), the HF tokenizer files of Qwen3-0.6B in a local directory
(default runs/models/qwen3-0.6b, or EDGE_LLM_TEST_TOKENIZER_DIR; read locally, nothing is downloaded), a GPU
(EDGE_LLM_TEST_DEVICE, default CUDA0; EDGE_LLM_TEST_NGL, default 99, 0 = CPU) and the `transformers` package.
Anything missing skips with the reason. If llama-server is missing the llama-completion fallback is used and the
metadata says so.
Run: pytest -q -m "model and gpu" tests/integration/test_task_eval_real.py
"""

import os
from pathlib import Path

import pytest

from edge_llm.compress.llama_server import open_backend
from edge_llm.compress.llamacpp_tools import LoggedRunner, ToolError, find_tool

ROOT = Path(__file__).resolve().parents[2]
LLAMA_DIR = Path(os.environ.get("EDGE_LLM_LLAMA_DIR", ROOT / "runs/llama.cpp/b13024-cuda/bin"))
GGUF = Path(os.environ.get("EDGE_LLM_TEST_GGUF", ROOT / "runs/quant/qwen3-0.6b-Q4_K_M.gguf"))
TOKENIZER_DIR = Path(os.environ.get("EDGE_LLM_TEST_TOKENIZER_DIR", ROOT / "runs/models/qwen3-0.6b"))
DEVICE = os.environ.get("EDGE_LLM_TEST_DEVICE", "CUDA0")
NGL = int(os.environ.get("EDGE_LLM_TEST_NGL", "99"))

SYSTEM = "Απαντάς μόνο με βάση τα αποσπάσματα."
QUESTIONS = {
    "el": "Πότε ραντίζω την ελιά για τον δάκο;",
    "en": "When do I spray olive trees against the olive fly?",
    "greeklish": "Pote rantizo tin elia gia ton dako?",
}


def _chatml(question: str) -> str:
    """A chatml prompt with the empty think block (thinking off), the shape the app sends."""
    return (
        f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{question}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def _skip_reason() -> str | None:
    if not GGUF.is_file():
        return f"GGUF missing: {GGUF} (tools/quant_ladder.py or EDGE_LLM_TEST_GGUF)"
    if not (TOKENIZER_DIR / "tokenizer.json").is_file():
        return f"HF tokenizer files missing: {TOKENIZER_DIR} (EDGE_LLM_TEST_TOKENIZER_DIR)"
    try:
        find_tool(LLAMA_DIR, "llama-completion")
    except ToolError as e:
        return str(e)
    return None


@pytest.mark.model
@pytest.mark.gpu
def test_token_ids_match_hf_and_each_prompt_gets_one_greedy_answer(tmp_path):
    if (why := _skip_reason()) is not None:
        pytest.skip(why)
    transformers = pytest.importorskip("transformers", reason="needs transformers for the HF tokenizer")
    hf = transformers.AutoTokenizer.from_pretrained(str(TOKENIZER_DIR), local_files_only=True)
    backend, meta = open_backend(
        LLAMA_DIR, GGUF, tmp_path / "logs", DEVICE, NGL, runner=LoggedRunner(tmp_path / "runs")
    )
    try:
        assert meta["backend"] in ("llama-server", "llama-completion")
        for lang, question in QUESTIONS.items():
            prompt = _chatml(question)
            assert backend.tokenize(prompt) == hf.encode(prompt, add_special_tokens=False), f"token ids differ ({lang})"
            answer = backend.generate(prompt)
            assert answer.text.strip(), f"empty answer ({lang})"
    finally:
        backend.close()
