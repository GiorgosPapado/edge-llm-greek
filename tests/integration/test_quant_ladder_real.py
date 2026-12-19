"""Opt-in (marker `model`): build Q8_0 and Q4_K_M of Qwen3-0.6B with the pinned llama.cpp b13024 and load each.

Needs: the safetensors snapshot in runs/models/qwen3-0.6b, a b13024 binary directory (runs/llama.cpp/b13024-cpu/bin or
EDGE_LLM_LLAMA_DIR), the b13024 source in runs/llama.cpp-src/b13024 (convert_hf_to_gguf.py), and an interpreter with
torch, transformers and sentencepiece (the converter imports the last one unconditionally). Anything missing skips with
the reason. Writes to tmp_path only. A load check says nothing about quality.
Run: pytest -m model tests/integration/test_quant_ladder_real.py
"""

import importlib.util
import os
import sys
from pathlib import Path

import pytest

from edge_llm.compress import ladder as L
from edge_llm.compress import llamacpp_tools as lt
from edge_llm.compress.registry import load_compression_registry

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "runs/models/qwen3-0.6b"
SRC = ROOT / "runs/llama.cpp-src/b13024/llama.cpp-b13024"
LLAMA_DIR = Path(os.environ.get("EDGE_LLM_LLAMA_DIR", ROOT / "runs/llama.cpp/b13024-cpu/bin"))


def _skip_reason() -> str | None:
    """Why the real build cannot run here, or None."""
    for what, path in (("weights", MODEL_DIR / "model.safetensors"), ("convert script", SRC / "convert_hf_to_gguf.py")):
        if not path.exists():
            return f"{what} missing: {path}"
    missing = [m for m in ("torch", "transformers", "sentencepiece") if importlib.util.find_spec(m) is None]
    if missing:
        return f"python packages missing for the converter: {missing}"
    try:
        lt.find_tool(LLAMA_DIR, "llama-quantize")
        lt.find_tool(LLAMA_DIR, "llama-completion")
    except lt.ToolError as e:
        return str(e)
    return None


@pytest.mark.model
def test_build_q8_and_q4km_and_load(tmp_path):
    """BF16 -> Q8_0 and Q4_K_M; sizes shrink in order, hashes are 64 hex, both load and print something."""
    reason = _skip_reason()
    if reason:
        pytest.skip(reason)
    reg = load_compression_registry(ROOT / "data/registry/compression.yaml")
    plan = L.plan_ladder(reg, "qwen3-0.6b", ["Q8_0", "Q4_K_M"])
    runner = lt.LoggedRunner(tmp_path / "logs")
    bf16 = tmp_path / plan.artefacts[0].filename
    lt.convert_to_gguf(Path(sys.executable), SRC / "convert_hf_to_gguf.py", MODEL_DIR, bf16, runner)
    sizes = {"BF16": bf16.stat().st_size}
    for art in plan.artefacts[1:]:
        dst = tmp_path / art.filename
        lt.quantize(LLAMA_DIR, bf16, dst, art.quant, runner)
        sizes[art.quant] = dst.stat().st_size
        assert len(L.sha256_file(dst)) == 64
        assert lt.load_check(LLAMA_DIR, dst, runner, prompt="Γεια σου").stdout.strip(), f"{art.quant} printed nothing"
    assert sizes["BF16"] > sizes["Q8_0"] > sizes["Q4_K_M"] > 0, f"size order drifted: {sizes}"
