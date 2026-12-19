"""Opt-in integration test (marker `model`): never runs in `make test`."""
import os
from pathlib import Path

import pytest

from edge_llm.bench.backends.llamacpp import LlamaCppBackend, LlamaCppConfig


@pytest.mark.model
def test_llamacpp_real_binary_opt_in():
    """Opt-in: runs a real llama-bench on a real GGUF. Needs EDGE_LLM_LLAMA_BENCH and EDGE_LLM_GGUF."""
    exe, gguf = os.environ.get("EDGE_LLM_LLAMA_BENCH"), os.environ.get("EDGE_LLM_GGUF")
    if not (exe and gguf and Path(exe).exists() and Path(gguf).exists()):
        pytest.skip("set EDGE_LLM_LLAMA_BENCH and EDGE_LLM_GGUF to run against a real llama.cpp build")
    be = LlamaCppBackend(LlamaCppConfig(Path(exe), Path(gguf), os.environ.get("EDGE_LLM_RELEASE", "unpinned-test")))
    assert be.prefill(64).seconds > 0
