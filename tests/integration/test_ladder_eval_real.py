"""Opt-in (markers `model` and `gpu`): llama-perplexity on a tiny held-out slice with the real Qwen3-0.6B GGUFs.

Needs: runs/quant/qwen3-0.6b-BF16.gguf and -Q4_K_M.gguf (tools/quant_ladder.py), the CUDA b13024 binaries in
runs/llama.cpp/b13024-cuda/bin (or EDGE_LLM_LLAMA_DIR; EDGE_LLM_TEST_NGL sets -ngl, default 99, 0 = CPU),
and data/corpora/splits/heldout_wikipedia_shard2.txt. Anything missing skips with the reason. Writes to tmp_path only
(about 150 MB of logits). Checks that the real output parses and that KLD of the BF16 against itself is ~0.
Run: pytest -m "model and gpu" tests/integration/test_ladder_eval_real.py
"""

import importlib.util
import os
import sys
from pathlib import Path

import pytest

from edge_llm.compress import ppl as P
from edge_llm.compress.llamacpp_tools import ToolError, find_tool

ROOT = Path(__file__).resolve().parents[2]
LLAMA_DIR = Path(os.environ.get("EDGE_LLM_LLAMA_DIR", ROOT / "runs/llama.cpp/b13024-cuda/bin"))
QUANT = ROOT / "runs/quant"
TEXT = ROOT / "data/corpora/splits/heldout_wikipedia_shard2.txt"
CHUNKS = 2
NGL = int(os.environ.get("EDGE_LLM_TEST_NGL", "99"))


def _tool():
    spec = importlib.util.spec_from_file_location("ladder_eval", ROOT / "tools/ladder_eval.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ladder_eval"] = mod
    spec.loader.exec_module(mod)
    return mod


def _skip_reason() -> str | None:
    for what, path in (("BF16 GGUF", QUANT / "qwen3-0.6b-BF16.gguf"), ("Q4_K_M GGUF", QUANT / "qwen3-0.6b-Q4_K_M.gguf"),
                       ("held-out text", TEXT)):  # fmt: skip
        if not path.is_file():
            return f"{what} missing: {path}"
    try:
        find_tool(LLAMA_DIR, "llama-perplexity")
    except ToolError as e:
        return str(e)
    return None


@pytest.mark.model
@pytest.mark.gpu
def test_perplexity_and_kld_on_real_output(tmp_path):
    """Real output of both modes parses; BF16 against its own logits has KLD ~0 and the quant has KLD > 0."""
    reason = _skip_reason()
    if reason:
        pytest.skip(reason)
    tool = _tool()
    exe = str(find_tool(LLAMA_DIR, "llama-perplexity"))
    text = tmp_path / "slice.txt"
    text.write_text(TEXT.read_text(encoding="utf-8")[:12000], encoding="utf-8")  # about 5k tokens: 9+ windows
    bf16, q4 = QUANT / "qwen3-0.6b-BF16.gguf", QUANT / "qwen3-0.6b-Q4_K_M.gguf"
    logits = tmp_path / "base.bin"
    out, err, _ = tool.run_tool(tool.perplexity_cmd(exe, bf16, text, NGL, CHUNKS, base=logits), 900, tmp_path, "base")
    base = P.parse_perplexity(err + "\n" + out)
    assert (base.n_chunks, base.ctx, base.scored_tokens) == (CHUNKS, 512, CHUNKS * 255)
    assert 1.0 < base.ppl < 1000.0, f"implausible BF16 perplexity {base.ppl}"

    def kld(model):
        cmd = tool.perplexity_cmd(exe, model, text, NGL, CHUNKS, base=logits, kld=True)
        o, e, _ = tool.run_tool(cmd, 900, tmp_path, f"kld-{model.stem}")
        return P.parse_kld(e + "\n" + o)

    self_kld, q4_kld = kld(bf16), kld(q4)
    assert self_kld.kld_mean < 1e-3, f"BF16 against its own logits drifted: {self_kld.kld_mean}"
    assert q4_kld.kld_mean > self_kld.kld_mean, "Q4_K_M should differ from BF16 more than BF16 from itself"
    assert q4_kld.ppl_base == pytest.approx(base.ppl, rel=1e-3), "KLD base perplexity must equal the plain BF16 run"
