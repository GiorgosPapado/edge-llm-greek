"""Pure VRAM estimator for LoRA / QLoRA SFT (batch size scales the per-token terms; no torch, no I/O).

Estimates, TO BE MEASURED (`torch.cuda.max_memory_allocated`). Formula, from the plan:
  weights (bf16 2 B/param; NF4 ~0.53 B/param on the non-embedding weights, embeddings kept bf16)
  + LoRA 16 B/param (fp32 copy, grad, 2 Adam states)
  + logits tokens x vocab x 10 B (bf16, fp32 upcast, grad)
  + checkpointed activations tokens x hidden x 2 B x layers x 2
  + 0.7 GB CUDA context / allocator.
LoRA is on all 7 linear layers per block. GB means 1e9 bytes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

GB = 1e9
BF16_BYTES = 2
NF4_BYTES_PER_PARAM = 0.53
LORA_BYTES_PER_PARAM = 16
LOGIT_BYTES_PER_TOKEN_VOCAB = 10
CUDA_OVERHEAD_GB = 0.7
METHODS = ("lora_bf16", "qlora_nf4")


@dataclass(frozen=True)
class MemoryBreakdown:
    weights_gb: float
    lora_gb: float
    logits_gb: float
    activations_gb: float
    overhead_gb: float
    lora_params: int
    base_params: int

    @property
    def total_gb(self) -> float:
        return self.weights_gb + self.lora_gb + self.logits_gb + self.activations_gb + self.overhead_gb

    def fits(self, budget_gb: float) -> bool:
        return self.total_gb <= budget_gb

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "total_gb": self.total_gb}


def _dims(cfg: dict[str, Any]) -> tuple[int, int, int, int, int, int, int]:
    try:
        h = int(cfg["hidden_size"])
        layers = int(cfg["num_hidden_layers"])
        ff = int(cfg["intermediate_size"])
        heads = int(cfg["num_attention_heads"])
        vocab = int(cfg["vocab_size"])
    except KeyError as exc:
        raise ValueError(f"config.json is missing {exc.args[0]!r}") from exc
    kv_heads = int(cfg.get("num_key_value_heads", heads))
    head_dim = int(cfg.get("head_dim", h // heads))
    return h, layers, ff, heads, kv_heads, head_dim, vocab


def param_counts(cfg: dict[str, Any]) -> tuple[int, int, int]:
    """Return (embedding params incl. untied lm_head, non-embedding block params, LoRA params per unit rank)."""
    h, layers, ff, heads, kv_heads, head_dim, vocab = _dims(cfg)
    q_out, kv_out = heads * head_dim, kv_heads * head_dim
    attn = h * q_out + 2 * h * kv_out + q_out * h
    mlp = 3 * h * ff
    block = layers * (attn + mlp)
    tied = bool(cfg.get("tie_word_embeddings", True))
    embed = vocab * h * (1 if tied else 2)
    # LoRA params per unit rank: (in + out) summed over the 7 linears of every block
    per_rank = layers * ((h + q_out) + 2 * (h + kv_out) + (q_out + h) + 3 * (h + ff))
    return embed, block, per_rank


def estimate(cfg: dict[str, Any], method: str, r: int, seq: int, batch: int = 1) -> MemoryBreakdown:
    """Estimate peak training VRAM from a HF `config.json` dict (batch 1 and gradient checkpointing assumed)."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    if r < 1 or seq < 1 or batch < 1:
        raise ValueError("r, seq and batch must be >= 1")
    h, layers, _ff, _heads, _kv, _hd, vocab = _dims(cfg)
    embed, block, per_rank = param_counts(cfg)
    block_bytes = BF16_BYTES if method == "lora_bf16" else NF4_BYTES_PER_PARAM
    lora = per_rank * r
    tokens = seq * batch
    return MemoryBreakdown(
        weights_gb=(embed * BF16_BYTES + block * block_bytes) / GB,
        lora_gb=lora * LORA_BYTES_PER_PARAM / GB,
        logits_gb=tokens * vocab * LOGIT_BYTES_PER_TOKEN_VOCAB / GB,
        activations_gb=tokens * h * BF16_BYTES * layers * 2 / GB,
        overhead_gb=CUDA_OVERHEAD_GB,
        lora_params=lora,
        base_params=embed + block,
    )
