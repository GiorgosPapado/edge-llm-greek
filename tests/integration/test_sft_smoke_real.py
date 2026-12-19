"""Opt-in (markers `model` and `gpu`): a ~6-step LoRA smoke run on Qwen3-0.6B (runs/models/qwen3-0.6b) on the GPU.

Proves the loop, the answer-only masking and the VRAM measurement work; the loss it records is NOT a result. Skips
with the reason when the weights, CUDA or the packages are missing. Writes under runs/sft_smoke_test/ only.
Run: pytest -m "model and gpu" tests/integration/test_sft_smoke_real.py
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "runs/models/qwen3-0.6b"
pytestmark = [pytest.mark.model, pytest.mark.gpu]


def _skip_reason() -> str | None:
    if not (MODEL_DIR / "model.safetensors").exists():
        return f"weights missing: {MODEL_DIR}"
    missing = [m for m in ("torch", "transformers", "peft") if importlib.util.find_spec(m) is None]
    if missing:
        return f"python packages missing: {missing}"
    import torch

    return None if torch.cuda.is_available() else "CUDA is not available to torch"


def test_smoke_run_writes_report_and_measures_vram() -> None:
    reason = _skip_reason()
    if reason:
        pytest.skip(reason)
    from edge_llm.compress.registry import load_compression_registry
    from edge_llm.train import sft, sft_run
    from edge_llm.train.config import TrainConfig

    entry = next(m for m in load_compression_registry(ROOT / "data/registry/compression.yaml").base_models
                 if m.id == "qwen3-0.6b")  # fmt: skip
    cfg = TrainConfig(model_id=entry.id, revision=entry.revision, epochs=1, grad_accum=2, device="cuda:0")
    mc = json.loads((MODEL_DIR / "config.json").read_text(encoding="utf-8"))
    out = ROOT / "runs/sft_smoke_test"
    try:
        res = sft_run.run_training(
            cfg, ROOT / "data/train/synthetic_sft.v0.jsonl", out, str(MODEL_DIR), mc, max_steps=3
        )
    except sft.SftTrainError as exc:
        if "free VRAM" in str(exc):  # another process holds the card: the guard working, not a failure
            pytest.skip(str(exc))
        raise
    assert res["smoke"] and res["loop"]["optimizer_steps"] == 3
    assert res["vram"]["peak_allocated_gb"] > 0.5 and "vram_oversubscribed" in res["vram"]
    assert res["tokenization"]["tokenisation_mismatches"] == 0 and res["loop"]["step0_val"]["per_kind"]
    assert res["vram"]["free_before_model_load_gb"] > 0 and res["vram"]["total_device_gb"] > 0
    assert json.loads((out / sft.run_id(cfg) / "adapter" / "adapter_meta.json").read_text(encoding="utf-8"))[
        "unreviewed"
    ] in (True, False)
    report = json.loads((out / sft.run_id(cfg) / "run.json").read_text(encoding="utf-8"))
    assert report["label"] == "desktop proxy, not a phone measurement"
    assert report["metadata"]["model_revision"] == entry.revision
