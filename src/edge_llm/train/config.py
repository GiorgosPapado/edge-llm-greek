"""SFT training configuration (pure pydantic: no torch, no I/O, nothing loads at import time).

`model_id` is a registry id (data/registry/compression.yaml) and `revision` the pinned 40-hex commit. The number of
hyper-parameter configs tried per model is capped at MAX_CONFIGS_PER_MODEL so the dev set is not tuned to death.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

SHA_RE = re.compile(r"[0-9a-f]{40}")  # used with fullmatch
MAX_EPOCHS = 3
MAX_CONFIGS_PER_MODEL = 3
DEVICE_RE = re.compile(r"cpu|cuda(:\d+)?")
Method = Literal["lora_bf16", "qlora_nf4"]


class TrainConfig(BaseModel):
    """One LoRA/QLoRA SFT run. Frozen so its hash is stable."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_id: str
    revision: str
    method: Method = "lora_bf16"
    r: int = Field(16, ge=1)
    alpha: int = Field(32, ge=1)
    lr: float = Field(2e-4, gt=0)
    epochs: int = Field(3, ge=1, le=MAX_EPOCHS)
    max_seq: int = Field(2048, ge=16)
    batch_size: int = Field(1, ge=1)
    grad_accum: int = Field(16, ge=1)
    seed: int = 0
    device: str = "cuda:0"
    early_stop_patience: int = Field(1, ge=1)

    @field_validator("revision")
    @classmethod
    def _pinned(cls, v: str) -> str:
        if not SHA_RE.fullmatch(v):
            raise ValueError(f"revision must be a 40-hex commit SHA (unpinned values are refused), got {v!r}")
        return v

    @field_validator("device")
    @classmethod
    def _device(cls, v: str) -> str:
        if not DEVICE_RE.fullmatch(v):
            raise ValueError(f"device must be 'cpu', 'cuda' or 'cuda:<n>', got {v!r}")
        return v


def check_config_budget(configs: Iterable[TrainConfig]) -> None:
    """Reject more than MAX_CONFIGS_PER_MODEL distinct configs for any one model."""
    distinct = {c.model_dump_json() for c in configs}
    per_model: Counter[str] = Counter()
    for blob in distinct:
        per_model[TrainConfig.model_validate_json(blob).model_id] += 1
    for model_id, n in sorted(per_model.items()):
        if n > MAX_CONFIGS_PER_MODEL:
            raise ValueError(f"{n} hyper-configs for {model_id!r}; at most {MAX_CONFIGS_PER_MODEL} are allowed")
