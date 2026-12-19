"""Schema and loader for data/registry/compression.yaml. Pure: reads one YAML file, nothing else.

A base model without a full 40-hex `revision` is rejected (never silently floated to `main`).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, field_validator, model_validator

SHA_RE = re.compile(r"[0-9a-f]{40}")  # used with fullmatch: `$` would accept a trailing newline
TAG_RE = re.compile(r"b\d+")
# llama.cpp quant names ordered high to low bits; imatrix_from must be at or below IMATRIX_MAX.
QUANT_ORDER = ("Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q3_K_M", "Q2_K")
IMATRIX_MAX = "Q4_K_M"
LadderName = Literal["full", "lite", "reference"]


class BaseModelEntry(BaseModel):
    """One HF safetensors source model at a pinned commit."""

    model_config = ConfigDict(extra="forbid")

    id: str
    hf_repo: str
    revision: str
    params_b: float  # effective/nominal parameter count in billions (Gemma E2B: effective, not total)
    params_total_b: float | None = None  # total parameters from safetensors metadata, when read; None = not verified
    params_note: str | None = None
    licence_register_id: str
    ladder: LadderName

    @field_validator("revision")
    @classmethod
    def _pinned(cls, v: str) -> str:
        if not SHA_RE.fullmatch(v):
            raise ValueError(f"revision must be a 40-hex commit SHA (unpinned or TODO values are refused), got {v!r}")
        return v

    @field_validator("hf_repo")
    @classmethod
    def _repo(cls, v: str) -> str:
        if v.count("/") != 1 or any(c.isspace() for c in v):
            raise ValueError(f"hf_repo must look like org/name, got {v!r}")
        return v


class Ladder(BaseModel):
    """Quant types to build for a class of models."""

    model_config = ConfigDict(extra="forbid")

    quants: list[str]
    imatrix_from: str | None = None

    @model_validator(mode="after")
    def _imatrix_in_quants(self) -> Ladder:
        if self.imatrix_from is not None and self.imatrix_from not in self.quants:
            raise ValueError(f"imatrix_from {self.imatrix_from!r} is not in quants {self.quants}")
        if self.imatrix_from is not None:
            if self.imatrix_from not in QUANT_ORDER:
                raise ValueError(f"imatrix_from {self.imatrix_from!r} is not a known quant {QUANT_ORDER}")
            if QUANT_ORDER.index(self.imatrix_from) < QUANT_ORDER.index(IMATRIX_MAX):
                raise ValueError(f"imatrix_from {self.imatrix_from!r} is above {IMATRIX_MAX}: use it or lower")
        return self


class ImatrixVariant(BaseModel):
    """An importance-matrix variant; `source` is None for the no-imatrix baseline."""

    model_config = ConfigDict(extra="forbid")

    id: str
    source: str | None = None


class KvGrid(BaseModel):
    """KV cache type x context length grid."""

    model_config = ConfigDict(extra="forbid")

    kv_types: list[str]
    ctx: list[int]
    # llama.cpp needs flash attention for a quantised V cache; without it these rows are invalid, not slow.
    quantised_v_needs_flash_attn: list[str] = []
    note: str = ""

    @model_validator(mode="after")
    def _quantised_types_flagged(self) -> KvGrid:
        missing = sorted(t for t in self.kv_types if t != "f16" and t not in self.quantised_v_needs_flash_attn)
        if missing:
            raise ValueError(f"quantised kv types must be listed in quantised_v_needs_flash_attn: {missing}")
        return self


class LlamaCppRelease(BaseModel):
    """One pinned llama.cpp release used for every tool."""

    model_config = ConfigDict(extra="forbid")

    tag: str
    cpu_asset: str
    cuda_asset: str
    cuda_runtime_asset: str | None = None
    linux_build: str | None = None  # WSL2 fallback: source build, no prebuilt Linux CUDA binary
    gemma4_conversion: str | None = None
    asset_sha256: str | None = None  # "record at C2 download" until then
    tag_commit: str | None = None

    @field_validator("tag")
    @classmethod
    def _tag(cls, v: str) -> str:
        if not TAG_RE.fullmatch(v):
            raise ValueError(f"llama.cpp tag must look like b1234, got {v!r}")
        return v


class CompressionRegistry(BaseModel):
    """The whole file."""

    model_config = ConfigDict(extra="forbid")

    resolved_on: str
    base_models: list[BaseModelEntry]
    ladders: dict[LadderName, Ladder]
    imatrix_variants: list[ImatrixVariant]
    kv_grid: KvGrid
    llamacpp: LlamaCppRelease

    @model_validator(mode="after")
    def _consistent(self) -> CompressionRegistry:
        ids = [m.id for m in self.base_models]
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        if dupes:
            raise ValueError(f"duplicate base model ids: {dupes}")
        missing = sorted({m.ladder for m in self.base_models} - set(self.ladders))
        if missing:
            raise ValueError(f"ladders not defined: {missing}")
        self._check_imatrix_variants()
        return self

    def _check_imatrix_variants(self) -> None:
        """Variants must be unique, include a no-imatrix baseline, and exist iff some ladder uses an imatrix."""
        vids = [v.id for v in self.imatrix_variants]
        if len(vids) != len(set(vids)):
            raise ValueError(f"duplicate imatrix variant ids: {vids}")
        has_baseline = any(v.source is None for v in self.imatrix_variants)
        has_imatrix = any(v.source is not None for v in self.imatrix_variants)
        ladders_use = any(lad.imatrix_from is not None for lad in self.ladders.values())
        if not has_baseline:
            raise ValueError("imatrix_variants needs a baseline with source null")
        if has_imatrix and not ladders_use:
            raise ValueError("an imatrix variant is defined but no ladder sets imatrix_from")
        if ladders_use and not has_imatrix:
            raise ValueError("a ladder sets imatrix_from but no imatrix variant has a source")


def load_compression_registry(path: Path) -> CompressionRegistry:
    """Load and validate the registry; raises pydantic.ValidationError on any unpinned or malformed entry."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return CompressionRegistry(**data)
