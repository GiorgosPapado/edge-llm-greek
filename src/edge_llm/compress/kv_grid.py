"""KV cache type x context grid (phase C5): plan, llama.cpp log parser, resume cache, tables. Pure: no subprocess,
GPU, network or model (the driver is tools/kv_grid.py).

What the grid measures, on the desktop only: perplexity of the held-out text and task-eval scores of a GGUF with the
KV cache stored as f16, q8_0 or q4_0 (K and V the same type), at several context lengths. Flash attention is ON for
every cell: a quantised V cache is invalid without it, and mixing flash-on and flash-off rows would make the
comparison unfair.

Facts recorded from llama.cpp b13024 source (src/llama-kv-cache.cpp, src/llama-context.cpp), not guessed:
- `llama_kv_cache: <BUFFER> KV buffer size = <MiB> MiB` is printed once per backend buffer;
- `llama_kv_cache: size = <MiB> MiB (<cells> cells, <layers> layers, <n>/<m> seqs), K (<type>): <MiB> MiB,
  V (<type>): <MiB> MiB` follows it (sliding-window models print two caches, so totals are sums);
- `llama_context: flash_attn = <enabled|disabled|auto>` echoes the flash-attention setting.
llama-perplexity sizes the cache as n_seq x ctx (batch 2048 -> 4 sequences at ctx 512), so its cell count differs
from the single-slot server's: compare KV buffers per cell, or compare the same tool.

Rows are DESKTOP ONLY: the KV types llama.cpp offers are not necessarily the ones the app's llamadart exposes
(open question Q5 of the parent plan).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from edge_llm.compress.ppl import PerplexityRun, ram_estimate_gb

CACHE_VERSION = 1  # bump when the record layout, the key payload or the evaluation logic changes
CODE_PATHS = ("tools", "src", "data/registry", "pyproject.toml")  # a change here makes the code "dirty"
KV_BITS = {"f16": 16.0, "q8_0": 8.5, "q4_0": 4.5}  # bits per element (q8_0: 34 B per 32, q4_0: 18 B per 32)
QUANTISED_V = ("q8_0", "q4_0")
TASK_CTX = 4096
DESKTOP_ONLY = "desktop only: llamadart KV-type support unknown (Q5 of the parent plan)"
MIB = 1024 * 1024

KV_BUFFER_RE = re.compile(r"(\S+) KV buffer size =\s*(\d+(?:\.\d+)?) MiB")
KV_CACHE_RE = re.compile(
    r"\bsize =\s*(\d+(?:\.\d+)?) MiB \(\s*(\d+) cells,\s*(\d+) layers,[^)]*\),\s*"
    r"K \((\w+)\):\s*(\d+(?:\.\d+)?) MiB,\s*V \((\w+)\):\s*(\d+(?:\.\d+)?) MiB"
)
FLASH_RE = re.compile(r"flash_attn\s*=\s*(\w+)")


class KvGridError(ValueError):
    """A grid cell is invalid, or a llama.cpp log does not show what the cell asked for."""


# ----------------------------------------------------------------------------- plan


@dataclass(frozen=True)
class Cell:
    """One run of the grid: `kind` is "ppl" or "task"; flash attention is always on."""

    kind: str
    model_id: str
    artefact: str
    kv_type: str
    ctx: int
    flash_attn: bool = True

    @property
    def cell_id(self) -> str:
        return f"{self.model_id}|{self.artefact}|{self.kind}|ctx{self.ctx}|kv-{self.kv_type}"


def validate_cell(cell: Cell, allowed_types: tuple[str, ...] = tuple(KV_BITS)) -> None:
    """KvGridError for an unknown KV type, a bad ctx kind, or a quantised V cache without flash attention."""
    if cell.kind not in ("ppl", "task"):
        raise KvGridError(f"unknown cell kind {cell.kind!r}")
    if cell.kv_type not in allowed_types or cell.kv_type not in KV_BITS:
        raise KvGridError(f"unsupported KV type {cell.kv_type!r}: expected one of {sorted(allowed_types)}")
    if cell.ctx <= 0:
        raise KvGridError(f"ctx must be positive, got {cell.ctx}")
    if cell.kv_type in QUANTISED_V and not cell.flash_attn:
        raise KvGridError(f"{cell.kv_type} V cache needs flash attention: the row would be invalid")
    if not cell.flash_attn:
        raise KvGridError("flash attention must be on for every row of the grid (fair comparison)")


def plan_cells(
    model_id: str, artefacts: list[str], kv_types: list[str], ctxs: list[int], task: bool = True,
    task_ctx: int = TASK_CTX,
) -> list[Cell]:  # fmt: skip
    """Perplexity cells = artefact x kv_type x ctx; task cells = artefact x kv_type at `task_ctx` only (the plan's
    task eval is at ctx 4096). Every cell is validated; duplicates are an error."""
    cells = [Cell("ppl", model_id, a, k, c) for a in artefacts for k in kv_types for c in ctxs]
    if task:
        cells += [Cell("task", model_id, a, k, task_ctx) for a in artefacts for k in kv_types]
    for cell in cells:
        validate_cell(cell)
    if len({c.cell_id for c in cells}) != len(cells):
        raise KvGridError("duplicate cells in the plan (repeated artefact, KV type or ctx)")
    return cells


def chunks_for_ctx(token_budget: int, ctx: int) -> int:
    """Windows of `ctx` tokens covering about the same leading text at every ctx (`token_budget` tokens)."""
    if token_budget <= 0 or ctx <= 0:
        raise KvGridError("token budget and ctx must be positive")
    return max(1, token_budget // ctx)


def perplexity_cmd(
    exe: str, model: Path, text: Path, cell: Cell, ngl: int, device: str | None, chunks: int
) -> list[str]:  # fmt: skip
    """llama-perplexity command of a ppl cell: explicit device, flash attention on, K and V cache type set."""
    validate_cell(cell)
    return [
        exe, "-m", str(model), "-f", str(text), "-c", str(cell.ctx), "-ngl", str(ngl),
        "--device", device if device else "none", "-fa", "on", "-ctk", cell.kv_type, "-ctv", cell.kv_type,
        "--chunks", str(chunks), "-lv", "4",  # b13024 prints the KV buffer lines only at verbosity >= 4
    ]  # fmt: skip


def server_extra_args(cell: Cell) -> list[str]:
    """Extra `llama-server` arguments of a task cell (appended to the C4a command line)."""
    validate_cell(cell)
    return ["-fa", "on", "-ctk", cell.kv_type, "-ctv", cell.kv_type, "-lv", "4"]


# ----------------------------------------------------------------------------- log parser


@dataclass(frozen=True)
class KvCacheLine:
    size_mib: float
    cells: int
    layers: int
    k_type: str
    k_mib: float
    v_type: str
    v_mib: float


@dataclass(frozen=True)
class KvLog:
    """What a llama.cpp log says about the KV cache. Totals are sums over buffers / caches."""

    buffers: tuple[tuple[str, float], ...]  # (backend buffer name, MiB)
    caches: tuple[KvCacheLine, ...]
    flash_attn: str | None  # "enabled" | "disabled" | "auto" | None when not logged

    @property
    def buffer_mib(self) -> float:
        return round(sum(m for _, m in self.buffers), 2)

    @property
    def cells(self) -> int:
        return max((c.cells for c in self.caches), default=0)

    @property
    def types(self) -> tuple[set[str], set[str]]:
        return {c.k_type for c in self.caches}, {c.v_type for c in self.caches}

    def as_dict(self) -> dict[str, Any]:
        return {
            "buffer_mib": self.buffer_mib,
            "buffers": [{"name": n, "mib": m} for n, m in self.buffers],
            "cells": self.cells,
            "k_types": sorted(self.types[0]),
            "v_types": sorted(self.types[1]),
            "k_mib": round(sum(c.k_mib for c in self.caches), 2),
            "v_mib": round(sum(c.v_mib for c in self.caches), 2),
            "flash_attn_logged": self.flash_attn,
        }


def parse_kv_log(text: str) -> KvLog:
    """Parse the KV lines of a llama.cpp log (stdout + stderr joined, any order, timestamps allowed).
    KvGridError when no KV buffer line is present (wrong log, or logging disabled)."""
    buffers = tuple((m.group(1), float(m.group(2))) for m in KV_BUFFER_RE.finditer(text))
    if not buffers:
        raise KvGridError("no 'KV buffer size = N MiB' line in the log (not a llama.cpp load log, or logs disabled)")
    caches = tuple(
        KvCacheLine(float(m[1]), int(m[2]), int(m[3]), m[4], float(m[5]), m[6], float(m[7]))
        for m in KV_CACHE_RE.finditer(text)
    )
    fa = FLASH_RE.search(text)
    return KvLog(buffers, caches, fa.group(1) if fa else None)


def verify_log_matches(log: KvLog, cell: Cell) -> None:
    """KvGridError when the log shows another K/V type than the cell asked for (a flag silently ignored would
    otherwise label an f16 result as q4_0), flash attention not enabled, or buffers that disagree with the sizes."""
    if not log.caches:
        raise KvGridError("log has KV buffers but no 'size = ... K (type) ... V (type)' line: cannot verify the type")
    k, v = log.types
    if k != {cell.kv_type} or v != {cell.kv_type}:
        raise KvGridError(f"asked for K/V {cell.kv_type}, the log shows K {sorted(k)} V {sorted(v)}")
    if log.flash_attn is not None and log.flash_attn != "enabled":
        raise KvGridError(f"flash attention is {log.flash_attn!r} in the log, the grid needs 'enabled'")
    total = sum(c.size_mib for c in log.caches)
    if abs(total - log.buffer_mib) > 0.02 * max(total, 1.0):
        raise KvGridError(f"KV buffer total {log.buffer_mib} MiB disagrees with cache sizes {total:.2f} MiB")


def kv_estimate_mib(n_layers: int, n_kv_heads: int, head_dim: int, cells: int, kv_type: str) -> float:
    """KV cache MiB by the formula of predictor.select.estimate_ram_gb: 2 x layers x kv_heads x head_dim x cells x
    bits / 8. An estimate; the log value is the measurement."""
    return 2 * n_layers * n_kv_heads * head_dim * cells * KV_BITS[kv_type] / 8 / MIB


def ram_estimate_with_kv(name: str, file_bytes: int, geom: dict[str, int], ctx: int, kv_type: str) -> float:
    """`ppl.ram_estimate_gb` with the KV bits of `kv_type` (weights + KV + 0.5 GB; an estimate)."""
    return ram_estimate_gb(name, file_bytes, ctx=ctx, kv_bits=KV_BITS[kv_type], **geom)


# ----------------------------------------------------------------------------- resume cache


def ppl_fields() -> list[str]:
    from dataclasses import fields

    return sorted(f.name for f in fields(PerplexityRun))


def code_version(repo: Path) -> str:
    """Short git sha of HEAD plus `-dirty` when CODE_PATHS have uncommitted changes (results/ and docs/ do not
    count); "unknown" without git."""

    def git(*a: str) -> str:
        return subprocess.run(
            ["git", *a], cwd=repo, capture_output=True, text=True, timeout=10, check=True
        ).stdout.strip()  # noqa: S603, S607

    try:
        sha, dirty = git("rev-parse", "--short", "HEAD"), git("status", "--porcelain", "--", *CODE_PATHS)
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return sha + ("-dirty" if dirty else "")


def cell_key(cell: Cell, artefact_sha256: str, provenance: dict[str, Any], extra: dict[str, Any]) -> str:
    """Fingerprint of everything a cell's result depends on: artefact hash, ctx, K/V types, flash attention, the
    provenance (llama.cpp commit, binary SHA-256, code version incl. dirty flag, device, ngl) and `extra` (held-out
    text hash and chunk budget for ppl; eval snapshot and prompt-set hash for task)."""
    payload = {
        "cell": cell.cell_id, "ctx": cell.ctx, "k": cell.kv_type, "v": cell.kv_type, "flash_attn": cell.flash_attn,
        "sha256": artefact_sha256, "cache_version": CACHE_VERSION, "ppl_fields": ppl_fields(),
        "provenance": provenance, "extra": extra,
    }  # fmt: skip
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def empty_cache() -> dict[str, Any]:
    return {"version": CACHE_VERSION, "ppl_fields": ppl_fields(), "entries": {}}


def load_cache(path: Path) -> dict[str, Any]:
    """Recorded results; empty when absent, unreadable, of another version or layout. Malformed entries are dropped
    (and so recomputed)."""
    if not path.is_file():
        return empty_cache()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        print(f"ignoring unreadable result record {path}")
        return empty_cache()
    ok = (
        isinstance(data, dict) and data.get("version") == CACHE_VERSION and data.get("ppl_fields") == ppl_fields()
        and isinstance(data.get("entries"), dict)
    )  # fmt: skip
    if not ok:
        print(f"ignoring result record {path}: another version or layout")
        return empty_cache()
    entries = {k: e for k, e in data["entries"].items() if isinstance(e, dict) and "key" in e}
    return {"version": CACHE_VERSION, "ppl_fields": data["ppl_fields"], "entries": entries}


def save_cache(path: Path, cache: dict[str, Any]) -> None:
    """Atomic write (per-process temp file + replace): an interrupt never leaves a half-written record."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(cache, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def cached_value(cache: dict[str, Any], entry_id: str, key: str) -> dict[str, Any] | None:
    """The recorded value of `entry_id` when its key still matches, else None."""
    e = cache["entries"].get(entry_id)
    if not isinstance(e, dict) or e.get("key") != key or not isinstance(e.get("value"), dict):
        return None
    return e["value"]


def record_value(path: Path, cache: dict[str, Any], entry_id: str, key: str, value: dict[str, Any]) -> None:
    cache["entries"][entry_id] = {"key": key, "value": value}
    save_cache(path, cache)


def ppl_from_record(value: dict[str, Any] | None) -> PerplexityRun | None:
    """PerplexityRun of a recorded dict; None (recompute) when absent, other fields or wrong types."""
    if value is None:
        return None
    try:
        run = PerplexityRun(**value["ppl_run"])
    except (KeyError, TypeError, ValueError):
        return None
    nums = (run.ppl, run.ppl_stderr, run.n_chunks, run.ctx)
    if not all(isinstance(v, int | float) and not isinstance(v, bool) for v in nums) or run.n_chunks <= 0:
        return None
    return run


# ----------------------------------------------------------------------------- tables


def _delta_pct(v: float, ref: float | None) -> str:
    return "-" if ref is None or ref <= 0 else f"{(v / ref - 1) * 100:+.2f}%"


def ppl_table_md(rows: list[dict[str, Any]]) -> str:
    """One table of perplexity cells. `delta vs f16` is against the f16 row of the same model/artefact/ctx; a delta
    smaller than the stderr is noise."""
    f16 = {(r["model_id"], r["artefact"], r["ctx"]): r["ppl"] for r in rows if r["kv_type"] == "f16"}
    head = [
        "| model | artefact | KV | ctx | PPL +/- stderr | delta vs f16 | scored tokens | KV buffer MiB (log) | cells "
        "| KV est MiB (same cells) | RAM est GB (ctx) | flash-attn |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    lines = [
        f"| {r['model_id']} | {r['artefact']} | {r['kv_type']} | {r['ctx']} | {r['ppl']:.4f} +/- "
        f"{r['ppl_stderr']:.4f} | {_delta_pct(r['ppl'], f16.get((r['model_id'], r['artefact'], r['ctx'])))} | "
        f"{r['scored_tokens']} | {r['kv']['buffer_mib']:.2f} | {r['kv']['cells']} | {r['kv_estimate_mib']:.2f} | "
        f"{r['ram_estimate_gb']:.2f} | {r['flash_attn']} |"
        for r in rows
    ]
    return "\n".join(head + lines)


def _fmt(v: float | None) -> str:
    return "-" if v is None else f"{v:.3f}"


def task_table_md(rows: list[dict[str, Any]]) -> str:
    """One table of task cells (dev split, ctx 4096). Deltas are against the f16 row of the same artefact: mean
    difference with a 95% bootstrap interval; a direction is only claimed when the interval excludes 0."""
    head = [
        "| model | artefact | KV | n jobs | false refusal | key-fact coverage | Greek ratio | floor | "
        "d false-refusal vs f16 [CI] | d key-fact vs f16 [CI] | KV buffer MiB (log) | flash-attn |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    lines = []
    for r in rows:
        s = r["summary"]["answerable"]

        def ci(name: str, r: dict[str, Any] = r) -> str:
            c = r.get("contrast_vs_f16", {}).get(name)
            if not c or c.get("mean_diff") is None:
                return "-" if r["kv_type"] != "f16" else "reference"
            return f"{c['mean_diff']:+.3f} [{c['lower']:+.3f}, {c['upper']:+.3f}]"

        lines.append(
            f"| {r['model_id']} | {r['artefact']} | {r['kv_type']} | {r['n_jobs']} | {_fmt(s['false_refusal'])} | "
            f"{_fmt(s['key_fact_coverage'])} | {_fmt(s['greek_ratio'])} | "
            f"{'pass' if r['floor']['passed'] else 'FAIL'} | {ci('false_refusal')} | {ci('key_fact_coverage')} | "
            f"{r['kv']['buffer_mib']:.2f} | {r['flash_attn']} |"
        )
    return "\n".join(head + lines)


def grid_caveats() -> list[str]:
    """Caveats that go into every results file of this phase."""
    return [
        f"Every row is {DESKTOP_ONLY}. The KV types are llama.cpp's; whether the app's runtime offers them is not "
        "established, so no row is evidence about the phone.",
        "Flash attention is ON for every row (a quantised V cache is invalid without it); the f16 baseline also runs "
        "with it, so these f16 numbers need not equal the flash-off perplexity of the ladder tables.",
        "K and V use the same cache type in every row; mixed K/V types are not explored.",
        "KV buffer sizes are parsed from the llama.cpp load log (a desktop measurement). llama-perplexity allocates "
        "n_seq x ctx cells (4 sequences at ctx 512, batch 2048), the task server one sequence of 4096 cells, so "
        "compare buffers per cell or within one tool; the estimate column uses the same cell count as the log.",
        "Perplexity covers the leading slice of ONE Wikipedia shard; windows are sized to cover about the same text "
        "at every ctx, so longer ctx rows have fewer windows and a larger stderr. PPL deltas smaller than the stderr "
        "are noise.",
        "Task rows: dev split of the INVENTED set only, greedy decoding, key-fact coverage is lexical presence, not "
        "correctness; dev numbers are optimistic. Single run per cell; the intervals are paired clustered "
        "bootstraps against the f16 row, point estimates are otherwise not significance claims.",
    ]
