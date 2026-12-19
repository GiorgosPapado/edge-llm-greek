"""SFT export (phase A4): merge a LoRA adapter into the pinned bf16 base, then GGUF + quantise + verify + register.

Everything here is pure or lazy: torch / peft / transformers are imported inside `merge_adapter` only, nothing runs at
import time, and every external tool call goes through the injected `Runner` (always with a timeout). The pipeline
driver is `tools/sft_export.py`; it reuses `compress.llamacpp_tools` (commands, runner) and the ladder `Manifest`.

Outputs live under `runs/sft_export/<run_id>/` (git-ignored). Nothing here marks a licence row verified.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import yaml

from edge_llm.compress.ladder import (
    BF16,
    NO_IMATRIX,
    TOKENIZER_FILES,
    FileHash,
    LadderError,
    PlannedArtefact,
    artefact_name,
    sha256_file,
)
from edge_llm.compress.registry import BaseModelEntry

EXPORT_DIRNAME = "sft_export"
GGUF_QUANTS = ("Q8_0", "Q4_K_M")
IMATRIX_ID = "greek"
IMATRIX_CORPUS_ROW = "corpus-greek-wikipedia-elwiki-20231101"
BASE_LICENCE_ROW = "qwen3-0.6b-1.7b-4b"
SFT_CORPUS_ROW = "corpus-invented-sft-v0"
INVENTED_LABEL = "INVENTED corpus: pipeline validity, not agronomic quality"
PROBES: dict[str, tuple[str, ...]] = {
    "el": ("Πότε πρέπει να κλαδεύω την ελιά;", "Η ελιά χρειάζεται νερό το καλοκαίρι."),
    "en": ("When should I prune the olive tree?", "Olive trees need water in summer."),
    "greeklish": ("Pote prepei na kladevo tin elia?", "H elia xreiazetai nero to kalokairi."),
}


class ExportError(RuntimeError):
    """The export must not proceed (revision mismatch, missing adapter, tokenizer drift, bad path)."""


# ---------------------------------------------------------------- guards


def read_adapter_meta(adapter_dir: Path) -> dict[str, Any]:
    """`adapter_meta.json` written by the trainer; ExportError when the adapter or its meta is missing."""
    meta = Path(adapter_dir) / "adapter_meta.json"
    if not (Path(adapter_dir) / "adapter_config.json").is_file() or not meta.is_file():
        raise ExportError(f"{adapter_dir}: needs adapter_config.json and adapter_meta.json (an A3b adapter dir)")
    data = json.loads(meta.read_text(encoding="utf-8"))
    for key in ("run_id", "base_model", "base_revision", "dataset_sha256", "unreviewed"):
        if key not in data:
            raise ExportError(f"adapter_meta.json lacks {key!r}")
    return data


def check_base_revision(meta: dict[str, Any], base: BaseModelEntry) -> None:
    """Refuse unless the adapter was trained on exactly the registry's pinned base model and revision."""
    if meta["base_model"] != base.id:
        raise ExportError(f"adapter base_model {meta['base_model']!r} is not the registry model {base.id!r}")
    if meta["base_revision"] != base.revision:
        raise ExportError(
            f"adapter base revision {meta['base_revision']} differs from the registry's pinned {base.revision}: "
            "refusing to merge"
        )


def check_under(path: Path, root: Path) -> Path:
    """Resolve `path` and require it inside `root` (outputs go under runs/ only)."""
    p, r = Path(path).resolve(), Path(root).resolve()
    if p != r and r not in p.parents:
        raise ExportError(f"{p} is outside {r}: exports are written under runs/ only")
    return p


def adapter_dir_sha256(adapter_dir: Path) -> tuple[str, dict[str, str]]:
    """(digest over the sorted `name NUL file-sha256` lines of the adapter dir's files, per-file hashes)."""
    files = {p.name: sha256_file(p) for p in sorted(Path(adapter_dir).iterdir()) if p.is_file()}
    h = hashlib.sha256()
    for name, digest in files.items():
        h.update(f"{name}\0{digest}\n".encode())
    return h.hexdigest(), files


def export_label(model_id: str, run_id: str) -> str:
    """`qwen3-1.7b+sft-1c146b00`: the run id ends in the 8-hex config hash. This is the Manifest model_id, so the
    task_eval rung label becomes `qwen3-1.7b+sft-1c146b00/Q8_0`."""
    return f"{model_id}+sft-{run_id.rsplit('-', 1)[-1]}"


# ---------------------------------------------------------------- plan and commands


def plan_export(label: str) -> tuple[PlannedArtefact, ...]:
    """BF16 reference, Q8_0, Q4_K_M and Q4_K_M with the imatrix recomputed on the merged model, in this order."""
    arts = [PlannedArtefact(BF16, NO_IMATRIX, artefact_name(label, BF16))]
    arts += [PlannedArtefact(q, NO_IMATRIX, artefact_name(label, q)) for q in GGUF_QUANTS]
    arts.append(PlannedArtefact("Q4_K_M", IMATRIX_ID, artefact_name(label, "Q4_K_M", IMATRIX_ID)))
    return tuple(arts)


def imatrix_command(exe: Path, model: Path, text: Path, out: Path, threads: int, ctx: int = 512,
                    chunks: int | None = None) -> list[str]:  # fmt: skip
    """llama-imatrix on the CPU: `-ngl 0` and an explicit `-t threads`."""
    from edge_llm.compress import llamacpp_tools as lt

    return [*lt.imatrix_cmd(exe, model, text, out, ctx=ctx, ngl=0, chunks=chunks), "-t", str(threads)]


def quantize_command(
    exe: Path, src: Path, dst: Path, quant: str, threads: int, imatrix: Path | None = None
) -> list[str]:
    """llama-quantize with the thread count as the trailing positional argument."""
    from edge_llm.compress import llamacpp_tools as lt

    return lt.quantize_cmd(exe, src, dst, quant, imatrix=imatrix, threads=threads)


def load_check_command(exe: Path, model: Path, prompt: str, threads: int) -> list[str]:
    """The ladder's llama-completion load check, forced onto the CPU (`-ngl 0 --device none`) with `-t threads`."""
    from edge_llm.compress import llamacpp_tools as lt

    return [*lt.load_check_cmd(exe, model, prompt, ngl=0), "--device", "none", "-t", str(threads)]


# ---------------------------------------------------------------- merge (lazy torch)


def merge_adapter(base_dir: Path, adapter_dir: Path, merged_dir: Path, revision: str, threads: int) -> dict[str, Any]:
    """Load the bf16 base on the CPU, apply the adapter with peft `merge_and_unload`, save the merged checkpoint.

    `revision` is passed to `from_pretrained` (a local snapshot ignores it; a repo id would be pinned by it).
    Returns {"dtype", "n_params"} of the merged model.
    """
    import peft
    import torch
    from transformers import AutoModelForCausalLM

    torch.set_num_threads(threads)
    model = AutoModelForCausalLM.from_pretrained(str(base_dir), revision=revision, dtype=torch.bfloat16)
    model = peft.PeftModel.from_pretrained(model, str(adapter_dir)).merge_and_unload()
    dtypes = sorted({str(p.dtype) for p in model.parameters()})
    merged_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(merged_dir), safe_serialization=True)
    return {"dtypes": dtypes, "n_params": sum(p.numel() for p in model.parameters())}


def copy_base_tokenizer(base_dir: Path, merged_dir: Path) -> dict[str, str]:
    """Copy the tokenizer files of the pinned base into the merged dir; returns name -> SHA-256 (verified equal)."""
    out: dict[str, str] = {}
    for name in TOKENIZER_FILES:
        src = Path(base_dir) / name
        if src.is_file():
            shutil.copyfile(src, Path(merged_dir) / name)
            out[name] = sha256_file(src)
            if sha256_file(Path(merged_dir) / name) != out[name]:
                raise ExportError(f"{name}: copy differs from the base file")
    if not out:
        raise ExportError(f"no tokenizer files found in {base_dir}")
    return out


def merged_file_hashes(merged_dir: Path) -> list[FileHash]:
    """SHA-256 and size of the merged safetensors, config.json and tokenizer files (what the converter reads)."""
    d = Path(merged_dir)
    paths = sorted(d.glob("*.safetensors")) + [d / n for n in ("config.json", *TOKENIZER_FILES) if (d / n).is_file()]
    if not any(p.suffix == ".safetensors" for p in paths) or not (d / "config.json").is_file():
        raise LadderError(f"{d}: merged checkpoint needs *.safetensors and config.json")
    return [FileHash(name=p.name, sha256=sha256_file(p), size_bytes=p.stat().st_size) for p in paths]


# ---------------------------------------------------------------- tokenizer parity (pure, tokenizers injected)


def tokenizer_parity(
    base_tok: Any, merged_tok: Any, probes: dict[str, Sequence[str]] | None = None
) -> dict[str, Any]:  # fmt: skip
    """Compare two tokenizers: vocab (token -> id), special tokens, and the ids of the probe strings (el/en/greeklish).

    The objects need `get_vocab()`, `all_special_tokens` and `encode(text, add_special_tokens=False)`. The result has
    `ok` plus the differences found; callers raise on `not ok`.
    """
    probes = PROBES if probes is None else probes
    bv, mv = base_tok.get_vocab(), merged_tok.get_vocab()
    rows, bad = [], []
    for script, texts in probes.items():
        for text in texts:
            a, b = base_tok.encode(text, add_special_tokens=False), merged_tok.encode(text, add_special_tokens=False)
            rows.append({"script": script, "text": text, "n_tokens": len(a), "equal": a == b})
            if a != b:
                bad.append(f"{script}: {text!r}")
    same_special = sorted(base_tok.all_special_tokens) == sorted(merged_tok.all_special_tokens)
    return {
        "ok": bv == mv and same_special and not bad, "vocab_size": len(bv), "vocab_equal": bv == mv,
        "special_tokens_equal": same_special, "n_probes": len(rows), "probes": rows, "mismatched": bad,
    }  # fmt: skip


def require_parity(report: dict[str, Any]) -> dict[str, Any]:
    """Return the report when it is ok; ExportError naming what differs otherwise."""
    if not report["ok"]:
        raise ExportError(
            f"tokenizer parity failed: vocab_equal={report['vocab_equal']}, "
            f"special_tokens_equal={report['special_tokens_equal']}, mismatched probes={report['mismatched']}"
        )
    return report


# ---------------------------------------------------------------- GGUF token-id parity (pure, ids injected)

CHATML_PROBE = "<|im_start|>user\nΠότε πρέπει να κλαδεύω την ελιά; When? Pote?<|im_end|>\n<|im_start|>assistant\n"
PARITY_FILENAME = "gguf_token_parity.json"
HELDOUT_LINES = 1000


def parity_texts(heldout_lines: Sequence[str]) -> list[dict[str, Any]]:
    """Texts to compare: each probe (el/en/greeklish), one chatml string with special tokens, and the held-out lines
    joined by a newline as ONE sequence. `parse_special` tells the GGUF side whether special tokens are parsed."""
    rows = [{"name": f"probe-{s}-{i}", "text": t, "parse_special": False}
            for s, texts in PROBES.items() for i, t in enumerate(texts)]  # fmt: skip
    rows.append({"name": "probe-chatml", "text": CHATML_PROBE, "parse_special": True})
    lines = [ln for ln in heldout_lines if ln.strip()][:HELDOUT_LINES]
    if lines:
        rows.append({"name": f"heldout-first-{len(lines)}-lines", "text": "\n".join(lines), "parse_special": False})
    return rows


def gguf_token_parity(
    hf_ids_fn: Callable[[str], Sequence[int]], gguf_ids_fn: Callable[[str, bool], Sequence[int]],
    texts: Sequence[dict[str, Any]],
) -> dict[str, Any]:  # fmt: skip
    """Compare the HF tokenizer's ids with llama.cpp's for every text. Both functions are injected (no tools here).

    `gguf_ids_fn(text, parse_special)`. Each row reports both lengths and, when different, the first mismatch as
    (token offset, hf id, gguf id) (an id is None past the end of the shorter list). `first_mismatch` names the first
    differing text by index and name.
    """
    rows, first = [], None
    for index, row in enumerate(texts):
        a, b = list(hf_ids_fn(row["text"])), list(gguf_ids_fn(row["text"], bool(row.get("parse_special"))))
        off = next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), None)
        if off is None and len(a) != len(b):
            off = min(len(a), len(b))
        item: dict[str, Any] = {
            "index": index,
            "name": row["name"],
            "n_hf": len(a),
            "n_gguf": len(b),
            "equal": off is None,
        }
        if off is not None:
            item["mismatch"] = {"token_offset": off, "hf_id": a[off] if off < len(a) else None,
                                "gguf_id": b[off] if off < len(b) else None}  # fmt: skip
            first = first or {"text_index": index, "name": row["name"], "token_offset": off}
        rows.append(item)
    return {"ok": first is None, "n_texts": len(rows), "first_mismatch": first, "texts": rows}


# ---------------------------------------------------------------- disk space guard

# merged safetensors + BF16 + Q8_0 + 2 x Q4_K_M (1.7B): about 3.5 + 3.5 + 1.9 + 2 x 1.1 GB, with a 1.5 margin
EXPORT_PEAK_GB = 3.5 + 3.5 + 1.9 + 2 * 1.1
DEFAULT_MIN_FREE_GB = round(EXPORT_PEAK_GB * 1.5, 1)


def nearest_existing(path: Path, resolver: Callable[[str], str] = os.path.realpath) -> Path:
    """The resolved path (junctions and symlinks followed), or its nearest existing ancestor (the leaf may be new)."""
    p = Path(resolver(str(path)))
    while not p.exists() and p != p.parent:
        p = p.parent
    return p


def win_free_bytes(path: str) -> tuple[int, int, int] | None:
    """(free to the caller, total, total free) from GetDiskFreeSpaceExW; None off Windows or when the call fails."""
    if sys.platform != "win32":
        return None
    import ctypes

    caller, total, free = (ctypes.c_ulonglong(0) for _ in range(3))
    ok = ctypes.windll.kernel32.GetDiskFreeSpaceExW(  # type: ignore[attr-defined]
        ctypes.c_wchar_p(path), ctypes.byref(caller), ctypes.byref(total), ctypes.byref(free)
    )
    return (caller.value, total.value, free.value) if ok else None


def disk_report(
    path: Path, disk_usage: Callable[[Any], Any] = shutil.disk_usage,
    resolver: Callable[[str], str] = os.path.realpath, win_free: Callable[[str], Any] = win_free_bytes,
) -> dict[str, Any]:  # fmt: skip
    """Where `path` really lives and how much is free there. Read-only; every dependency is injectable.

    `measured` is the nearest existing ancestor of the resolved path (what the guard measures). `reparse_hops` lists
    each ancestor whose realpath differs from itself (a junction or symlink, possibly to another volume).
    `caller_free_bytes` < `total_free_bytes` means a per-user quota.
    """
    given = Path(path)
    measured = nearest_existing(given, resolver)
    hops = []
    for anc in [given, *given.parents]:
        target = resolver(str(anc))
        if os.path.normcase(os.path.abspath(target)) != os.path.normcase(os.path.abspath(str(anc))):
            hops.append({"path": str(anc), "resolves_to": target})
    root = Path(measured.anchor) if measured.anchor else measured
    usage = disk_usage(str(measured))
    root_usage = disk_usage(str(root))
    win = win_free(str(measured))
    rep: dict[str, Any] = {
        "given": str(given), "resolved": resolver(str(given)), "measured": str(measured), "volume_root": str(root),
        "reparse_hops": hops, "drive_changed": bool(measured.drive) and measured.drive.lower() != given.drive.lower(),
        "usage_measured": {"total": usage.total, "used": usage.used, "free": usage.free},
        "usage_root": {"total": root_usage.total, "used": root_usage.used, "free": root_usage.free},
        "caller_free_bytes": win[0] if win else usage.free, "total_bytes": win[1] if win else usage.total,
        "total_free_bytes": win[2] if win else usage.free, "win_api": win is not None,
    }  # fmt: skip
    rep["quota_limited"] = rep["caller_free_bytes"] < rep["total_free_bytes"]
    return rep


def fmt_free(n_bytes: float) -> str:
    return f"{n_bytes / 1e9:.1f} GB ({n_bytes / 2**30:.1f} GiB)"


def check_free_space(path: Path, min_free_gb: float, report_fn: Callable[[Path], dict[str, Any]] = disk_report) -> dict:
    """The guard: the caller's free space at the resolved nearest existing ancestor of `path` must reach
    `min_free_gb` (GB, 1e9). SystemExit-free: raises ExportError whose message names the path, the volume, caller-free
    and total-free in GB and GiB, so a quota or a junction to another volume is visible."""
    rep = report_fn(path)
    if rep["caller_free_bytes"] < min_free_gb * 1e9:
        hops = len(rep["reparse_hops"])
        via = f", path goes through {hops} junction/symlink hop(s)" if hops else ""
        raise ExportError(
            f"only {fmt_free(rep['caller_free_bytes'])} free to the caller on the disk of {rep['measured']} "
            f"(given {rep['given']}, volume {rep['volume_root']}; total free {fmt_free(rep['total_free_bytes'])}"
            f"{', per-user quota in effect' if rep['quota_limited'] else ''}"
            f"{via}"
            f"), below --min-free-gb {min_free_gb}: stopping"
        )
    return rep


# ---------------------------------------------------------------- size table, manifest pieces, licence rows


def size_table(records: Sequence[Any]) -> list[dict[str, Any]]:
    """name / quant / size / sha256 rows of ArtefactRecords, with the size in MB (1e6 bytes) and as a share of BF16."""
    bf16 = next((r.size_bytes for r in records if r.quant == BF16), None)
    return [
        {"name": r.name, "quant": r.quant, "imatrix_id": r.imatrix_id, "size_bytes": r.size_bytes,
         "size_mb": round(r.size_bytes / 1e6, 1), "share_of_bf16": None if not bf16 else round(r.size_bytes / bf16, 3),
         "sha256": r.sha256}
        for r in records
    ]  # fmt: skip


def sft_source_block(
    meta: dict[str, Any], adapter_sha: str, adapter_files: dict[str, str], merged: list[FileHash],
    parity: dict[str, Any], imatrix_recomputed: bool,
) -> dict[str, Any]:  # fmt: skip
    """The `sft_source` manifest field: where the weights came from. `unreviewed` is carried over from the adapter."""
    return {
        "label": INVENTED_LABEL, "run_id": meta["run_id"], "adapter_dir_sha256": adapter_sha,
        "adapter_files_sha256": adapter_files, "adapter_base_revision": meta["base_revision"],
        "dataset_sha256": meta["dataset_sha256"], "answers_sha256": meta.get("answers_sha256"),
        "answers_review_status": meta.get("answers_review_status"), "unreviewed": bool(meta["unreviewed"]),
        "smoke_adapter": bool(meta.get("smoke", False)),
        "merged_files_sha256": {f.name: f.sha256 for f in merged}, "tokenizer_parity": parity,
        "imatrix_recomputed_on_merged_model": imatrix_recomputed,
    }  # fmt: skip


def licence_rows(label: str, run_id: str, records: Sequence[Any], unreviewed: bool) -> list[dict[str, Any]]:
    """One UNVERIFIED, non-shippable register row per derived artefact (plus the merged HF checkpoint)."""
    base = f"derived from Qwen3-1.7B (Apache-2.0 per row {BASE_LICENCE_ROW}, itself unverified)"
    sft = f"fine-tuned (LoRA, merged) on the invented dataset (row {SFT_CORPUS_ROW}); run {run_id}"
    review = " The adapter's training answers were UNREVIEWED." if unreviewed else ""
    imat = (
        f" The imatrix was computed on the merged model from Greek Wikipedia text (row {IMATRIX_CORPUS_ROW}, "
        "reported CC BY-SA 3.0 / GFDL, unverified): whether share-alike reaches the imatrix-quantised weights is an "
        "OPEN question."
    )
    specs = [("merged-hf", "merged bf16 HF checkpoint (safetensors)", False)] + [
        (f"{r.quant.lower()}{'-imat-' + r.imatrix_id if r.imatrix_id != NO_IMATRIX else ''}",
         f"GGUF {r.quant}{' with Greek imatrix' if r.imatrix_id != NO_IMATRIX else ''}", r.imatrix_id != NO_IMATRIX)
        for r in records
    ]  # fmt: skip
    short = label.rsplit("sft-", 1)[-1]
    rows = []
    for suffix, what, with_imat in specs:
        training = f"LoRA SFT on {SFT_CORPUS_ROW} (invented): data/train/synthetic_sft.v0.jsonl"
        if with_imat:
            training += f"; imatrix calibration only: corpus row {IMATRIX_CORPUS_ROW}"
        rows.append({
            "id": f"sft-qwen3-1.7b-{short}-{suffix}",
            "name": f"SFT export {label}: {what} (phase A4)",
            "kind": "llm", "params": "1.7B",
            "licence_id": f"inherits the base row ({base}); no separate reading.{review}" + (imat if with_imat else ""),
            "derived_from": BASE_LICENCE_ROW, "training_data": training,
            "decision": "candidate", "ship_candidate": False,
            "notes": f"{INVENTED_LABEL}. {base}; {sft}.{review}{imat if with_imat else ''} Built locally under "
                     "runs/sft_export (git-ignored); hashes in its manifest.json. Experiment artefact only: never "
                     "distributed, not a ship candidate. Nothing here is verified.",
        })  # fmt: skip
    return rows


def append_licence_rows(register: Path, rows: Sequence[dict[str, Any]]) -> list[str]:
    """Append rows (by id; existing ids are skipped) to the YAML register, keeping its text and its last line's
    line ending. Returns the ids added. The result is validated by the caller (`load_register`)."""
    raw = Path(register).read_bytes()
    existing = {r["id"] for r in yaml.safe_load(raw.decode("utf-8"))["rows"]}
    new = [r for r in rows if r["id"] not in existing]
    if not new:
        return []
    eol = "\r\n" if raw.endswith(b"\r\n") else "\n"
    text = yaml.safe_dump(new, allow_unicode=True, sort_keys=False, width=10**6, default_flow_style=False)
    block = "".join(f"  {line}{eol}" for line in text.splitlines())
    if not raw.endswith(b"\n"):
        block = eol + block
    with Path(register).open("ab") as f:
        f.write(block.encode("utf-8"))
    return [r["id"] for r in new]


def render_register(
    register: Path, out: Path, load: Callable[[Path], list[Any]], render: Callable[[list[Any]], str]
) -> int:
    """Re-render the Markdown register into `out`, keeping the line ending `out` already has (CRLF stays CRLF)."""
    rows = load(register)
    text = render(rows)
    crlf = Path(out).is_file() and b"\r\n" in Path(out).read_bytes()
    Path(out).write_bytes((text.replace("\n", "\r\n") if crlf else text).encode("utf-8"))
    return len(rows)
