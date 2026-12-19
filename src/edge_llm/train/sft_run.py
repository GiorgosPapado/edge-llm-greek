"""SFT trainer orchestration (phase A3b): load the pinned base model, run the loop, measure VRAM, write the run report.

Lazy: torch / transformers / peft are imported inside the functions that need them. `plan_rows` is pure (config.json
dict in, estimator out). The adapter and the report go under runs/ only; weights and adapters are never committed.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from edge_llm.common.env import ROOT, git_sha, hardware_info, today_iso
from edge_llm.common.report import write_results
from edge_llm.train import sft
from edge_llm.train.config import TrainConfig
from edge_llm.train.memory import estimate

BUDGET_GB = 12.0  # the target GPU (RTX 3060 12 GB)
RUNS_DIR = ROOT / "runs"
DESKTOP_LABEL = "desktop proxy, not a phone measurement"
VRAM_MARGIN_GB = 1.0  # free VRAM required on top of the estimator before a run may start
GB = 1e9


def plan_rows(cfg: TrainConfig, model_config: dict[str, Any] | None, budget_gb: float = BUDGET_GB) -> dict[str, Any]:
    """One `plan` row: the config, its hash and the estimator breakdown (None when config.json is unavailable)."""
    row: dict[str, Any] = {"run_id": sft.run_id(cfg), "config_hash": sft.config_hash(cfg), "config": cfg.model_dump()}
    if model_config is None:
        return {**row, "estimate": None, "fits": None}
    est = estimate(model_config, cfg.method, cfg.r, cfg.max_seq, cfg.batch_size)
    return {**row, "estimate": est.as_dict(), "fits": est.fits(budget_gb), "budget_gb": budget_gb}


def load_tokenizer(cfg: TrainConfig, source: str) -> Any:
    """The pinned tokenizer. `source` is a local snapshot directory or the HF repo id; `revision=` is always passed (it
    pins a repo download; a directory ignores it)."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(source, revision=cfg.revision)


def load_model(cfg: TrainConfig, source: str, device: str) -> Any:
    """The base model (bf16 on CUDA, fp32 on CPU) with gradient checkpointing."""
    import torch
    from transformers import AutoModelForCausalLM

    if cfg.method != "lora_bf16":
        raise sft.SftTrainError(f"method {cfg.method!r} is not implemented in A3b (only lora_bf16)")
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(source, revision=cfg.revision, dtype=dtype)
    model.config.use_cache = False
    model.to(device)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    return model


# ---------------------------------------------------------------- VRAM


def check_free_vram(
    free_gb: float, estimate_gb: float, margin_gb: float = VRAM_MARGIN_GB, allow: bool = False
) -> dict[str, Any]:  # fmt: skip
    """Refuse to start when the free device memory is below the estimator plus a margin (another process may hold
    most of the card). `allow` overrides, and the override is recorded."""
    need = estimate_gb + margin_gb
    ok = free_gb >= need
    if not ok and not allow:
        raise sft.SftTrainError(
            f"free VRAM {free_gb:.2f} GB is below the estimate {estimate_gb:.2f} GB + margin {margin_gb:g} GB "
            f"= {need:.2f} GB: free the GPU, or pass --allow-low-vram (recorded; on Windows the driver may then "
            "spill into system RAM and the run gets very slow)"
        )
    return {"free_before_load_gb": round(free_gb, 3), "estimate_gb": round(estimate_gb, 3), "margin_gb": margin_gb,
            "required_gb": round(need, 3), "sufficient": ok, "low_vram_override": (not ok) and allow}  # fmt: skip


def cuda_memory(torch: Any, device: str) -> dict[str, float]:
    """mem_get_info (free, total) plus the allocator peaks of this process, all in GB (1e9 bytes)."""
    dev = torch.device(device)
    free, total = torch.cuda.mem_get_info(dev)
    return {
        "free_gb": free / GB, "total_gb": total / GB,
        "peak_allocated_gb": torch.cuda.max_memory_allocated(dev) / GB,
        "peak_reserved_gb": torch.cuda.max_memory_reserved(dev) / GB,
    }  # fmt: skip


def vram_block(
    est_cap: Any, est_obs: Any, before: dict[str, float] | None, end: dict[str, float] | None
) -> dict[str, Any]:  # fmt: skip
    """The `vram` section: the estimates next to the measurements (None = cpu run). `vram_oversubscribed` is True when
    this process reserved more than the device has: Windows (WDDM) then spills into system RAM, so timings and the
    peak are not what a card with enough memory would show."""
    out: dict[str, Any] = {
        "estimate_at_max_seq": est_cap.as_dict(),
        "estimate_at_longest_example": est_obs.as_dict(),
    }
    if before is None or end is None:
        return out | {"peak_allocated_gb": "n/a (cpu run)", "vram_oversubscribed": False}
    alloc, reserved, total = end["peak_allocated_gb"], end["peak_reserved_gb"], end["total_gb"]
    return out | {
        "total_device_gb": round(total, 3), "free_before_model_load_gb": round(before["free_gb"], 3),
        "free_at_end_gb": round(end["free_gb"], 3), "peak_allocated_gb": round(alloc, 3),
        "peak_reserved_gb": round(reserved, 3), "vram_oversubscribed": reserved > total,
        "measured_over_estimate_at_longest": round(alloc / est_obs.total_gb, 3),
        "measured_over_estimate_at_max_seq": round(alloc / est_cap.total_gb, 3),
    }  # fmt: skip


# ---------------------------------------------------------------- config budget (one file per model, under runs/)


def budget_path(model_id: str, runs_root: Path = RUNS_DIR) -> Path:
    """One fixed history file per model, independent of --out."""
    return runs_root / "sft" / f"budget_{model_id}.json"


def budget_history(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []


def _write_budget(path: Path, entries: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def start_budget_entry(path: Path, cfg: TrainConfig, run_id: str, git: str) -> None:
    """Check the budget, then record the run as started (a crashed run therefore still counts)."""
    history = budget_history(path)
    sft.check_history_budget(history, cfg)
    entry = {
        "run_id": run_id,
        "model_id": cfg.model_id,
        "r": cfg.r,
        "alpha": cfg.alpha,
        "lr": cfg.lr,
        "seed": cfg.seed,
        "status": "started",
        "started": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": git,
    }
    _write_budget(path, [*history, entry])


def finish_budget_entry(path: Path, run_id: str, status: str) -> None:
    entries = budget_history(path)
    for e in entries:
        if e["run_id"] == run_id:
            e["status"] = status
    _write_budget(path, entries)


# ---------------------------------------------------------------- report pieces


def run_counts(data: sft.DatasetInfo, cfg: TrainConfig) -> dict[str, Any]:
    """The counts of THIS run (not the dataset manifest's): examples, kinds and distinct questions per split."""

    def side(rows: Any) -> dict[str, Any]:
        kinds: dict[str, int] = {}
        for r in rows:
            kinds[r.get("kind", "answer")] = kinds.get(r.get("kind", "answer"), 0) + 1
        return {"n_examples": len(rows), "per_kind": dict(sorted(kinds.items())),
                "n_distinct_base_qid": len({r.get("base_qid", r["id"]) for r in rows})}  # fmt: skip

    per_epoch = math.ceil(math.ceil(len(data.train) / cfg.batch_size) / cfg.grad_accum)
    return {"train": side(data.train), "val": side(data.val), "optimizer_steps_per_epoch": per_epoch}


def _metadata(cfg: TrainConfig, torch: Any, device: str, lengths: list[int]) -> dict[str, Any]:
    import peft
    import transformers

    hw = hardware_info()
    gpu = torch.cuda.get_device_name(torch.device(device)) if device.startswith("cuda") else "cpu"
    return {
        "device": f"{gpu} ({device}); host {hw['device']}", "soc": hw["soc"], "os": hw["os"],
        "runtime": "pytorch + peft LoRA, custom loop (edge_llm.train.sft)",
        "runtime_version": f"torch {torch.__version__}; transformers {transformers.__version__}; "
        f"peft {peft.__version__}; cuda {torch.version.cuda}",
        "model": cfg.model_id, "model_revision": cfg.revision, "quant": "bf16 base, adapter dtype in results.dtype",
        "ctx": cfg.max_seq, "threads": torch.get_num_threads(),
        "prompt_length": f"{min(lengths)}-{max(lengths)} tokens (prompt + answer), n={len(lengths)} (this run)",
        "run_count": 1, "date": today_iso(), "git_sha": git_sha(), "measurement_kind": "desktop_proxy",
    }  # fmt: skip


def _caveats(data: sft.DatasetInfo, smoke: bool, flag: bool, counts: dict[str, Any], vram: dict[str, Any]) -> list[str]:
    n_q = counts["val"]["n_distinct_base_qid"]
    out = [
        "single seed, single device: loss numbers carry no variance estimate",
        f"TINY invented dataset (see its manifest): this run trains on {counts['train']['n_examples']} and validates "
        f"on {counts['val']['n_examples']} examples ({n_q} distinct validation base questions)",
        "VALIDATION LOSS IS AN OVERFITTING ALARM ONLY: it must NOT be used to choose among the configs. Selection "
        f"happens on the C4c dev harness, paired by base_qid (~{n_q} distinct val questions)",
        "VRAM is torch.cuda.max_memory_allocated / max_memory_reserved on this desktop GPU, not a phone figure",
        "GPU training is non-deterministic (atomics, kernel selection): the same-seed reproducibility test runs on CPU "
        "only; a GPU rerun with the same seed will not reproduce the losses exactly",
        "no torch.autocast is used: the dtypes in results.dtype are the compute dtypes",
    ]
    if vram.get("vram_oversubscribed"):
        out.append(
            "VRAM OVERSUBSCRIBED: this process reserved more than the device memory. On Windows (WDDM) the driver "
            "spills into system RAM, so the wall time and the peak are NOT those of a card with enough memory"
        )
    if data.unreviewed:
        out.append(f"answers are {data.answers_review_status!r} (owner spot-check pending): targets may contain errors")
    if smoke:
        out.append("SMOKE RUN truncated by --max-steps: proves the loop only, the losses are NOT a result")
    if flag:
        out.append(f"MEMORISATION FLAG: train loss < {sft.MEMORISATION_LOSS} in at least one epoch")
    return out


def run_training(
    cfg: TrainConfig, data_path: Path, out_root: Path, source: str, model_config: dict[str, Any],
    max_steps: int | None = None, revision_check: str = "not checked", runs_root: Path = RUNS_DIR, *,
    allow_dirty: bool = False, allow_low_vram: bool = False, allow_token_mismatch: bool = False,
    tokenizer_loader: Callable[[TrainConfig, str], Any] = load_tokenizer,
    model_loader: Callable[[TrainConfig, str, str], Any] = load_model,
) -> dict[str, Any]:  # fmt: skip
    """Train one config; write `<out_root>/<run_id>/run.json|md` and the best adapter. Returns the results dict.
    Guards, in order: smoke cap, clean git (non-smoke), dataset + answers hash, tokenizer parity, free VRAM, config
    budget (the entry is written before the model loads, so a crash still counts)."""
    import torch

    sft.check_smoke_steps(max_steps)
    smoke = max_steps is not None
    run_id = sft.run_id(cfg)
    run_dir = sft.ensure_under(out_root / run_id, runs_root)
    device = sft.resolve_device(cfg.device)
    sha = git_sha()
    git = (
        {**sft.check_clean_git(sha, True), "dirty_override": False} if smoke else sft.check_clean_git(sha, allow_dirty)
    )
    data = sft.load_dataset(data_path, rel=_rel(data_path))
    tok = tokenizer_loader(cfg, source)
    encode = lambda text: tok.encode(text, add_special_tokens=False)  # noqa: E731
    parity = sft.check_token_parity(
        sft.token_parity(encode, [*data.train, *data.val], cfg.max_seq, tok.convert_tokens_to_ids(sft.IM_END)),
        allow_token_mismatch,
    )
    train, val = (sft.encode_all(encode, rows, cfg.max_seq) for rows in (data.train, data.val))
    lengths = [len(e["input_ids"]) for e in (*train, *val)]
    est_cap = estimate(model_config, cfg.method, cfg.r, cfg.max_seq, cfg.batch_size)
    est_obs = estimate(model_config, cfg.method, cfg.r, max(lengths), cfg.batch_size)
    cuda, before, preflight = device.startswith("cuda"), None, None
    if cuda:
        torch.cuda.set_device(torch.device(device))  # also initialises CUDA, which the memory calls need
        torch.cuda.reset_peak_memory_stats(torch.device(device))
        before = cuda_memory(torch, device)
        preflight = check_free_vram(before["free_gb"], est_obs.total_gb, VRAM_MARGIN_GB, allow_low_vram)
    if not smoke:
        start_budget_entry(budget_path(cfg.model_id, runs_root), cfg, run_id, git["git_sha"])
    try:
        results, memorised, end = _train_and_report(
            cfg, data, train, val, model_loader(cfg, source, device), tok, torch, device, run_dir, max_steps,
        )  # fmt: skip
    except BaseException:
        if not smoke:
            finish_budget_entry(budget_path(cfg.model_id, runs_root), run_id, "crashed")
        raise
    vram = vram_block(est_cap, est_obs, before, end)
    counts = run_counts(data, cfg)
    results |= {
        "run_id": run_id, "config": cfg.model_dump(), "config_hash": sft.config_hash(cfg), "seed": cfg.seed,
        "smoke": smoke, "max_steps": max_steps, "dataset": data.summary(), "unreviewed": data.unreviewed,
        "run_counts": counts, "git": git, "tokenization": parity, "vram_preflight": preflight, "vram": vram,
        "overrides": {
            "allow_dirty": git["dirty_override"],
            "allow_low_vram": bool(preflight and preflight["low_vram_override"]),
            "allow_token_mismatch": parity["mismatch_tolerated"],
        },
        "base_model_check": revision_check, "label": DESKTOP_LABEL,
    }  # fmt: skip
    meta = _metadata(cfg, torch, device, lengths)
    write_results(run_dir / "run", results, meta, _caveats(data, smoke, memorised, counts, vram))
    if not smoke:
        finish_budget_entry(budget_path(cfg.model_id, runs_root), run_id, "finished")
    return results


def _train_and_report(
    cfg: TrainConfig, data: sft.DatasetInfo, train: list[dict[str, Any]], val: list[dict[str, Any]],
    model: Any, tok: Any, torch: Any, device: str, run_dir: Path, max_steps: int | None,
) -> tuple[dict[str, Any], bool, dict[str, float] | None]:  # fmt: skip
    """Attach LoRA, train, save the best adapter with `adapter_meta.json`. Returns (partial results, memorisation
    flag, the CUDA memory right after training or None on cpu)."""
    t0 = time.monotonic()
    model = sft.attach_lora(model, cfg)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    adapter_dir = run_dir / "adapter"
    dtypes = sft.dtype_report(model)
    meta = {
        "unreviewed": data.unreviewed, "answers_review_status": data.answers_review_status,
        "dataset_sha256": data.sha256, "answers_sha256": data.answers_sha256, "run_id": sft.run_id(cfg),
        "base_model": cfg.model_id, "base_revision": cfg.revision, "config": cfg.model_dump(), "dtype": dtypes,
        "smoke": max_steps is not None, "git_sha": git_sha(),
    }  # fmt: skip

    def save() -> None:
        model.save_pretrained(str(adapter_dir))
        sft.write_adapter_meta(adapter_dir, meta)

    res = sft.train_loop(model, train, val, cfg, device, pad_id, save_best=save, max_steps=max_steps)
    end = cuda_memory(torch, device) if device.startswith("cuda") else None
    if adapter_dir.is_dir():
        sft.write_adapter_meta(adapter_dir, {**meta, "best_epoch": res.best_epoch})
    return (
        {
            "loop": res.as_dict(),
            "dtype": dtypes,
            "lora_trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "wall_seconds": round(time.monotonic() - t0, 1),
            "adapter_dir": _rel(adapter_dir) if adapter_dir.is_dir() else None,
        },
        bool(res.memorisation_epochs),
        end,
    )


def _rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.name
