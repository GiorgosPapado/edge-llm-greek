"""LoRA SFT trainer (phase A3b), desktop only.

    python tools/sft_train.py plan                       # configs + estimator VRAM; no GPU, no weights, no torch
    python tools/sft_train.py run --model-id qwen3-1.7b --r 16 --lr 2e-4 --device cuda:0 --out runs/sft
    python tools/sft_train.py run --model-id qwen3-0.6b --max-steps 20 --epochs 1 --grad-accum 4 --out runs/sft_smoke

The base model is the registry entry (data/registry/compression.yaml) at its pinned revision, read from
runs/models/<id> (checked against the HF download metadata) unless --model-dir is given. The loss covers the answer
tokens only. The device is explicit (`cpu`, `cuda`, `cuda:N`) and a missing CUDA is an error, never a CPU fallback.
At most 3 hyper-configs per model, keyed on (model_id, r, alpha, lr) with seeds as replicates: a 4th is refused. The
history is one file per model under runs/sft/ (budget_<model>.json), written when a run starts (crashes count), whatever
--out is. --max-steps is a smoke run (1..50 steps, not counted). A non-smoke run needs a clean git tree
(--allow-dirty overrides, recorded), enough free VRAM (--allow-low-vram overrides, recorded) and tokenizer parity on
every example (--allow-token-mismatch tolerates a boundary-merge mismatch, recorded). Output goes under runs/ only
(gitignored); adapters and weights are never committed. Every run is "desktop proxy, not a phone measurement".
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from edge_llm.compress.registry import BaseModelEntry, load_compression_registry  # noqa: E402
from edge_llm.train import sft  # noqa: E402
from edge_llm.train import sft_run as sr  # noqa: E402
from edge_llm.train.config import TrainConfig  # noqa: E402

REGISTRY = ROOT / "data/registry/compression.yaml"
DATA = ROOT / "data/train/synthetic_sft.v0.jsonl"
MODELS_DIR = ROOT / "runs/models"
PLAN_MODELS = ("qwen3-0.6b", "qwen3-1.7b")


def _entry(model_id: str) -> BaseModelEntry:
    for m in load_compression_registry(REGISTRY).base_models:
        if m.id == model_id:
            return m
    raise SystemExit(f"model id {model_id!r} is not in {REGISTRY.name}")


def _model_config(model_dir: Path) -> dict[str, Any] | None:
    path = model_dir / "config.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def cmd_plan(args: argparse.Namespace) -> int:
    runs = 0
    for model_id in args.model_id or PLAN_MODELS:
        entry = _entry(model_id)
        mc = _model_config(Path(args.model_dir) if args.model_dir else MODELS_DIR / model_id)
        print(f"== {model_id} @ {entry.revision}" + ("" if mc else "  (no local config.json: estimator skipped)"))
        for cfg in sft.planned_configs(model_id, entry.revision, max_seq=args.max_seq, grad_accum=args.grad_accum):
            row = sr.plan_rows(cfg, mc, args.budget_gb)
            runs += 1
            est = row["estimate"]
            vram = f"est {est['total_gb']:.2f} GB (budget {args.budget_gb:g}, fits={row['fits']})" if est else "est n/a"
            print(f"  {row['run_id']}: r={cfg.r} alpha={cfg.alpha} lr={cfg.lr:g} epochs<={cfg.epochs} "
                  f"seq={cfg.max_seq} bs={cfg.batch_size}x{cfg.grad_accum} | {vram}")  # fmt: skip
            if est and args.verbose:
                print("    " + json.dumps({k: round(v, 3) for k, v in est.items()}))
    print(f"{runs} runs planned (<= {sft.MAX_CONFIGS_PER_MODEL} configs per model)")
    data = sft.load_dataset(DATA, rel=DATA.relative_to(ROOT).as_posix())
    print(f"dataset {data.path} sha256 {data.sha256[:12]}.. train={len(data.train)} val={len(data.val)} "
          f"answers_sha256_match={data.answers_sha256_match} answers_review_status={data.answers_review_status} "
          f"unreviewed={data.unreviewed}")  # fmt: skip
    print("desktop proxy, not a phone measurement; estimates are TO BE MEASURED (run writes the measured peak)")
    return 0


def _source(args: argparse.Namespace, entry: BaseModelEntry) -> tuple[str, str]:
    """(source for from_pretrained, revision check text): the local snapshot when present, else the pinned repo."""
    model_dir = Path(args.model_dir) if args.model_dir else MODELS_DIR / entry.id
    if not (model_dir / "config.json").is_file():
        return entry.hf_repo, f"downloaded from {entry.hf_repo} at revision {entry.revision}"
    from edge_llm.compress.ladder import collect_model_provenance

    prov = collect_model_provenance(model_dir, entry.revision)
    return str(model_dir), f"{'VERIFIED' if prov.revision_verified else 'NOT verified'}: {prov.revision_check}"


def cmd_run(args: argparse.Namespace) -> int:
    entry = _entry(args.model_id)
    cfg = TrainConfig(
        model_id=entry.id, revision=entry.revision, r=args.r, alpha=args.alpha or 2 * args.r, lr=args.lr,
        epochs=args.epochs, max_seq=args.max_seq, batch_size=args.batch_size, grad_accum=args.grad_accum,
        seed=args.seed, device=args.device, early_stop_patience=args.patience,
    )  # fmt: skip
    out = sft.ensure_under(Path(args.out), sr.RUNS_DIR)
    sft.check_smoke_steps(args.max_steps)
    source, check = _source(args, entry)
    model_config = _model_config(Path(source)) if Path(source).is_dir() else None
    if model_config is None:
        raise SystemExit("config.json of the base model is needed for the VRAM estimate (download the snapshot first)")
    res = sr.run_training(
        cfg,
        Path(args.data),
        out,
        source,
        model_config,
        args.max_steps,
        check,
        allow_dirty=args.allow_dirty,
        allow_low_vram=args.allow_low_vram,
        allow_token_mismatch=args.allow_token_mismatch,
    )
    loop, vram = res["loop"], res["vram"]
    print(f"run {res['run_id']}: best epoch {loop['best_epoch']} val {loop['best_val_loss']:.4f} "
          f"steps {loop['optimizer_steps']} memorisation_flag={loop['memorisation_flag']}")  # fmt: skip
    print(
        f"peak allocated {vram['peak_allocated_gb']} GB, reserved {vram.get('peak_reserved_gb')} GB of "
        f"{vram.get('total_device_gb')} GB (oversubscribed={vram['vram_oversubscribed']}); estimate at "
        f"longest example {vram['estimate_at_longest_example']['total_gb']:.2f} GB; wall {res['wall_seconds']} s"
    )
    print("validation loss is an overfitting alarm only: do not select among configs with it (use the C4c dev harness)")
    print(f"report: {Path(args.out) / res['run_id'] / 'run.json'}  (desktop proxy, not a phone measurement)")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan", help="print the planned configs and estimator VRAM (no GPU, no weights)")
    p.add_argument("--model-id", action="append", help="repeatable; default qwen3-0.6b and qwen3-1.7b")
    p.add_argument("--model-dir", help="dir with config.json (only with a single --model-id)")
    p.add_argument("--max-seq", type=int, default=2048)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--budget-gb", type=float, default=sr.BUDGET_GB)
    p.add_argument("--verbose", action="store_true")
    p.set_defaults(fn=cmd_plan)
    r = sub.add_parser("run", help="train one config (needs the GPU and the base-model snapshot)")
    r.add_argument("--model-id", required=True)
    r.add_argument("--model-dir", help="default runs/models/<model-id>")
    r.add_argument("--data", default=str(DATA))
    r.add_argument("--r", type=int, default=16)
    r.add_argument("--alpha", type=int, default=0, help="default 2*r")
    r.add_argument("--lr", type=float, default=2e-4)
    r.add_argument("--epochs", type=int, default=3)
    r.add_argument("--max-seq", type=int, default=2048)
    r.add_argument("--batch-size", type=int, default=1)
    r.add_argument("--grad-accum", type=int, default=16)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--patience", type=int, default=1, help="early-stop patience in epochs (val loss)")
    r.add_argument("--device", default="cuda:0", help="cpu | cuda | cuda:N (explicit; no silent fallback)")
    r.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help=f"SMOKE: stop after N (1..{sft.MAX_SMOKE_STEPS}) optimizer steps (not counted)",
    )
    r.add_argument("--allow-dirty", action="store_true", help="run a non-smoke run on a dirty git tree (recorded)")
    r.add_argument("--allow-low-vram", action="store_true", help="start with less free VRAM than estimate + margin")
    r.add_argument(
        "--allow-token-mismatch",
        action="store_true",
        help="tolerate encode(prompt+completion) != encode(prompt)+encode(completion) (recorded)",
    )
    r.add_argument("--out", default="runs/sft")
    r.set_defaults(fn=cmd_run)
    args = ap.parse_args(argv)
    try:
        return int(args.fn(args))
    except sft.SftTrainError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
