"""Compare SFT-merged 1.7B rungs with the base 1.7B on the C4c DEV results already computed (no GPU, no generation).

    python tools/sft_compare.py compare --runs-root <main tree>/runs [--tag sft-dev-v1]
        -> results/adaptation/sft_dev_compare.{json,md}   (paired, clustered bootstrap, SFT minus base, same quant)
    python tools/sft_compare.py sheet   --runs-root <main tree>/runs [--n 24 --seed 0]
        -> <runs-root>/sft_review/sft_dev_blind_sheet.csv + ..._KEY.csv   (gitignored: owner's blind A/B sheet)

Inputs: `<runs-root>/task_eval/<tag>/results.json`, `<runs-root>/quant/qwen3-1.7b/manifest.json` and
`<runs-root>/sft_export/*/manifest.json` (all local, git-ignored). Scoring reuses `edge_llm.compress.task_eval*`.
Dev split only: the test side and runs/test_ledger.jsonl are never read. Desktop proxy, not a phone measurement.
Output files have LF line endings; the sheet CSV is UTF-8 with a BOM.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import date
from pathlib import Path
from typing import Any

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(TOOLS))

DATA_DIR = "data/eval/synthetic_retrieval_v1"
DEFAULT_OUT = "results/adaptation/sft_dev_compare"
DEFAULT_TAG = "sft-dev-v1"
SHEET_BASE_QUANT = "Q8_0"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, hlp in (("compare", "paired comparison report"), ("sheet", "blind A/B answer sheet for the owner")):
        p = sub.add_parser(name, help=hlp)
        p.add_argument(
            "--runs-root", type=Path, default=ROOT / "runs", help="folder with task_eval/, quant/, sft_export/"
        )
        p.add_argument("--tag", default=DEFAULT_TAG)
        p.add_argument("--backend", default=None, help="cache backend label (default: the only gpu:* one)")
        p.add_argument("--data-dir", type=Path, default=ROOT / DATA_DIR)
        p.add_argument("--seed", type=int, default=0)
    c = sub.choices["compare"]
    c.add_argument("--out", type=Path, default=ROOT / DEFAULT_OUT, help="base path; .json and .md are written")
    c.add_argument("--n-boot", type=int, default=2000)
    s = sub.choices["sheet"]
    s.add_argument("--n", type=int, default=24)
    s.add_argument("--out", type=Path, default=None, help="CSV path (default <runs-root>/sft_review/...)")
    s.add_argument("--sft-model", default="qwen3-1.7b+sft-1c146b00", help="the SFT rung shown against the base")
    return ap.parse_args(argv)


def load_dev(args: argparse.Namespace) -> tuple[list[Any], dict[str, Any], dict[Any, dict[str, Any]]]:
    """(dev jobs, plan, GPU entries by ConfigKey). Lazy imports; the dev path of the eval only."""
    from edge_llm.compress import task_eval as te
    from edge_llm.train import sft_compare as sc

    ev = te.load_eval_set(Path(args.data_dir))
    jobs = te.dev_jobs(ev, te.greeklish_query_fn(ev))
    plan = te.plan_summary(ev, jobs)
    cache = sc.load_cache(Path(args.runs_root) / "task_eval" / args.tag / "results.json")
    return jobs, plan, sc.gpu_entries(cache, args.backend)


def manifest_info(runs_root: Path) -> dict[str, Any]:
    """Adapter run ids and manifest hashes (base ladder manifest + every SFT export manifest)."""
    base = runs_root / "quant" / "qwen3-1.7b" / "manifest.json"
    info: dict[str, Any] = {"base_manifest_sha256": _sha(base), "sft_runs": {}}
    for m in sorted((runs_root / "sft_export").glob("*/manifest.json")):
        d = json.loads(m.read_text(encoding="utf-8"))
        src = d["sft_source"]
        info["sft_runs"][d["model_id"]] = {
            "adapter_run_id": src["run_id"], "sft_manifest_sha256": _sha(m),
            "adapter_dir_sha256": src["adapter_dir_sha256"], "dataset_sha256": src["dataset_sha256"],
            "answers_sha256": src["answers_sha256"], "answers_review_status": src["answers_review_status"],
        }  # fmt: skip
    return info


def cmd_compare(args: argparse.Namespace) -> int:
    from task_eval import code_version, hardware

    from edge_llm.compress import task_eval_run as run
    from edge_llm.train import sft_compare as sc

    jobs, plan, entries = load_dev(args)
    results = sc.build_results(jobs, plan, entries, args.n_boot, args.seed)
    used = [k for k in entries if k.label in results["rungs"]]
    prov = run.check_provenance({k: entries[k] for k in used})
    info = manifest_info(Path(args.runs_root))
    extra = {
        "provenance_mixed": prov["mixed"], "primary_backend": args.backend or "gpu (the only one in the cache)",
        "n_configs": len(used), "bootstrap_seed": args.seed, "n_boot": args.n_boot,
        "build_provenance": {"primary": {k: prov.get(k) for k in run.BUILD_KEYS}},
        "adapter_run_ids": {m: v["adapter_run_id"] for m, v in info["sft_runs"].items()},
        "sft_manifest_sha256": {m: v["sft_manifest_sha256"] for m, v in info["sft_runs"].items()},
        "base_manifest_sha256": info["base_manifest_sha256"],
        "sft_dataset_sha256": {m: v["dataset_sha256"] for m, v in info["sft_runs"].items()},
        "split_side": "dev only; the test side and the test ledger are not read",
        "analysis_code_version": code_version(),
    }  # fmt: skip
    meta = run.build_metadata(
        [entries[k] for k in used], hardware(), code_version(), date.today().isoformat(), 4096, plan["split_id"],
        plan["data_snapshot_hash"], plan["prompt_set_sha256"], plan["n_jobs"], extra,
    )  # fmt: skip
    js, md = run.write_report(Path(args.out), results, meta, list(sc.CAVEATS), sc.render_tables(results), ROOT)
    print(f"wrote {js} and {md}")
    return 0


def cmd_sheet(args: argparse.Namespace) -> int:
    from edge_llm.train import sft_compare as sc

    jobs, _, entries = load_dev(args)
    by_label = {k.label: e for k, e in entries.items()}
    base_label = f"qwen3-1.7b/{SHEET_BASE_QUANT}"
    sft_label = f"{args.sft_model}/{SHEET_BASE_QUANT}"
    for lab in (base_label, sft_label):
        if lab not in by_label:
            raise SystemExit(f"{lab} is not a complete entry of the cache")
    base_a, sft_a = by_label[base_label]["answers"], by_label[sft_label]["answers"]
    picked = sc.select_sheet_jobs(jobs, base_a, sft_a, args.n, args.seed)
    sheet, key = sc.sheet_rows(picked, base_a, sft_a, base_label, sft_label, args.seed)
    out = Path(args.out) if args.out else Path(args.runs_root) / "sft_review" / "sft_dev_blind_sheet.csv"
    key_path = out.with_name(out.stem + "_KEY.csv")
    sc.write_csv(out, sc.SHEET_COLUMNS, sheet)
    sc.write_csv(key_path, sc.KEY_COLUMNS, key)
    print(f"wrote {out} ({len(sheet)} rows) and the unblinding key {key_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return {"compare": cmd_compare, "sheet": cmd_sheet}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
