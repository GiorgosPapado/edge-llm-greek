"""Phase A4: merge an SFT LoRA adapter into the pinned bf16 base, convert to GGUF, quantise, verify, write a manifest.

    python tools/sft_export.py --run-dir runs/sft/<run_id> --threads 8 [--dry-run] [--register-licences]

CPU only (merge in bf16, llama.cpp b13024 CPU build with explicit threads); no GPU is used. Steps: (1) refuse unless
the adapter's base revision equals the registry's pin, (2) peft merge_and_unload into runs/sft_export/<run_id>/merged,
(3) BF16 GGUF with the ladder's converter, (4) Q8_0, Q4_K_M and Q4_K_M with an imatrix recomputed on the merged model
(same calibration text as the ladder's imat-greek), (5) load checks (el/en/greeklish prompts), tokenizer parity
merged-vs-base and a size/sha256 table, (6) manifest.json in the ladder manifest format (usable by
`tools/task_eval.py --manifest`), (7) with --register-licences: UNVERIFIED licence rows + re-rendered register.
Outputs stay under runs/ (git-ignored). Build artefacts only: a load check is not a quality result.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(TOOLS))

import quant_ladder as ql  # noqa: E402  (sibling script: preflight, provenance and imatrix helpers are reused)

from edge_llm.train import export as ex  # noqa: E402

DEFAULT_LLAMA = Path("llama.cpp/b13024-cpu/bin")  # relative to runs/
DEFAULT_SRC = Path("llama.cpp-src/b13024/llama.cpp-b13024")
LOAD_NPREDICT_PROMPTS = {s: t[0] for s, t in ex.PROBES.items()}


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, default=None, help="runs/sft/<run_id> (holds adapter/)")
    ap.add_argument("--runs-root", type=Path, default=ROOT / "runs", help="outputs and inputs must be under this")
    ap.add_argument("--base-dir", type=Path, default=None, help="pinned base snapshot (default runs/models/<id>)")
    ap.add_argument(
        "--llama-dir", type=Path, default=None, help="CPU build bin dir (default runs/llama.cpp/b13024-cpu/bin)"
    )
    ap.add_argument("--llama-src", type=Path, default=None, help="extracted llama.cpp source of the pinned tag")
    ap.add_argument("--llama-archive", type=Path, default=None, help="source zip of the tag, to verify SOURCE.txt")
    ap.add_argument("--python", default=sys.executable, help="interpreter for the converter")
    ap.add_argument("--threads", type=int, default=None, help="CPU threads for merge, imatrix, quantise, load checks")
    ap.add_argument("--imatrix-text", type=Path, default=ROOT / "data/corpora/splits/calibration.txt")
    ap.add_argument(
        "--imatrix-manifest", type=Path, default=ROOT / "data/eval/corpora/greek_wikipedia_splits.manifest.json"
    )
    ap.add_argument("--imatrix-ctx", type=int, default=512)
    ap.add_argument("--imatrix-chunks", type=int, default=None, help="default: the whole text (as the ladder)")
    ap.add_argument("--imatrix-timeout-s", type=float, default=10800.0)
    ap.add_argument(
        "--min-free-gb", type=float, default=ex.DEFAULT_MIN_FREE_GB, help="caller-free GB needed at the export path"
    )
    ap.add_argument(
        "--disk-report", action="store_true", help="read-only: print where the export dir lives + free space"
    )
    ap.add_argument(
        "--verify-tokens-only", action="store_true",
        help="GGUF-vs-HF token-id parity on an existing export (writes gguf_token_parity.json only)",
    )  # fmt: skip
    ap.add_argument("--all-exports", action="store_true", help="with --disk-report/--verify-tokens-only: every export")
    ap.add_argument("--splits-dir", type=Path, default=ROOT / "data/corpora/splits")
    ap.add_argument("--heldout-key", default="heldout_wikipedia_shard2")
    ap.add_argument("--tokenize-timeout-s", type=float, default=600.0)
    ap.add_argument(
        "--register-licences", action="store_true", help="append UNVERIFIED rows and re-render the register"
    )
    ap.add_argument("--dry-run", action="store_true", help="check the revision, print the plan, run nothing")
    args = ap.parse_args(argv)
    read_only = args.disk_report or args.verify_tokens_only
    if not read_only and (args.run_dir is None or args.threads is None):
        ap.error("--run-dir and --threads are required for an export")
    if args.threads is not None and args.threads < 1:
        raise SystemExit("--threads must be >= 1")
    return args


def prepare(args: argparse.Namespace) -> dict[str, Any]:
    """Guards and paths: adapter meta, registry pin, revision check, output dir under runs/. Nothing is written."""
    from edge_llm.compress.registry import load_compression_registry

    runs = args.runs_root.resolve()
    run_dir = ex.check_under(args.run_dir, runs)
    meta = ex.read_adapter_meta(run_dir / "adapter")
    reg = load_compression_registry(ROOT / "data/registry/compression.yaml")
    base = next((m for m in reg.base_models if m.id == meta["base_model"]), None)
    if base is None:
        raise ex.ExportError(f"adapter base model {meta['base_model']!r} is not in the compression registry")
    ex.check_base_revision(meta, base)
    label = ex.export_label(base.id, meta["run_id"])
    out = ex.check_under(runs / ex.EXPORT_DIRNAME / meta["run_id"], runs)
    return {
        "meta": meta,
        "reg": reg,
        "base": base,
        "label": label,
        "out": out,
        "adapter": run_dir / "adapter",
        "base_dir": args.base_dir or runs / "models" / base.id,
        "plan": ex.plan_export(label),
        "llama_dir": args.llama_dir or runs / DEFAULT_LLAMA,
        "llama_src": args.llama_src or runs / DEFAULT_SRC,
    }


def timed(timings: dict[str, float], key: str, fn, *a, **kw):
    start = time.monotonic()
    try:
        return fn(*a, **kw)
    finally:
        timings[key] = round(time.monotonic() - start, 1)


def step_merge(args: argparse.Namespace, ctx: dict[str, Any]) -> dict[str, Any]:
    """Merge into `<out>/merged` (reused when a merged checkpoint is already there), copy and verify the tokenizer."""
    merged = ctx["out"] / "merged"
    info: dict[str, Any] = {"reused": bool(list(merged.glob("*.safetensors")))}
    if not info["reused"]:
        info |= ex.merge_adapter(ctx["base_dir"], ctx["adapter"], merged, ctx["base"].revision, args.threads)
    ex.copy_base_tokenizer(ctx["base_dir"], merged)
    return info


def step_parity(ctx: dict[str, Any], revision: str) -> dict[str, Any]:
    from transformers import AutoTokenizer

    base = AutoTokenizer.from_pretrained(str(ctx["base_dir"]), revision=revision)
    merged = AutoTokenizer.from_pretrained(str(ctx["out"] / "merged"), revision=revision)
    return ex.require_parity(ex.tokenizer_parity(base, merged))


def step_quantise(args: argparse.Namespace, ctx: dict[str, Any], runner) -> tuple[list, dict[str, Any]]:
    """BF16 GGUF, imatrix on it (CPU), then the quantised files. Returns (records, imatrix info)."""
    from edge_llm.compress import llamacpp_tools as lt
    from edge_llm.compress.ladder import NO_IMATRIX, ArtefactRecord, sha256_file, shorten_cmd

    out, labels = ctx["out"], ctx["labels"]
    records, imat = [], {}

    def add(art, runs, **kw) -> None:
        path = out / art.filename
        records.append(ArtefactRecord(
            name=art.filename, quant=art.quant, imatrix_id=art.imatrix_id, sha256=sha256_file(path),
            size_bytes=path.stat().st_size, commands=[shorten_cmd(r.cmd, labels) for r in runs],
            tool_seconds=round(runs[-1].seconds, 1), warnings=[w for r in runs for w in r.warnings], **kw))  # fmt: skip

    bf16 = ctx["plan"][0]
    bf16_path = out / bf16.filename
    ex.check_free_space(out, args.min_free_gb)
    add(bf16, [lt.convert_to_gguf(Path(args.python), ctx["llama_src"] / "convert_hf_to_gguf.py", out / "merged",
                                  bf16_path, runner)])  # fmt: skip
    quant_exe = lt.find_tool(ctx["llama_dir"], "llama-quantize")
    for art in ctx["plan"][1:]:
        runs, kw = [], {}
        if art.imatrix_id != NO_IMATRIX:
            if not imat:
                imat = step_imatrix(args, ctx, bf16_path, runner)
            runs, kw = [imat.pop("run")], {"imatrix_sha256": imat["sha256"], "imatrix_source": imat["source"]}
        cmd = ex.quantize_command(quant_exe, bf16_path, out / art.filename, art.quant, args.threads,
                                  imatrix=Path(imat["path"]) if kw else None)  # fmt: skip
        runs.append(lt.run_tool(cmd, lt.QUANTIZE_TIMEOUT_S, runner))
        add(art, runs, **kw)
    return records, imat


def step_imatrix(args: argparse.Namespace, ctx: dict[str, Any], bf16: Path, runner) -> dict[str, Any]:
    """llama-imatrix on the MERGED BF16 GGUF, the ladder's calibration text (hash-checked), CPU, explicit -t."""
    from edge_llm.bench.protocol import BackendError
    from edge_llm.compress import llamacpp_tools as lt
    from edge_llm.compress.ladder import sha256_file

    calib = ql.calibration_sha256(args.imatrix_text, args.imatrix_manifest)
    path = ctx["out"] / f"{ctx['label']}-imatrix-greek.dat"
    tmp = path.with_name(path.name + ".tmp")
    cmd = ex.imatrix_command(lt.find_tool(ctx["llama_dir"], "llama-imatrix"), bf16, args.imatrix_text, tmp,
                             args.threads, args.imatrix_ctx, args.imatrix_chunks)  # fmt: skip
    try:
        run = lt.run_tool(cmd, args.imatrix_timeout_s, runner)
        if not tmp.is_file():
            raise BackendError("llama-imatrix exited without writing its output file")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    run = dataclasses.replace(run, cmd=[str(path) if c == str(tmp) else c for c in run.cmd])
    chunks = "all chunks of the text" if args.imatrix_chunks is None else f"--chunks {args.imatrix_chunks}"
    source = (f"licence row {ex.IMATRIX_CORPUS_ROW}; calibration text {args.imatrix_text.name} SHA-256 {calib} "
              f"(= split_text_sha256 of {args.imatrix_manifest.name}); llama-imatrix -c {args.imatrix_ctx} -ngl 0 "
              f"-t {args.threads}, {chunks}; wall time {run.seconds:.1f}s, computed on the MERGED model's BF16 GGUF "
              "(not reused from the base model)")  # fmt: skip
    return {"path": str(path), "sha256": sha256_file(path), "source": source, "run": run, "seconds": run.seconds}


def step_load_checks(args: argparse.Namespace, ctx: dict[str, Any], records: list, runner) -> None:
    """One tiny llama-completion run per artefact and per probe script (CPU, timeout); fills the load_check fields."""
    from edge_llm.compress import llamacpp_tools as lt
    from edge_llm.compress.ladder import detect_script, shorten_cmd

    exe = lt.find_tool(ctx["llama_dir"], "llama-completion")
    for rec in records:
        outs = {}
        for script, prompt in LOAD_NPREDICT_PROMPTS.items():
            cmd = ex.load_check_command(exe, ctx["out"] / rec.name, prompt, args.threads)
            run = lt.run_tool(cmd, lt.LOAD_CHECK_TIMEOUT_S, runner)
            outs[script] = (prompt, cmd, run.stdout.strip()[:200])
        prompt, cmd, text = outs["el"]
        rec.load_check, rec.load_check_prompt = text, prompt
        rec.load_check_command = shorten_cmd(cmd, ctx["labels"])
        rec.load_check_script = detect_script(text)
        rec.load_check_build = ql.load_check_build_label(ctx["llama_dir"], cmd)
        rec.warnings += [f"load check {s}: {t!r} -> {o!r}" for s, (t, _c, o) in outs.items() if s != "el"]


def build_manifest(args: argparse.Namespace, ctx: dict[str, Any], records: list, sft: dict[str, Any]):
    """The ladder `Manifest` for the merged model: model_id is the export label, `sft_source` carries the SFT facts."""
    from edge_llm.compress.ladder import Manifest

    reg, base = ctx["reg"], ctx["base"]
    rel = reg.llamacpp
    commit = ql._commit_from_source(ctx["llama_src"])
    builds = ql._check_binaries(ctx["llama_dir"], rel.tag, rel.tag_commit or "")
    if commit != rel.tag_commit:
        raise SystemExit("llama.cpp source commit (SOURCE.txt note) does not match the registry tag_commit")
    ns = argparse.Namespace(llama_src=ctx["llama_src"], llama_dir=ctx["llama_dir"], llama_archive=args.llama_archive,
                            model_dir=ctx["base_dir"], base_revision=base.revision)  # fmt: skip
    prov = ql.provenance_fields(ns, reg, ql.converter_versions(args.python))
    prov["model_files"] = ctx["merged_files"]
    prov["revision_check"] = ("BASE snapshot: " + prov["revision_check"] + "; model_files below are the MERGED "
                              "checkpoint (derived), not the base files")  # fmt: skip
    return Manifest(
        model_id=ctx["label"], base_hf_repo=base.hf_repo, base_revision=base.revision,
        licence_register_id=base.licence_register_id, llamacpp_tag=rel.tag, llamacpp_commit=rel.tag_commit or "",
        llamacpp_commit_source="registry tag_commit (release API); llama-completion/-imatrix report it",
        convert_script_source=f"GitHub source archive of tag {rel.tag}, commit {commit}",
        tool_builds=builds, python_gguf="gguf-py of the llama.cpp source (convert script prepends it to sys.path)",
        created=datetime.now(timezone.utc).isoformat(timespec="seconds"), artefacts=records, sft_source=sft, **prov,
    )  # fmt: skip


def register_licences(ctx: dict[str, Any], records: list) -> list[str]:
    """Append the UNVERIFIED rows and re-render docs/LICENCE_REGISTER.md (its line endings are kept)."""
    from edge_llm.licences.register import load_register, render_markdown

    reg_path = ROOT / "data/registry/licences.yaml"
    rows = ex.licence_rows(ctx["label"], ctx["meta"]["run_id"], records, bool(ctx["meta"]["unreviewed"]))
    added = ex.append_licence_rows(reg_path, rows)
    ex.render_register(reg_path, ROOT / "docs/LICENCE_REGISTER.md", load_register, render_markdown)
    return added


def export_run(args: argparse.Namespace, ctx: dict[str, Any]) -> int:
    """Run the whole pipeline once and write manifest.json; returns the exit code."""
    from edge_llm.compress import llamacpp_tools as lt

    ql.preflight(args.python)
    out, timings = ctx["out"], {}
    out.mkdir(parents=True, exist_ok=True)
    ctx["labels"] = {
        "out": out,
        "model": ctx["base_dir"],
        "llama": ctx["llama_dir"],
        "src": ctx["llama_src"],
        "repo": ROOT,
    }
    ql.calibration_sha256(args.imatrix_text, args.imatrix_manifest)  # fail before the merge, not after it
    merge_info = timed(timings, "merge_s", step_merge, args, ctx)
    parity = timed(timings, "tokenizer_parity_s", step_parity, ctx, ctx["base"].revision)
    ctx["merged_files"] = ex.merged_file_hashes(out / "merged")
    records, imat = timed(timings, "gguf_quantise_imatrix_s", step_quantise, args, ctx, lt.LoggedRunner(out / "logs"))
    timed(timings, "load_checks_s", step_load_checks, args, ctx, records, lt.LoggedRunner(out / "logs_loadcheck"))
    adapter_sha, adapter_files = ex.adapter_dir_sha256(ctx["adapter"])
    sft = ex.sft_source_block(ctx["meta"], adapter_sha, adapter_files, ctx["merged_files"], parity, bool(imat))
    sft |= {"merge": merge_info, "timings_s": timings, "size_table": ex.size_table(records),
            "label_note": "desktop build artefacts (CPU build, explicit threads), not a phone measurement"}  # fmt: skip
    man = build_manifest(args, ctx, records, sft)
    man.validate_complete()
    (out / "manifest.json").write_text(json.dumps(man.model_dump(), indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps({"manifest": str(out / "manifest.json"), "timings_s": timings, "sizes": sft["size_table"]}, indent=2)
    )
    if args.register_licences:
        print("licence rows added:", register_licences(ctx, records))
    return 0


def export_dirs(args: argparse.Namespace) -> list[Path]:
    """`runs/sft_export/<run_id>` for --run-dir (its name is the run id) or, with --all-exports, every export dir.
    Nothing needs the adapter: these modes only read an existing export."""
    runs = args.runs_root.resolve()
    base = runs / ex.EXPORT_DIRNAME
    if args.all_exports:
        found = sorted(p for p in base.iterdir() if (p / "manifest.json").is_file()) if base.is_dir() else []
    elif args.run_dir is not None:
        found = [ex.check_under(base / Path(args.run_dir).name, runs)]
    else:
        raise SystemExit("--run-dir or --all-exports is required")
    if not found:
        raise SystemExit(f"no export found under {base}")
    return found


def disk_report_cmd(args: argparse.Namespace) -> int:
    """Read-only: print where the export dirs really live and the free space there (no guard, nothing written)."""
    reports = [ex.disk_report(p) for p in export_dirs(args)]
    print(json.dumps({"min_free_gb_default": ex.DEFAULT_MIN_FREE_GB, "reports": reports}, indent=2))
    return 0


def heldout_lines(splits_dir: Path, manifest: Path, key: str) -> tuple[list[str], str]:
    """First non-empty lines of the held-out shard (sha256-checked against the splits manifest; eval use only)."""
    from edge_llm.compress.ladder import sha256_file

    expected = json.loads(manifest.read_text(encoding="utf-8"))["split_text_sha256"].get(f"{key}.txt")
    path = splits_dir / f"{key}.txt"
    if not path.is_file():
        raise SystemExit(f"held-out text {path} not found (git-ignored: tools/fetch_greek_text.py)")
    actual = sha256_file(path)
    if actual != expected:
        raise SystemExit(f"{path.name} SHA-256 {actual} differs from {manifest.name} ({expected})")
    lines = path.read_text(encoding="utf-8").splitlines()
    return lines, actual


def gguf_ids_fn(exe: Path, gguf: Path, work: Path, runner, timeout_s: float):
    """`(text, parse_special) -> ids` through llama-tokenize on a temp file (CPU, always with a timeout)."""
    from edge_llm.compress import llama_server as ls
    from edge_llm.compress import llamacpp_tools as lt

    def ids(text: str, parse_special: bool) -> list[int]:
        work.mkdir(parents=True, exist_ok=True)
        f = work / "parity-input.txt"
        f.write_bytes(text.encode("utf-8"))
        cmd = ls.tokenize_cmd(exe, gguf, f) + ([] if parse_special else ["--no-parse-special"])
        return ls.parse_token_ids(lt.run_tool(cmd, timeout_s, runner).stdout)

    return ids


def verify_tokens(out: Path, args: argparse.Namespace) -> dict[str, Any]:
    """HF tokenizer.json (the merged dir's, verified equal to the base's) vs llama-tokenize on the BF16 and the
    Q4_K_M+imat-greek GGUFs. Writes `<out>/gguf_token_parity.json` only; manifest.json is not touched."""
    from tokenizers import Tokenizer

    from edge_llm.compress import llamacpp_tools as lt
    from edge_llm.compress.ladder import sha256_file

    runs = args.runs_root.resolve()
    exe = lt.find_tool(args.llama_dir or runs / DEFAULT_LLAMA, "llama-tokenize")
    lines, heldout_sha = heldout_lines(args.splits_dir, args.imatrix_manifest, args.heldout_key)
    tok_path = out / "merged" / "tokenizer.json"
    tok = Tokenizer.from_file(str(tok_path))
    texts = ex.parity_texts(lines)
    n_lines = min(sum(1 for ln in lines if ln.strip()), ex.HELDOUT_LINES)
    runner = lt.LoggedRunner(out / "logs_parity")
    results = {}
    for tag, suffix in (("BF16", "-BF16.gguf"), ("Q4_K_M+imat-greek", "-Q4_K_M-imat-greek.gguf")):
        gguf = next(iter(sorted(out.glob(f"*{suffix}"))), None)
        if gguf is None:
            raise SystemExit(f"{out}: no *{suffix} to check")
        fn = gguf_ids_fn(exe, gguf, out / "logs_parity", runner, args.tokenize_timeout_s)
        rep = ex.gguf_token_parity(lambda t: tok.encode(t, add_special_tokens=False).ids, fn, texts)
        results[tag] = {"gguf": gguf.name, "gguf_sha256": sha256_file(gguf)} | rep
    doc = {
        "run_id": out.name, "ok": all(r["ok"] for r in results.values()), "results": results,
        "hf_tokenizer": {"file": str(tok_path.relative_to(out)), "sha256": sha256_file(tok_path)},
        "heldout": {"key": args.heldout_key, "sha256": heldout_sha, "lines_used": n_lines, "use": "eval only"},
        "method": "llama-tokenize --ids --no-bos on a temp file, HF encode(add_special_tokens=False); probes one call "
                  "each, the held-out lines joined by newline as one sequence (specials not parsed, as the ladder); "
                  "chatml probe with specials parsed",
        "llama_tokenize": str(exe), "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "label": "desktop CPU build check, not a phone measurement; INVENTED-corpus export, parity only",
    }  # fmt: skip
    (out / ex.PARITY_FILENAME).write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    return doc


def verify_tokens_cmd(args: argparse.Namespace) -> int:
    bad = 0
    for out in export_dirs(args):
        doc = verify_tokens(out, args)
        print(json.dumps({"run_id": doc["run_id"], "ok": doc["ok"],
                          "first_mismatch": {k: r["first_mismatch"] for k, r in doc["results"].items()}}))  # fmt: skip
        bad += not doc["ok"]
    return 1 if bad else 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.disk_report:
        return disk_report_cmd(args)
    if args.verify_tokens_only:
        return verify_tokens_cmd(args)
    try:
        ctx = prepare(args)
    except ex.ExportError as e:
        raise SystemExit(f"refused: {e}") from e
    if args.dry_run:
        plan = {"label": ctx["label"], "run_id": ctx["meta"]["run_id"], "unreviewed": ctx["meta"]["unreviewed"]}
        plan |= {"artefacts": [a.filename for a in ctx["plan"]], "out": str(ctx["out"])}
        print(json.dumps(plan, indent=2))
        return 0
    try:
        return export_run(args, ctx)
    except ex.ExportError as e:
        raise SystemExit(f"refused: {e}") from e


if __name__ == "__main__":
    raise SystemExit(main())
