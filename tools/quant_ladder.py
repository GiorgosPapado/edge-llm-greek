"""Build the quantisation ladder of one base model: HF safetensors -> BF16 GGUF -> quantised GGUFs + manifest.json.

    python tools/quant_ladder.py --model-id qwen3-0.6b --quants Q8_0,Q4_K_M --out-dir runs/quant \
        --llama-dir runs/llama.cpp/b13024-cuda/bin --llama-src runs/llama.cpp-src/b13024/llama.cpp-b13024 [--dry-run]

Expects the safetensors snapshot of the pinned revision in --model-dir (default runs/models/<model-id>) and the
llama.cpp source of the pinned tag in --llama-src (for convert_hf_to_gguf.py; the directory needs a SOURCE.txt with the
tag commit). Nothing is downloaded here. Output stays under runs/ (git-ignored). With --imatrix-text the plan also has
the imatrix variants ("greek") of the quants at or below the ladder's imatrix_from: llama-imatrix runs once on the BF16
GGUF (calibration text hash checked against the committed splits manifest) and its SHA-256, source and settings go
into each variant's record. Artefacts already in manifest.json with a matching hash are reused, not rebuilt.
Build artefacts only: a load check is not a quality result.

Provenance recorded in manifest.json: SHA-256 and size of the model dir's safetensors, config and tokenizer files
(refuses when the HF download metadata of the model dir names another commit than the registry), SHA-256 of
convert_hf_to_gguf.py, of the llama.cpp source archive (only when --llama-archive is given and matches SOURCE.txt) and
of each executable used, the converter interpreter's package versions, and the load-check command lines.
`--rehash-only` recomputes these fields for the artefacts already in manifest.json without converting anything.
An existing manifest.json is merged by artefact name, never overwritten.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


PREFLIGHT_TIMEOUT_S = 120.0
PREFLIGHT_CODE = "import torch, transformers, sentencepiece"
VERSIONS_CODE = (
    "import json, sys, importlib.metadata as m\n"
    "out = {'python': sys.version.split()[0]}\n"
    "for n in ('torch', 'transformers', 'gguf', 'numpy', 'sentencepiece'):\n"
    "    try:\n        out[n] = m.version(n)\n    except m.PackageNotFoundError:\n        out[n] = None\n"
    "print(json.dumps(out))"
)
LOAD_CHECK_PROMPT = "Hello"  # default prompt of llamacpp_tools.load_check
SOURCE_TOOLS = ("llama-quantize", "llama-imatrix", "llama-completion")
Run = Callable[[list[str], float], tuple[int, str, str]]  # (cmd, timeout) -> (returncode, stdout, stderr)


def _run_capture(cmd: list[str], timeout_s: float) -> tuple[int, str, str]:
    p = subprocess.run(cmd, capture_output=True, timeout=timeout_s, check=False)  # noqa: S603
    return p.returncode, p.stdout.decode("utf-8", "replace"), p.stderr.decode("utf-8", "replace")


def preflight(python: str | Path, run: Run = _run_capture) -> None:
    """Fail fast (SystemExit) unless `python -I` can import torch, transformers and sentencepiece."""
    cmd = [str(python), "-I", "-c", PREFLIGHT_CODE]
    try:
        code, _, err = run(cmd, PREFLIGHT_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        raise SystemExit(
            f"preflight: importing torch/transformers took over {PREFLIGHT_TIMEOUT_S:.0f}s with {python}"
        ) from None
    except OSError as e:
        raise SystemExit(
            f"preflight: cannot start {python}: {e}. Pass --python with an interpreter that has them."
        ) from e
    if code != 0:
        last = (err.strip().splitlines() or ["(no error text)"])[-1]
        raise SystemExit(
            f"preflight: `{python} -I -c '{PREFLIGHT_CODE}'` failed ({last}). Install the quant extra "
            "(pip install -e .[quant], pins in pyproject.toml) into that interpreter or pass --python."
        )


def converter_versions(python: str | Path, run: Run = _run_capture, sentencepiece_stub: bool = False) -> dict:
    """Package versions seen by `python -I`; `sentencepiece_stub` is stated by the caller, not detected."""
    code, out, err = run([str(python), "-I", "-c", VERSIONS_CODE], PREFLIGHT_TIMEOUT_S)
    if code != 0:
        raise SystemExit(f"cannot read converter package versions: {err.strip()[-200:]}")
    return {**json.loads(out), "sentencepiece_stub": sentencepiece_stub}


def _source_note(src: Path) -> dict[str, str]:
    """`key: value` lines of SOURCE.txt next to the extracted llama.cpp source."""
    note = src.parent / "SOURCE.txt"
    if not note.exists():
        raise SystemExit(
            f"{note} with a 'commit:' line is required (a note, not proof, that the source is the pinned tag)"
        )
    pairs = (ln.split(":", 1) for ln in note.read_text(encoding="utf-8").splitlines() if ":" in ln)
    return {k.strip(): v.strip() for k, v in pairs}


def _commit_from_source(src: Path) -> str:
    """Read `commit:` from SOURCE.txt. It is a note written by hand: the commit is NOT verified by this."""
    commit = _source_note(src).get("commit")
    if not commit:
        raise SystemExit(f"{src.parent / 'SOURCE.txt'} has no 'commit:' line")
    return commit


def _check_under_runs(out_dir: Path) -> Path:
    """Artefacts may only be written under <repo>/runs (git-ignored)."""
    out = out_dir.resolve()
    if not out.is_relative_to((ROOT / "runs").resolve()):
        raise SystemExit(f"--out-dir must be under {ROOT / 'runs'} (git-ignored), got {out}")
    return out


def _check_binaries(llama_dir: Path, tag: str, commit: str) -> dict[str, str]:
    """Every tool that can report a version must be the pinned build; returns tool -> reported build/commit."""
    from edge_llm.compress.toolchain import probe_llama_tool

    builds: dict[str, str] = {}
    for name in ("llama-imatrix", "llama-completion"):
        rec = probe_llama_tool(name, llama_dir, pinned_tag=tag)
        parsed = rec.get("parsed") or {}
        if not rec.get("matches_pin") or not commit.startswith(parsed.get("commit", "?")):
            raise SystemExit(f"{name} in {llama_dir} is not the pinned build {tag} ({commit[:9]}): {rec}")
        builds[name] = f"build {parsed['build']} commit {parsed['commit']}"
    builds["llama-quantize"] = "same release zip as llama-completion (no --version flag)"
    return builds


def load_check_build_label(llama_dir: Path, cmd: list[str]) -> str:
    """Which binary build ran the load check (named by its directory) and the -ngl value."""
    low = str(llama_dir).lower()
    kind = "CUDA build" if "cuda" in low else "CPU build" if "cpu" in low else "build type not named by its directory"
    return f"{kind} (directory {Path(llama_dir).parent.name}/{Path(llama_dir).name}), -ngl {cmd[cmd.index('-ngl') + 1]}"


def provenance_fields(args: argparse.Namespace, reg, versions: dict) -> dict:
    """Manifest fields about the inputs: model files, converter script, source archive, executables, packages."""
    from edge_llm.compress import llamacpp_tools as lt
    from edge_llm.compress.ladder import collect_model_provenance, sha256_file, verify_source_archive

    rel = reg.llamacpp
    script = args.llama_src / "convert_hf_to_gguf.py"
    prov = collect_model_provenance(args.model_dir, args.base_revision)
    note = _source_note(args.llama_src)
    if args.llama_archive is not None:
        member = f"llama.cpp-{rel.tag}/convert_hf_to_gguf.py"
        archive_sha, check = verify_source_archive(args.llama_archive, note.get("archive_sha256", ""), member, script)
    else:
        archive_sha, check = None, "SOURCE.txt note, not verified: no --llama-archive given"
    return {
        "model_files": prov.files, "revision_verified": prov.revision_verified, "revision_check": prov.revision_check,
        "convert_script_sha256": sha256_file(script), "llamacpp_source_archive_sha256": archive_sha,
        "llamacpp_source_check": check, "converter_env": versions,
        "tool_sha256": {n: sha256_file(lt.find_tool(args.llama_dir, n)) for n in SOURCE_TOOLS},
    }  # fmt: skip


def write_manifest(out: Path, manifest, order: list[str] | None = None) -> None:
    """Validate, merge by artefact name with an existing manifest.json (reused records are kept), and write it.

    `order` (plan file names) sorts the artefacts into plan order; names not in it keep their place at the end.
    """
    from edge_llm.compress.ladder import Manifest, merge_manifests

    path = out / "manifest.json"
    old = Manifest.model_validate_json(path.read_text(encoding="utf-8")) if path.exists() else None
    merged = merge_manifests(old, manifest)
    if order is not None:
        rank = {n: i for i, n in enumerate(order)}
        merged = merged.model_copy(
            update={"artefacts": sorted(merged.artefacts, key=lambda a: rank.get(a.name, len(rank)))}
        )
    merged.validate_complete()
    path.write_text(json.dumps(merged.model_dump(), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {path}")


def check_free_space(path: Path, min_free_gb: float) -> None:
    """Stop (SystemExit) when the caller's free space at the resolved nearest existing ancestor of `path` is below
    `min_free_gb` GB. The message names the path, volume, caller-free and total-free (GB and GiB)."""
    from edge_llm.train.export import ExportError
    from edge_llm.train.export import check_free_space as guard

    try:
        guard(path, min_free_gb)
    except ExportError as e:
        raise SystemExit(str(e)) from e


def calibration_sha256(text: Path, manifest: Path) -> str:
    """SHA-256 of the calibration text; SystemExit unless it equals `split_text_sha256` of the committed manifest."""
    from edge_llm.compress.ladder import sha256_file

    if not text.is_file():
        raise SystemExit(f"--imatrix-text {text} does not exist: nothing was built")
    expected = json.loads(manifest.read_text(encoding="utf-8")).get("split_text_sha256", {}).get(text.name)
    actual = sha256_file(text)
    if expected != actual:
        raise SystemExit(f"{text.name} SHA-256 {actual} differs from {manifest.name} split_text_sha256 {expected}")
    return actual


def existing_artefacts(out: Path) -> dict:
    """Records of manifest.json whose file is on disk with the recorded SHA-256 (these are not rebuilt)."""
    from edge_llm.compress.ladder import Manifest, sha256_file

    path = out / "manifest.json"
    if not path.exists():
        return {}
    old = Manifest.model_validate_json(path.read_text(encoding="utf-8"))
    return {a.name: a for a in old.artefacts if (out / a.name).is_file() and sha256_file(out / a.name) == a.sha256}


def recorded_imatrix(out: Path, path: Path) -> tuple[str, str] | None:
    """(imatrix_sha256, imatrix_source) of manifest.json when `path` is on disk and hashes like a recorded one."""
    from edge_llm.compress.ladder import Manifest, sha256_file

    manifest = out / "manifest.json"
    if not (manifest.exists() and path.is_file()):
        return None
    digest = sha256_file(path)
    old = Manifest.model_validate_json(manifest.read_text(encoding="utf-8"))
    for a in old.artefacts:
        if a.imatrix_sha256 == digest and a.imatrix_source:
            return digest, a.imatrix_source
    return None


def run_imatrix(args: argparse.Namespace, out: Path, bf16: Path, model_id: str, runner) -> tuple[Path, object, str]:
    """llama-imatrix on the BF16 GGUF with the calibration text; returns (file, ToolRun, SHA-256 of the file).

    Written to `<name>.dat.tmp` and renamed on success; the tmp file is deleted on any failure.
    """
    import dataclasses

    from edge_llm.bench.protocol import BackendError
    from edge_llm.compress import llamacpp_tools as lt
    from edge_llm.compress.ladder import sha256_file

    path = out / f"{model_id}-imatrix-greek.dat"
    tmp = path.with_name(path.name + ".tmp")
    try:
        run = lt.make_imatrix(args.llama_dir, bf16, args.imatrix_text, tmp, runner, ctx=args.imatrix_ctx,
                              ngl=args.imatrix_ngl, chunks=args.imatrix_chunks,
                              timeout_s=args.imatrix_timeout_s)  # fmt: skip
        if not tmp.is_file():
            raise BackendError("llama-imatrix exited without writing its output file")
        tmp.replace(path)
    except BackendError as e:
        raise BackendError(f"{e}. If the GPU is busy or out of memory, retry with --imatrix-ngl 0") from e
    finally:
        tmp.unlink(missing_ok=True)
    run = dataclasses.replace(run, cmd=[str(path) if c == str(tmp) else c for c in run.cmd])
    return path, run, sha256_file(path)


def imatrix_source_text(args: argparse.Namespace, calib_sha: str, seconds: float) -> str:
    """Manifest `imatrix_source`: corpus row, calibration text hash, chunk settings, wall time."""
    chunks = "all chunks of the text" if args.imatrix_chunks is None else f"--chunks {args.imatrix_chunks}"
    return (f"licence row corpus-greek-wikipedia-elwiki-20231101; calibration text {args.imatrix_text.name} "
            f"SHA-256 {calib_sha} (= split_text_sha256 of {args.imatrix_manifest.name}); llama-imatrix -c "
            f"{args.imatrix_ctx} -ngl {args.imatrix_ngl}, {chunks}; imatrix wall time {seconds:.1f}s, "
            "computed once on the BF16 GGUF")  # fmt: skip


def _imatrix_for_variants(args: argparse.Namespace, out: Path, bf16: Path, model_id: str, runner) -> tuple:
    """(file, ToolRun or None, SHA-256, source text): reuse the .dat when its hash is the recorded one, else compute."""
    calib = calibration_sha256(args.imatrix_text, args.imatrix_manifest)
    path = out / f"{model_id}-imatrix-greek.dat"
    kept = recorded_imatrix(out, path)
    if kept is not None:
        return path, None, kept[0], kept[1]
    path, irun, digest = run_imatrix(args, out, bf16, model_id, runner)
    return path, irun, digest, imatrix_source_text(args, calib, irun.seconds)


def build_artefacts(args: argparse.Namespace, plan, out: Path, labels: dict) -> list:
    """Convert (or reuse) BF16, make the imatrix once if the plan has variants, quantise; returns the new records."""
    from edge_llm.compress import llamacpp_tools as lt
    from edge_llm.compress.ladder import NO_IMATRIX, ArtefactRecord, sha256_file, shorten_cmd

    runner = lt.LoggedRunner(out / "logs")
    done, records = existing_artefacts(out), []

    def add(art, runs, **kw) -> Path:
        path = out / art.filename
        records.append(ArtefactRecord(
            name=art.filename, quant=art.quant, imatrix_id=art.imatrix_id, sha256=sha256_file(path),
            size_bytes=path.stat().st_size, commands=[shorten_cmd(r.cmd, labels) for r in runs],
            tool_seconds=round(runs[-1].seconds, 1), warnings=[w for r in runs for w in r.warnings], **kw))  # fmt: skip
        return path

    bf16 = plan.artefacts[0]
    bf16_path = out / bf16.filename
    if bf16.filename not in done:
        check_free_space(out, args.min_free_gb)
        add(bf16, [lt.convert_to_gguf(Path(args.python), args.llama_src / "convert_hf_to_gguf.py", args.model_dir,
                                      bf16_path, runner)])  # fmt: skip
    imat = None
    for art in plan.artefacts[1:]:
        if art.filename in done:
            continue
        check_free_space(out, args.min_free_gb)
        runs, kw = [], {}
        if art.imatrix_id != NO_IMATRIX:
            if imat is None:
                imat = _imatrix_for_variants(args, out, bf16_path, plan.base.id, runner)
            runs = [imat[1]] if imat[1] is not None else []
            kw = {"imatrix_sha256": imat[2], "imatrix_source": imat[3]}
        runs.append(lt.quantize(args.llama_dir, bf16_path, out / art.filename, art.quant, runner,
                                imatrix=imat[0] if kw else None))  # fmt: skip
        add(art, runs, **kw)
    return records


def build(args: argparse.Namespace, reg, plan) -> int:
    """Convert, quantise (with imatrix where planned), hash, optionally load-check, and write the manifest."""
    from edge_llm.compress import llamacpp_tools as lt
    from edge_llm.compress.ladder import Manifest, detect_script, shorten_cmd

    out = _check_under_runs(args.out_dir)
    if args.imatrix_text is not None:  # fail before the BF16 conversion, not after it
        calibration_sha256(args.imatrix_text, args.imatrix_manifest)
    out.mkdir(parents=True, exist_ok=True)
    rel = reg.llamacpp
    builds = _check_binaries(args.llama_dir, rel.tag, rel.tag_commit or "")
    if _commit_from_source(args.llama_src) != rel.tag_commit:
        raise SystemExit("llama.cpp source commit (SOURCE.txt note) does not match the registry tag_commit")
    args.base_revision = plan.base.revision
    prov = provenance_fields(args, reg, converter_versions(args.python, sentencepiece_stub=args.sentencepiece_stub))
    labels = {"out": out, "model": args.model_dir, "llama": args.llama_dir, "src": args.llama_src, "repo": ROOT}
    records = build_artefacts(args, plan, out, labels)
    runner = lt.LoggedRunner(out / "logs_loadcheck")
    for rec in records:
        chk = lt.load_check(args.llama_dir, out / rec.name, runner, prompt=LOAD_CHECK_PROMPT)
        rec.load_check = chk.stdout.strip()[:200]
        rec.load_check_command = shorten_cmd(chk.cmd, labels)
        rec.load_check_prompt = LOAD_CHECK_PROMPT
        rec.load_check_script = detect_script(rec.load_check)
        rec.load_check_build = load_check_build_label(args.llama_dir, chk.cmd)
    manifest = Manifest(
        model_id=plan.base.id, base_hf_repo=plan.base.hf_repo, base_revision=plan.base.revision,
        licence_register_id=plan.base.licence_register_id, llamacpp_tag=rel.tag, llamacpp_commit=rel.tag_commit or "",
        llamacpp_commit_source="registry tag_commit (release API); llama-completion/-imatrix report it",
        convert_script_source=f"GitHub source archive of tag {rel.tag}, commit {_commit_from_source(args.llama_src)}",
        tool_builds=builds, python_gguf="gguf-py of the llama.cpp source (convert script prepends it to sys.path)",
        created=datetime.now(timezone.utc).isoformat(timespec="seconds"), artefacts=records, **prov)  # fmt: skip
    write_manifest(out, manifest, order=[a.filename for a in plan.artefacts])
    return 0


def rehash(args: argparse.Namespace, reg, plan) -> int:
    """Recompute the provenance fields of the existing manifest.json without converting or quantising anything.

    Artefact hashes and sizes must still match the files; the load-check command lines are rebuilt from the code
    (the runs themselves are not repeated) and the manifest says so in `provenance_note`.
    """
    from edge_llm.compress import llamacpp_tools as lt
    from edge_llm.compress.ladder import Manifest, detect_script, sha256_file, shorten_cmd

    out = _check_under_runs(args.out_dir)
    old = Manifest.model_validate_json((out / "manifest.json").read_text(encoding="utf-8"))
    if old.model_id != plan.base.id or old.base_revision != plan.base.revision:
        raise SystemExit("manifest.json is for another model or revision than --model-id")
    labels = {"out": out, "model": args.model_dir, "llama": args.llama_dir, "src": args.llama_src, "repo": ROOT}
    for a in old.artefacts:
        if sha256_file(out / a.name) != a.sha256 or (out / a.name).stat().st_size != a.size_bytes:
            raise SystemExit(f"{a.name} no longer matches the manifest hash: refusing to rehash")
        cmd = lt.load_check_cmd(lt.find_tool(args.llama_dir, "llama-completion"), out / a.name, LOAD_CHECK_PROMPT)
        a.load_check_command = shorten_cmd(cmd, labels)
        a.load_check_prompt = LOAD_CHECK_PROMPT
        a.load_check_script = detect_script(a.load_check or "")
        a.load_check_build = load_check_build_label(args.llama_dir, cmd)
    args.base_revision = plan.base.revision
    versions = converter_versions(args.python, sentencepiece_stub=args.sentencepiece_stub)
    new = old.model_copy(update={
        **provenance_fields(args, reg, versions),
        "provenance_note": (f"provenance fields recomputed {datetime.now(timezone.utc).date()} by --rehash-only from "
            "the "
            "files on disk, not captured during the build; load-check command lines, prompt and build are "
            "reconstructed from the code defaults and the --llama-dir given then, the runs were not repeated"),
    })  # fmt: skip
    new.validate_complete()
    (out / "manifest.json").write_text(json.dumps(new.model_dump(), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"rehashed {out / 'manifest.json'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, print the plan (--dry-run), rehash, or build."""
    from edge_llm.compress.ladder import plan_ladder
    from edge_llm.compress.registry import load_compression_registry

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--quants", default=None, help="comma list, default: the whole ladder of the model")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "quant")
    ap.add_argument("--llama-dir", type=Path, required=True, help="directory with llama-quantize/-imatrix/-completion")
    ap.add_argument("--llama-src", type=Path, default=None, help="extracted llama.cpp source of the pinned tag")
    ap.add_argument(
        "--llama-archive", type=Path, default=None, help="source zip of the tag, to verify against SOURCE.txt"
    )
    ap.add_argument("--model-dir", type=Path, default=None, help="safetensors snapshot (default runs/models/<id>)")
    ap.add_argument("--python", default=sys.executable, help="interpreter with torch/transformers for the converter")
    ap.add_argument("--imatrix-text", type=Path, default=None, help="calibration text: also build imatrix variants")
    ap.add_argument(
        "--imatrix-manifest", type=Path, default=ROOT / "data/eval/corpora/greek_wikipedia_splits.manifest.json"
    )
    ap.add_argument("--imatrix-ngl", type=int, default=99, help="layers offloaded by llama-imatrix (CUDA build)")
    ap.add_argument("--imatrix-ctx", type=int, default=512)
    ap.add_argument("--imatrix-timeout-s", type=float, default=10800.0, help="llama-imatrix timeout (s)")
    ap.add_argument("--imatrix-chunks", type=int, default=None, help="default: the whole text")
    ap.add_argument("--min-free-gb", type=float, default=15.0, help="stop when the disk has less free space")
    ap.add_argument("--dry-run", action="store_true", help="print the plan, run nothing")
    ap.add_argument("--rehash-only", action="store_true", help="recompute provenance fields of manifest.json only")
    ap.add_argument("--sentencepiece-stub", action="store_true", help="with --rehash-only: the first run used a stub")
    args = ap.parse_args(argv)
    args.model_dir = args.model_dir or ROOT / "runs" / "models" / args.model_id

    reg = load_compression_registry(ROOT / "data/registry/compression.yaml")
    quants = args.quants.split(",") if args.quants else None
    plan = plan_ladder(reg, args.model_id, quants, ["greek"] if args.imatrix_text else None)
    if args.dry_run:
        print(json.dumps({"model": plan.base.id, "revision": plan.base.revision,
                          "artefacts": [a.filename for a in plan.artefacts]}, indent=2))  # fmt: skip
        return 0
    if args.llama_src is None:
        raise SystemExit("--llama-src is required unless --dry-run")
    if args.rehash_only:
        return rehash(args, reg, plan)
    preflight(args.python)
    return build(args, reg, plan)


if __name__ == "__main__":
    raise SystemExit(main())
