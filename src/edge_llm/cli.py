"""Command line entry point: `python -m edge_llm.cli <command>`."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def cmd_licences(args: argparse.Namespace) -> int:
    """Validate the licence register and render docs/LICENCE_REGISTER.md. Non-zero exit on any error."""
    from edge_llm.licences.register import check_ship_candidates, load_register, render_markdown

    rows = load_register(Path(args.register))
    errors = check_ship_candidates(rows, date.today())
    Path(args.out).write_text(render_markdown(rows), encoding="utf-8")
    unverified = sum(r.status == "unverified" for r in rows)
    print(f"{len(rows)} rows, {unverified} unverified, rendered {args.out}")
    for e in errors:
        print("ERROR:", e, file=sys.stderr)
    return 1 if errors else 0


def _meta(kind: str, **over: object) -> dict[str, object]:
    """Base metadata from the host; callers override fields. Host is a laptop, never a phone."""
    from edge_llm.common.env import git_sha, hardware_info, today_iso

    hw = hardware_info()
    meta: dict[str, object] = {
        "device": hw["device"], "soc": hw["soc"], "os": hw["os"], "ram_gb": hw["ram_gb"],
        "date": today_iso(), "git_sha": git_sha(), "measurement_kind": kind,
    }  # fmt: skip
    meta.update(over)
    return meta


def _sha256(path: Path) -> str:
    """Streaming SHA-256 of a file (model identity when no HF revision exists)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _bench_and_write(factory, args, kind: str, runtime: str, version: str, model: str, rev: str, quant: str,
                     out_dir: Path, extra_caveats: list[str]) -> int:  # noqa: ANN001
    """Run the protocol and write a report with the mandatory metadata."""
    from edge_llm.bench.runner import run_bench
    from edge_llm.common.report import write_results

    lengths = [int(x) for x in args.prompt_lengths.split(",")]
    res = run_bench(factory, lengths, args.gen, args.warmup, args.repeats, args.launches)
    meta = _meta(kind, runtime=runtime, runtime_version=version, model=model, model_revision=rev, quant=quant,
                 ctx=max(lengths) + args.gen, threads=args.threads, prompt_length=",".join(map(str, lengths)),
                 run_count=f"{args.launches} launches x {args.repeats} repeats (+{args.warmup} warmup)")  # fmt: skip
    caveats = extra_caveats + res["warnings"]
    j, m = write_results(out_dir / f"{meta['date']}-{meta['device']}-{kind}", res, meta, caveats)
    print(f"wrote {j} and {m}")
    return 0


def cmd_bench_desktop(args: argparse.Namespace) -> int:
    """Desktop PROXY benchmark with llama-bench on one GGUF. Report is labelled as a desktop proxy."""
    from edge_llm.bench.backends.llamacpp import LlamaCppBackend, LlamaCppConfig

    model = Path(args.model)
    if not model.is_file():
        print(f"ERROR: model file not found: {model}", file=sys.stderr)
        return 2
    cfg = LlamaCppConfig(Path(args.llama_bench), model, args.release, args.threads)
    caveats = [
        "llama-bench uses synthetic tokens: prompts are not Greek-shaped on this path.",
        "decode is measured from an empty context (optimistic vs decode after a long prompt).",
        "peak RSS is sampled every ~50 ms and may miss short spikes.",
        f"threads fixed at {args.threads}; desktop proxy only, never quote as a phone number.",
    ]
    return _bench_and_write(lambda: LlamaCppBackend(cfg), args, "desktop_proxy", "llama.cpp (llama-bench)",
                            args.release, model.name, "sha256:" + _sha256(model), args.quant, Path(args.out),
                            caveats)  # fmt: skip


def _toy_tokenizer(text: str) -> list[str]:
    """Character-pair tokenizer used only by smoke (NOT a real tokenizer)."""
    t = text.replace(" ", "")
    return [t[i : i + 2] for i in range(0, len(t), 2)]


def cmd_fertility(args: argparse.Namespace) -> int:
    """Tokenizer fertility on the small authored sample; needs network + `hf` extra and a pinned revision."""
    from edge_llm.common.report import write_results
    from edge_llm.text.fertility import fertility_report, load_hf_tokenizer

    if not args.tokenizer or not args.revision:
        print("ERROR: --tokenizer and --revision (commit sha) are required", file=sys.stderr)
        return 2
    sample = json.loads(Path(args.sample).read_text(encoding="utf-8"))
    tok = load_hf_tokenizer(args.tokenizer, args.revision)
    res = fertility_report(tok, sample["pairs"], args.ctx)
    meta = _meta("desktop_proxy", runtime="transformers tokenizer", runtime_version="see env", model=args.tokenizer,
                 model_revision=args.revision, quant="n/a", ctx=args.ctx, threads="n/a",
                 prompt_length="n/a", run_count=1)  # fmt: skip
    caveats = [f"sample: {len(sample['pairs'])} authored sentence pairs, not a public corpus; not representative."]
    write_results(Path(args.out) / f"{meta['date']}-fertility-{args.tokenizer.replace('/', '_')}", res, meta, caveats)
    return 0


def cmd_smoke(args: argparse.Namespace) -> int:
    """Whole harness on the FAKE backend and a toy tokenizer. Writes to runs/smoke, never to results/."""
    from edge_llm.bench.backends.fake import FakeBackend
    from edge_llm.common.report import write_results

    out = Path(args.out)
    args.prompt_lengths, args.gen, args.warmup, args.repeats, args.launches, args.threads = "64,128", 16, 2, 5, 3, 4
    seeds = iter(range(100))
    rc = _bench_and_write(lambda: FakeBackend(seed=next(seeds)), args, "stub_backend", "fake", "fake-0", "fake-model",
                          "none", "none", out, ["Simulated numbers. Nothing was measured."])  # fmt: skip
    sample = json.loads((ROOT / "data/fertility/sample_el_en.json").read_text(encoding="utf-8"))
    from edge_llm.text.fertility import fertility_report

    res = fertility_report(_toy_tokenizer, sample["pairs"], 2048)
    meta = _meta("stub_backend", runtime="toy", runtime_version="none", model="toy-char-pairs", model_revision="none",
                 quant="n/a", ctx=2048, threads="n/a", prompt_length="n/a", run_count=1)  # fmt: skip
    write_results(out / f"{meta['date']}-fertility-smoke", res, meta, ["Toy tokenizer, not a real one."])
    print("smoke ok")
    return rc


STUB_KIND = "stub_backend"


def _refuse_stub_in_results(kind: str, out: Path) -> bool:
    """Stub / fake data must never land under results/ (committed evidence). True means refuse."""
    if kind != STUB_KIND:
        return False
    try:
        out.resolve().relative_to((ROOT / "results").resolve())
    except ValueError:
        return False
    print(f"ERROR: measurement_kind={STUB_KIND} data must not be written under results/ ({out}); use runs/",
          file=sys.stderr)
    return True


def cmd_sustained(args: argparse.Namespace) -> int:
    """10-minute sustained Q&A run. Only the FAKE backend exists today; it runs on a simulated clock."""
    if args.backend != "fake":
        print(f"ERROR: sustained --backend {args.backend}: not implemented (needs a device runner, P2)",
              file=sys.stderr)
        return 3
    from edge_llm.bench.backends.fake import FakeBackend
    from edge_llm.bench.protocol import DecodeResult, PrefillResult
    from edge_llm.bench.sustained import run_sustained
    from edge_llm.common.report import write_results

    out = Path(args.out)
    if _refuse_stub_in_results(STUB_KIND, out):
        return 2

    class _Clock:
        t = 0.0

        def __call__(self) -> float:
            return self.t

    clock = _Clock()

    class _Sim(FakeBackend):
        """Fake backend that advances the simulated clock by its simulated timings; decode slows over time."""

        def prefill(self, n: int) -> PrefillResult:
            r = super().prefill(n)
            clock.t += r.seconds
            return r

        def decode(self, n: int) -> DecodeResult:
            r = super().decode(n)
            sec = r.seconds * (1.0 + args.fake_throttle * min(clock.t / args.duration, 1.0))
            clock.t += sec
            return DecodeResult(n, sec)

    backend = _Sim(seed=0)
    try:
        res = run_sustained(backend, clock, lambda: {"battery_temp_c": "simulated", "thermal_status": "simulated"},
                            args.duration, args.window, args.prompt_tokens, args.gen)
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    finally:
        backend.close()
    meta = _meta(STUB_KIND, runtime="fake", runtime_version="fake-0", model="fake-model", model_revision="none",
                 quant="none", ctx=args.prompt_tokens + args.gen, threads="n/a", prompt_length=args.prompt_tokens,
                 run_count=1)  # fmt: skip
    caveats = ["Simulated numbers on a simulated clock. Nothing was measured.", *res["warnings"]]
    j, m = write_results(out / f"{meta['date']}-sustained-stub", res, meta, caveats)
    print(f"wrote {j} and {m}")
    return 0


def cmd_predictor(args: argparse.Namespace) -> int:
    """Fit per-device predictors and select per tier from a measurements JSON. Refuses without full metadata."""
    from edge_llm.common.report import MetadataError, validate_metadata
    from edge_llm.predictor.fit import (
        InsufficientDataError,
        Measurement,
        cross_validate_all,
        fit_predictors,
        write_fit_report,
    )
    from edge_llm.predictor.select import Budget, Candidate, Tier, select_per_tier, write_selection_report

    path = Path(args.measurements)
    if not path.is_file():
        print(f"ERROR: measurements file not found: {path}", file=sys.stderr)
        return 2
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        meta = data["metadata"]
        validate_metadata(meta)
        rows = [Measurement(**r) for r in data["measurements"]]
        candidates = [Candidate(**c) for c in data.get("candidates", [])]
        tiers = [Tier(**t) for t in data.get("tiers", [])]
        budget = Budget(**data.get("budget", {}))
    except (MetadataError, KeyError, TypeError, ValueError, json.JSONDecodeError) as e:
        print(f"ERROR: bad measurements file ({type(e).__name__}): {e}", file=sys.stderr)
        return 2
    kind = str(meta["measurement_kind"])
    out = Path(args.out)
    if _refuse_stub_in_results(kind, out):
        return 2
    try:
        predictors = fit_predictors(rows, args.alpha)
    except InsufficientDataError as e:
        print(f"ERROR: cannot fit: {e}", file=sys.stderr)
        return 2
    extra = [f"Input file: {path.name}."]
    if kind == STUB_KIND:
        extra.append("STUB / synthetic input: the fit and selection below describe fake data, not hardware.")
    elif kind == "desktop_proxy":
        extra.append("Desktop proxy input: selections do not apply to phones.")
    stem = f"{meta['date']}-predictor-{kind}"
    j1, _ = write_fit_report(out / f"{stem}-fit", cross_validate_all(rows, args.alpha), meta, extra)
    print(f"wrote {j1}")
    if tiers and candidates:
        sels = select_per_tier(candidates, tiers, predictors, budget, safety_margin=args.safety_margin)
        j2, _ = write_selection_report(out / f"{stem}-selection", sels, budget, args.safety_margin, meta, extra)
        print(f"wrote {j2}")
        for s in sels:
            print(f"tier {s.tier}: {'chosen ' + str(s.chosen) if s.feasible else 'NOT FEASIBLE'} ({s.reason})")
    else:
        print("no candidates/tiers in the file: fit report only")
    return 0


def cmd_export_catalog(args: argparse.Namespace) -> int:
    """Fit predictors from a measurements JSON and export the catalog JSON the Dart Recommender reads."""
    from edge_llm.common.report import MetadataError, validate_metadata
    from edge_llm.predictor.export import ExportError, build_catalog, count_base_models, write_catalog
    from edge_llm.predictor.fit import InsufficientDataError, Measurement, fit_predictors
    from edge_llm.predictor.select import Budget, Candidate, Tier

    path = Path(args.measurements)
    if not path.is_file():
        print(f"ERROR: measurements file not found: {path}", file=sys.stderr)
        return 2
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        meta = dict(data["metadata"])
        validate_metadata(meta)
        meta.setdefault("fit_date", meta["date"])
        rows = [Measurement(**r) for r in data["measurements"]]
        raw = [dict(c) for c in data["candidates"]]
        quants = {c["name"]: str(c.pop("quant", "")) for c in raw}
        candidates = [Candidate(**c) for c in raw]
        tiers = [Tier(**t) for t in data["tiers"]]
        budget = Budget(**data.get("budget", {}))
        predictors = fit_predictors(rows, args.alpha)
        cat = build_catalog(predictors, candidates, tiers, budget, quants=quants, metadata=meta,
                            n_base_models=count_base_models(rows))  # fmt: skip
    except (MetadataError, ExportError, InsufficientDataError, KeyError, TypeError, ValueError) as e:
        print(f"ERROR: cannot export ({type(e).__name__}): {e}", file=sys.stderr)
        return 2
    print(f"wrote {write_catalog(Path(args.out), cat)} (synthetic={cat['synthetic']})")
    return 0


def _not_implemented(name: str) -> int:
    """Placeholder that fails loudly rather than pretending to evaluate anything."""
    print(f"ERROR: `{name}` is not implemented yet; no result was produced.", file=sys.stderr)
    return 3


def cmd_retrieval_eval(args: argparse.Namespace) -> int:
    """Placeholder: retrieval evaluation CLI is not wired yet."""
    return _not_implemented("retrieval-eval")


def cmd_eval(args: argparse.Namespace) -> int:
    """Placeholder: answer-quality evaluation CLI is not wired yet."""
    return _not_implemented("eval")


def cmd_build_index(args: argparse.Namespace) -> int:
    """Build a retrieval bundle (chunks, BM25, vectors, mobile files) from a corpus directory with a local embedder."""
    from edge_llm.rag import embedders as emb
    from edge_llm.rag.build import build_index

    spec = emb.load_specs().get(args.embedder)
    if spec is None or not spec.evaluated:
        why = "unknown embedder" if spec is None else spec.status
        print(f"ERROR: embedder {args.embedder!r} cannot be used: {why}", file=sys.stderr)
        return 2
    model_dir = Path(args.model_dir) if args.model_dir else ROOT / "models" / "embed" / spec.id
    if not model_dir.is_dir():
        print(f"ERROR: {model_dir} missing; download revision {spec.revision} first", file=sys.stderr)
        return 2
    if args.backend == "torch_fp32":
        encoder = emb.torch_encoder(model_dir, spec.max_length, args.threads)
    else:
        onnx = Path(args.onnx) if args.onnx else None
        if onnx is None or not onnx.is_file():
            print("ERROR: --onnx <model.onnx> is required for an onnx backend", file=sys.stderr)
            return 2
        encoder = emb.onnx_encoder(onnx, model_dir, spec.max_length, args.threads)
    embedder = emb.embedder_from_spec(spec, encoder)
    bundle = build_index(
        Path(args.corpus), Path(args.out), embedder, spec.id, spec.revision, args.dtype, args.chunk_size, args.overlap
    )
    print(f"wrote bundle to {args.out}: {bundle.manifest.n_chunks} chunks, dim {bundle.manifest.dim}, {args.dtype}")
    return 0


def cmd_embedder_study(args: argparse.Namespace) -> int:
    """Run tools/embedder_study.py (synthetic corpus, desktop proxy) in a subprocess with a timeout."""
    import subprocess

    cmd = [sys.executable, str(ROOT / "tools" / "embedder_study.py"), "--embedders", args.embedders,
           "--out-dir", args.out]  # fmt: skip
    return subprocess.run(cmd, timeout=4 * 3600, check=False).returncode


def cmd_gate_calibration(args: argparse.Namespace) -> int:
    """Run tools/gate_calibration.py (invented corpus, desktop proxy) in a subprocess with a timeout."""
    import subprocess

    cmd = [sys.executable, str(ROOT / "tools" / "gate_calibration.py"), "--out-dir", args.out,
           "--n-boot", str(args.n_boot), "--max-frr", str(args.max_frr)]  # fmt: skip
    if args.dev_only:
        cmd.append("--dev-only")
    return subprocess.run(cmd, timeout=3600, check=False).returncode


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser with one sub-command per make target."""
    p = argparse.ArgumentParser(prog="edge-llm")
    sub = p.add_subparsers(dest="command", required=True)
    lic = sub.add_parser("licences", help="validate + render the licence register")
    lic.add_argument("--register", default=str(ROOT / "data/registry/licences.yaml"))
    lic.add_argument("--out", default=str(ROOT / "docs/LICENCE_REGISTER.md"))
    lic.set_defaults(func=cmd_licences)
    def common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--prompt-lengths", default="256,1024,2048,4096")
        sp.add_argument("--gen", type=int, default=128)
        sp.add_argument("--warmup", type=int, default=2)
        sp.add_argument("--repeats", type=int, default=5)
        sp.add_argument("--launches", type=int, default=3)
        sp.add_argument("--threads", type=int, default=4)

    bd = sub.add_parser("bench-desktop", help="desktop proxy benchmark with llama-bench")
    bd.add_argument("--backend", choices=["llamacpp"], default="llamacpp")
    bd.add_argument("--model", required=True)
    bd.add_argument("--llama-bench", required=True)
    bd.add_argument("--release", required=True, help="pinned llama.cpp release tag/commit")
    bd.add_argument("--quant", default="unknown")
    bd.add_argument("--out", default=str(ROOT / "results/bench"))
    common(bd)
    bd.set_defaults(func=cmd_bench_desktop)
    fe = sub.add_parser("fertility", help="tokenizer fertility on the sample (network, pinned revision)")
    fe.add_argument("--tokenizer", default="")
    fe.add_argument("--revision", default="")
    fe.add_argument("--ctx", type=int, default=2048)
    fe.add_argument("--sample", default=str(ROOT / "data/fertility/sample_el_en.json"))
    fe.add_argument("--out", default=str(ROOT / "results/fertility"))
    fe.set_defaults(func=cmd_fertility)
    sm = sub.add_parser("smoke", help="harness on the fake backend")
    sm.add_argument("--out", default=str(ROOT / "runs/smoke"))
    sm.set_defaults(func=cmd_smoke)
    su = sub.add_parser("sustained", help="10-min sustained Q&A run (fake backend only for now)")
    su.add_argument("--backend", choices=["fake", "llamacpp"], default="fake")
    su.add_argument("--duration", type=float, default=600.0)
    su.add_argument("--window", type=float, default=30.0)
    su.add_argument("--prompt-tokens", type=int, default=512)
    su.add_argument("--gen", type=int, default=128)
    su.add_argument("--fake-throttle", type=float, default=0.5, help="simulated slowdown by the end of the run")
    su.add_argument("--out", default=str(ROOT / "runs/sustained"))
    su.set_defaults(func=cmd_sustained)
    pr = sub.add_parser("predictor", help="fit + select from a measurements JSON (needs full metadata)")
    pr.add_argument("--measurements", required=True)
    pr.add_argument("--alpha", type=float, default=1.0)
    pr.add_argument("--safety-margin", type=float, default=1.2)
    pr.add_argument("--out", default=str(ROOT / "runs/predictor"))
    pr.set_defaults(func=cmd_predictor)
    ec = sub.add_parser("export-catalog", help="export fitted predictors + candidates as the app catalog JSON")
    ec.add_argument("--measurements", required=True)
    ec.add_argument("--alpha", type=float, default=1.0)
    ec.add_argument("--out", default=str(ROOT / "runs/catalog/catalog.json"))
    ec.set_defaults(func=cmd_export_catalog)
    sub.add_parser("retrieval-eval", help="NOT IMPLEMENTED: fails loudly").set_defaults(func=cmd_retrieval_eval)
    sub.add_parser("eval", help="NOT IMPLEMENTED: fails loudly").set_defaults(func=cmd_eval)
    bi = sub.add_parser("build-index", help="corpus dir (.txt/.md/.jsonl) -> chunked, embedded retrieval bundle")
    bi.add_argument("--corpus", required=True)
    bi.add_argument("--out", required=True)
    bi.add_argument("--embedder", default="multilingual-e5-small")
    bi.add_argument("--model-dir", default="", help="default models/embed/<embedder>")
    bi.add_argument("--backend", choices=["torch_fp32", "onnx"], default="torch_fp32")
    bi.add_argument("--onnx", default="", help="path to an exported fp32 or int8 model.onnx (backend onnx)")
    bi.add_argument("--dtype", choices=["fp32", "int8"], default="fp32", help="stored vector dtype (mobile export)")
    bi.add_argument("--chunk-size", type=int, default=900)
    bi.add_argument("--overlap", type=int, default=120)
    bi.add_argument("--threads", type=int, default=4)
    bi.set_defaults(func=cmd_build_index)
    es = sub.add_parser("embedder-study", help="embedder x backend retrieval/latency study (needs the `embed` extra)")
    es.add_argument("--embedders", default="multilingual-e5-small,bge-m3")
    es.add_argument("--out", default=str(ROOT / "results/rag"))
    es.set_defaults(func=cmd_embedder_study)
    gc = sub.add_parser("gate-calibration", help="not-found gate score study on the invented corpus (needs `embed`)")
    gc.add_argument("--out", default=str(ROOT / "results/rag"))
    gc.add_argument("--n-boot", type=int, default=2000)
    gc.add_argument("--max-frr", type=float, default=0.05)
    gc.add_argument("--dev-only", action="store_true", help="do not touch the test split; write under runs/ only")
    gc.set_defaults(func=cmd_gate_calibration)
    return p


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and dispatch."""
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
