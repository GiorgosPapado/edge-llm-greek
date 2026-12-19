"""KV cache type x context grid (phase C5), desktop only. Thin driver over src/edge_llm/compress/kv_grid.py.

    python tools/kv_grid.py plan   --llama-dir runs/llama.cpp/b13024-cuda/bin
    python tools/kv_grid.py run    --llama-dir runs/llama.cpp/b13024-cuda/bin --device CUDA0 [--ngl 99]
    python tools/kv_grid.py report --llama-dir runs/llama.cpp/b13024-cuda/bin --device CUDA0

For every manifest (default: runs/quant/manifest.json and runs/quant/*/manifest.json) and every --config (default
Q8_0 and Q4_K_M+imat-greek: the plan's rungs until C4c freezes the configs; pass the frozen ones with --config):
  * perplexity of the held-out text (leading slice, the same ~--token-budget tokens at every ctx) for KV type
    {f16, q8_0, q4_0} x ctx {512, 2048, 4096} (registry kv_grid), flash attention ON for every cell;
  * task eval (dev split of the invented v1 set, via the C4a llama-server backend) at ctx 4096 for each KV type;
  * the KV buffer MiB parsed from the llama.cpp log next to the formula estimate.
A cell whose log shows another K/V type, or flash attention not enabled, is an error, not a result.

`plan` touches no GPU or weights. `run` is resumable: every finished cell is written at once to
<work-dir>/kv_grid_results.json (atomic), keyed by artefact SHA-256, ctx, K/V types, flash-attn, llama.cpp commit,
binary SHA-256, code version (git sha + `-dirty`), device and ngl; a re-run skips cells whose key still matches.
`report` writes results/compression/kv_grid.{json,md} from the recorded cells only (missing cells are listed).
All rows are "desktop proxy, not a phone measurement"; llama.cpp's KV types are not necessarily what the app's
llamadart exposes (Q5 of the parent plan). Everything runs under runs/ and every subprocess has a timeout.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

PPL_TIMEOUT_S = 3600.0
HELDOUT_KEY = "heldout_wikipedia_shard2"
SPLITS_MANIFEST = ROOT / "data/eval/corpora/greek_wikipedia_splits.manifest.json"
EVAL_DIR = ROOT / "data/eval/synthetic_retrieval_v1"
OUT_BASE = ROOT / "results/compression/kv_grid"
DEFAULT_CONFIGS = ("Q8_0", "Q4_K_M+imat-greek")
TOKEN_BUDGET = 76800  # 150 windows of 512, the ladder's held-out slice
PARTIAL_EVERY = 10
# Unmeasured guesses used only by `plan` for the runtime estimate; the plan's own figure is about 1.5 h.
GUESS_PPL_CELL_MIN = 1.5
GUESS_TASK_CELL_MIN = 8.0


def _fail(msg: str) -> SystemExit:
    return SystemExit(msg)


# ----------------------------------------------------------------------------- inputs


def find_manifests(given: list[Path] | None) -> list[Path]:
    paths = given or sorted(
        {*(ROOT / "runs/quant").glob("manifest.json"), *(ROOT / "runs/quant").glob("*/manifest.json")}
    )
    if not paths:
        raise _fail("no manifest found: pass --manifest runs/quant/manifest.json (built by tools/quant_ladder.py)")
    return paths


def load_manifest(path: Path):
    from edge_llm.compress.ladder import Manifest

    if not path.is_file():
        raise _fail(f"manifest {path} not found")
    return Manifest.model_validate_json(path.read_text(encoding="utf-8"))


def pick_artefact(man, config: str):
    """The manifest artefact named by `QUANT` or `QUANT+imat-ID`; SystemExit lists what exists."""
    quant, _, imat = config.partition("+imat-")
    want = imat or "none"
    for a in man.artefacts:
        if a.quant == quant and a.imatrix_id == want:
            return a
    have = ", ".join(a.name for a in man.artefacts)
    raise _fail(f"{man.model_id}: no artefact for config {config!r} (have: {have})")


def verify_artefact(man, art, directory: Path) -> Path:
    from edge_llm.compress.ladder import sha256_file

    p = directory / art.name
    if not p.is_file():
        raise _fail(f"{p} not found")
    if p.stat().st_size != art.size_bytes or sha256_file(p) != art.sha256:
        raise _fail(f"{art.name} differs from the manifest (size or SHA-256): refusing to evaluate")
    return p


def heldout_text(splits_dir: Path, key: str, split_manifest: dict) -> Path:
    from edge_llm.compress.ladder import sha256_file

    expected = split_manifest["split_text_sha256"].get(f"{key}.txt")
    path = splits_dir / f"{key}.txt"
    if expected is None:
        raise _fail(f"{key}.txt is not in the split manifest")
    if not path.is_file():
        raise _fail(f"held-out text {path} not found (fetch it with tools/fetch_greek_text.py)")
    if sha256_file(path) != expected:
        raise _fail(f"{path.name} does not match the SHA-256 in the split manifest")
    return path


def kv_geometry(model_dir: Path) -> dict[str, int]:
    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        raise _fail(f"{cfg_path} not found (pass --model-dir): needed for the KV estimate")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    return {
        "n_layers": cfg["num_hidden_layers"], "n_kv_heads": cfg["num_key_value_heads"],
        "head_dim": cfg.get("head_dim", cfg["hidden_size"] // cfg["num_attention_heads"]),
    }  # fmt: skip


# ----------------------------------------------------------------------------- device and subprocess


def resolve_device(device: str | None, ngl: int) -> tuple[str | None, str]:
    """Validated `--device` value (None for CPU) and a human label. Explicit: -ngl > 0 needs --device CUDA<n>."""
    from edge_llm.compress.llama_server import list_gpus, validate_device

    gpus = list_gpus() if ngl > 0 else []
    chosen = validate_device(device, ngl, gpus)
    if chosen is None:
        return None, "CPU (-ngl 0)"
    return chosen, f"GPU {gpus[int(chosen[4:])]} ({chosen}, -ngl {ngl})"


def run_tool(cmd: list[str], timeout_s: float, log_dir: Path, tag: str) -> tuple[str, str, float]:
    """Run `cmd` with a timeout; save and return (stdout, stderr, seconds). SystemExit on timeout / non-zero exit."""
    log_dir.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    try:
        p = subprocess.run(cmd, capture_output=True, timeout=timeout_s, stdin=subprocess.DEVNULL, check=False)  # noqa: S603
    except subprocess.TimeoutExpired as e:
        for suffix, data in (("out", e.stdout), ("err", e.stderr)):
            text = data.decode("utf-8", "replace") if isinstance(data, bytes) else (data or "")
            (log_dir / f"{tag}.{suffix}.log").write_text(text, encoding="utf-8")
        raise _fail(f"{tag}: timeout after {timeout_s:.0f}s (partial logs in {log_dir})") from None
    out, err = p.stdout.decode("utf-8", "replace"), p.stderr.decode("utf-8", "replace")
    (log_dir / f"{tag}.out.log").write_text(out, encoding="utf-8")
    (log_dir / f"{tag}.err.log").write_text(err, encoding="utf-8")
    if p.returncode != 0:
        raise _fail(f"{tag}: {Path(cmd[0]).name} exited {p.returncode}: {err.strip()[-300:]}")
    return out, err, time.monotonic() - start


# ----------------------------------------------------------------------------- session


class Session:
    """Everything one invocation shares: manifests, resolved artefacts, executables, provenance, the cache."""

    def __init__(self, args: argparse.Namespace, need_exe: bool = True) -> None:
        from edge_llm.compress import kv_grid as K
        from edge_llm.compress.ladder import sha256_file
        from edge_llm.compress.llamacpp_tools import find_tool
        from edge_llm.compress.registry import load_compression_registry

        self.args = args
        reg = load_compression_registry(ROOT / "data/registry/compression.yaml").kv_grid
        self.kv_types = args.kv_type or list(reg.kv_types)
        self.ctxs = args.ctx or list(reg.ctx)
        self.mans = [(p, load_manifest(p)) for p in find_manifests(args.manifest)]
        self.picks = {m.model_id: [pick_artefact(m, c) for c in args.config] for _, m in self.mans}
        self.cells = [
            c for _, m in self.mans
            for c in K.plan_cells(m.model_id, [a.name for a in self.picks[m.model_id]], self.kv_types, self.ctxs,
                                  task=not args.skip_task)
        ]  # fmt: skip
        self.cache_path = args.work_dir / "kv_grid_results.json"
        self.cache = K.load_cache(self.cache_path)
        self.device_flag = self.device_label = None
        self.ppl_exe = self.server_exe = ""
        self.provenance: dict[str, Any] = {}
        if need_exe:
            self.device_flag, self.device_label = resolve_device(args.device, args.ngl)
            self.ppl_exe = str(find_tool(args.llama_dir, "llama-perplexity"))
            self.server_exe = str(find_tool(args.llama_dir, "llama-server"))
            self.provenance = {
                "tool_version": K.CACHE_VERSION, "code_version": K.code_version(ROOT),
                "perplexity_sha256": sha256_file(Path(self.ppl_exe)),
                "server_sha256": sha256_file(Path(self.server_exe)),
                "device": self.device_label, "ngl": args.ngl,
            }  # fmt: skip

    def manifest_of(self, model_id: str):
        return next(m for _, m in self.mans if m.model_id == model_id)

    def gguf(self, model_id: str, artefact: str) -> Path:
        path = next(p for p, m in self.mans if m.model_id == model_id)
        return path.parent / artefact

    def artefact(self, model_id: str, name: str):
        return next(a for a in self.picks[model_id] if a.name == name)

    def key(self, cell, extra: dict[str, Any]) -> str:
        from edge_llm.compress import kv_grid as K

        man = self.manifest_of(cell.model_id)
        prov = self.provenance | {"llamacpp_commit": man.llamacpp_commit, "base_revision": man.base_revision}
        return K.cell_key(cell, self.artefact(cell.model_id, cell.artefact).sha256, prov, extra)


# ----------------------------------------------------------------------------- perplexity cells


def ppl_extra(sess: Session, text_sha: str, cell) -> dict[str, Any]:
    from edge_llm.compress import kv_grid as K

    return {"text_sha256": text_sha, "chunks": K.chunks_for_ctx(sess.args.token_budget, cell.ctx),
            "token_budget": sess.args.token_budget}  # fmt: skip


def run_ppl_cell(sess: Session, cell, text: Path, text_sha: str) -> dict[str, Any]:
    from edge_llm.compress import kv_grid as K
    from edge_llm.compress import ppl as P

    key = sess.key(cell, ppl_extra(sess, text_sha, cell))
    hit = K.cached_value(sess.cache, cell.cell_id, key)
    if K.ppl_from_record(hit) is not None and hit is not None:
        print(f"resume: {cell.cell_id} already recorded, skipped")
        return hit
    gguf, chunks = sess.gguf(cell.model_id, cell.artefact), K.chunks_for_ctx(sess.args.token_budget, cell.ctx)
    cmd = K.perplexity_cmd(sess.ppl_exe, gguf, text, cell, sess.args.ngl, sess.device_flag, chunks)
    tag = f"ppl-{cell.cell_id.replace('|', '_')}"
    out, err, secs = run_tool(cmd, PPL_TIMEOUT_S, sess.args.work_dir / "logs", tag)
    joined = err + "\n" + out
    run = P.parse_perplexity(joined)
    try:
        log = K.parse_kv_log(joined)
        K.verify_log_matches(log, cell)
    except K.KvGridError as e:
        raise _fail(f"{cell.cell_id}: {e} (log: {sess.args.work_dir / 'logs' / tag}.err.log)") from e
    value = {"ppl_run": asdict(run), "kv": log.as_dict(), "seconds": round(secs, 1), "chunks_requested": chunks}
    K.record_value(sess.cache_path, sess.cache, cell.cell_id, key, value)
    return value


# ----------------------------------------------------------------------------- task cells


class _TextGenerator:
    """Adapts the C4a backend (GenerationResult) to the task-eval `Generator` protocol and counts limit hits."""

    def __init__(self, backend: Any) -> None:
        self.backend, self.hit_limit = backend, 0

    def generate(self, prompt: str) -> str:
        r = self.backend.generate(prompt)
        self.hit_limit += bool(r.hit_limit)
        return str(r.text)


def load_jobs(eval_dir: Path):
    """Dev jobs only (never the test side) and the plan summary used in the cache key."""
    from edge_llm.compress import task_eval as T

    ev = T.load_eval_set(eval_dir)
    jobs = T.dev_jobs(ev)
    return ev, jobs, T.plan_summary(ev, jobs)


def run_task_cell(sess: Session, cell, jobs, summary: dict[str, Any]) -> dict[str, Any]:
    from edge_llm.compress import kv_grid as K
    from edge_llm.compress import task_eval as T
    from edge_llm.compress.llama_server import ServerBackend

    extra = {"prompt_set_sha256": summary["prompt_set_sha256"], "snapshot": summary["data_snapshot_hash"]}
    key = sess.key(cell, extra)
    hit = K.cached_value(sess.cache, cell.cell_id, key)
    if hit is not None and "answers" in hit and "kv" in hit:
        print(f"resume: {cell.cell_id} already recorded, skipped")
        return hit
    partial_id = f"{cell.cell_id}|partial"
    answers: dict[str, str] = dict(K.cached_value(sess.cache, partial_id, key) or {})
    log_dir = sess.args.work_dir / "logs" / cell.cell_id.replace("|", "_")
    extra_args = K.server_extra_args(cell)

    def spawn(cmd: list[str], **kw: Any) -> subprocess.Popen:
        return subprocess.Popen(cmd + extra_args, **kw)  # noqa: S603  loopback server with KV flags appended

    start = time.monotonic()
    backend = ServerBackend(
        Path(sess.server_exe), sess.gguf(cell.model_id, cell.artefact), log_dir, sess.device_flag, sess.args.ngl,
        sess.args.threads, ctx=cell.ctx, spawn=spawn,
    )  # fmt: skip
    with backend:
        log = _server_kv_log(log_dir, cell)
        gen = _TextGenerator(backend)
        for i, (job, text) in enumerate(T.run_jobs(jobs, gen, answers), 1):
            if job.job_id not in answers:
                answers[job.job_id] = text
                if i % PARTIAL_EVERY == 0:
                    K.record_value(sess.cache_path, sess.cache, partial_id, key, dict(answers))
        meta = backend.metadata() | {"extra_args": extra_args}
    value = {"answers": answers, "kv": log.as_dict(), "n_jobs": len(jobs), "hit_limit_new": gen.hit_limit,
             "seconds": round(time.monotonic() - start, 1), "backend": meta}  # fmt: skip
    K.record_value(sess.cache_path, sess.cache, cell.cell_id, key, value)
    sess.cache["entries"].pop(partial_id, None)
    K.save_cache(sess.cache_path, sess.cache)
    return value


def _server_kv_log(log_dir: Path, cell):
    from edge_llm.compress import kv_grid as K

    logs = sorted(log_dir.glob("llama-server-*.log"), key=lambda p: p.stat().st_mtime)
    if not logs:
        raise _fail(f"{cell.cell_id}: no llama-server log in {log_dir}")
    try:
        log = K.parse_kv_log(logs[-1].read_text(encoding="utf-8", errors="replace"))
        K.verify_log_matches(log, cell)
    except K.KvGridError as e:
        raise _fail(f"{cell.cell_id}: {e} (log: {logs[-1]})") from e
    return log


# ----------------------------------------------------------------------------- assemble and write


def ppl_rows(sess: Session, geoms: dict[str, dict[str, int]], text_sha: str) -> tuple[list[dict], list[str]]:
    from edge_llm.compress import kv_grid as K

    rows, missing = [], []
    for cell in (c for c in sess.cells if c.kind == "ppl"):
        value = K.cached_value(sess.cache, cell.cell_id, sess.key(cell, ppl_extra(sess, text_sha, cell)))
        run = K.ppl_from_record(value)
        if run is None or value is None:
            missing.append(cell.cell_id)
            continue
        art, geom = sess.artefact(cell.model_id, cell.artefact), geoms[cell.model_id]
        kv = value["kv"]
        rows.append({
            "model_id": cell.model_id, "artefact": cell.artefact, "kv_type": cell.kv_type, "ctx": cell.ctx,
            "flash_attn": "on", "ppl": run.ppl, "ppl_stderr": run.ppl_stderr, "n_chunks": run.n_chunks,
            "scored_tokens": run.scored_tokens, "kv": kv, "seconds": value["seconds"],
            "kv_estimate_mib": round(K.kv_estimate_mib(**geom, cells=kv["cells"], kv_type=cell.kv_type), 2),
            "ram_estimate_gb": round(K.ram_estimate_with_kv(art.name, art.size_bytes, geom, cell.ctx, cell.kv_type), 3),
            "label": K.DESKTOP_ONLY,
        })  # fmt: skip
    return rows, missing


def task_rows(sess: Session, jobs, summary: dict[str, Any]) -> tuple[list[dict], list[str]]:
    from edge_llm.compress import kv_grid as K
    from edge_llm.compress import task_eval as T

    extra = {"prompt_set_sha256": summary["prompt_set_sha256"], "snapshot": summary["data_snapshot_hash"]}
    values, scores, missing = {}, {}, []
    for cell in (c for c in sess.cells if c.kind == "task"):
        v = K.cached_value(sess.cache, cell.cell_id, sess.key(cell, extra))
        if v is None or "answers" not in v:
            missing.append(cell.cell_id)
            continue
        values[cell], scores[cell] = v, T.score_all(jobs, v["answers"])
    rows = []
    for cell, v in values.items():
        base = next((s for c, s in scores.items() if (c.model_id, c.artefact, c.kv_type) == (cell.model_id,
                    cell.artefact, "f16")), None)  # fmt: skip
        con = None
        if base is not None and cell.kv_type != "f16":
            con = T.contrasts_vs_baseline(scores[cell], base, jobs, ("false_refusal", "key_fact_coverage"),
                                          ("answerable",))["answerable"]  # fmt: skip
        rows.append({
            "model_id": cell.model_id, "artefact": cell.artefact, "kv_type": cell.kv_type, "ctx": cell.ctx,
            "flash_attn": "on", "n_jobs": v["n_jobs"], "summary": T.summarise(scores[cell], jobs),
            "floor": T.ladder_floor(scores[cell]), "contrast_vs_f16": con or {}, "kv": v["kv"],
            "hit_limit_new": v.get("hit_limit_new"), "seconds": v["seconds"], "backend": v["backend"],
            "label": K.DESKTOP_ONLY,
        })  # fmt: skip
    return rows, missing


def metadata(sess: Session, text_sha: str) -> dict[str, Any]:
    from edge_llm.common.env import hardware_info, today_iso
    from edge_llm.compress import kv_grid as K

    hw = hardware_info()
    mans = [m for _, m in sess.mans]
    join = lambda vals: ", ".join(sorted(set(vals)))  # noqa: E731
    return {
        "device": f"{hw['device']}; computed on {sess.device_label}", "soc": hw["soc"], "os": hw["os"],
        "ram_gb": hw["ram_gb"],
        "runtime": f"llama.cpp llama-perplexity + llama-server (desktop build; {sess.device_label})",
        "runtime_version": f"{join(m.llamacpp_tag for m in mans)} commit {join(m.llamacpp_commit for m in mans)}; "
                           f"python {platform.python_version()}",
        "model": join(m.base_hf_repo for m in mans), "model_revision": join(m.base_revision for m in mans),
        "quant": ", ".join(sess.args.config) + f"; KV {', '.join(sess.kv_types)}",
        "ctx": ", ".join(str(c) for c in sess.ctxs) + f" (perplexity); {K.TASK_CTX} (task eval)",
        "threads": sess.args.threads if sess.args.threads is not None else hw["cpu_count_logical"],
        "prompt_length": f"held-out slice ~{sess.args.token_budget} tokens per ctx; task eval dev jobs",
        "run_count": 1, "date": today_iso(), "git_sha": sess.provenance.get("code_version", "unknown"),
        "measurement_kind": "desktop_proxy", "heldout_sha256": text_sha, "flash_attn": "on for every row",
        "kv_types_note": K.DESKTOP_ONLY, "licence_status": "unverified",
    }  # fmt: skip


def write_report(sess: Session, text_sha: str, jobs=None, summary=None) -> int:
    from edge_llm.common.report import write_results
    from edge_llm.compress import kv_grid as K
    from edge_llm.compress.toolchain import redact_record

    geoms = {m.model_id: kv_geometry(sess.args.model_dir or ROOT / "runs/models" / m.model_id) for _, m in sess.mans}
    prows, pmiss = ppl_rows(sess, geoms, text_sha)
    trows, tmiss = ([], [])
    if jobs is not None and summary is not None:
        trows, tmiss = task_rows(sess, jobs, summary)
    results = {"ppl_rows": prows, "task_rows": trows, "missing_cells": pmiss + tmiss, "kv_types": sess.kv_types,
               "ctx": sess.ctxs, "task_ctx": K.TASK_CTX, "token_budget": sess.args.token_budget,
               "provenance": sess.provenance}  # fmt: skip
    meta = redact_record(metadata(sess, text_sha), ROOT)
    js, md = write_results(sess.args.out, redact_record(results, ROOT), meta, K.grid_caveats())
    tables = (
        "## Perplexity\n\n" + K.ppl_table_md(prows) + "\n\n## Task eval (dev, ctx 4096)\n\n" + K.task_table_md(trows)
    )
    if results["missing_cells"]:
        tables += "\n\nNot yet run (missing from the record): " + ", ".join(results["missing_cells"])
    text = md.read_text(encoding="utf-8")
    md.write_text(text.replace("## Results", "## Tables\n\n" + tables + "\n\n## Results", 1), encoding="utf-8")
    print(f"wrote {js} and {md}; {len(results['missing_cells'])} cell(s) missing")
    return 0


# ----------------------------------------------------------------------------- commands


def cmd_plan(args: argparse.Namespace) -> int:
    sess = Session(args, need_exe=False)
    n_ppl = sum(c.kind == "ppl" for c in sess.cells)
    n_task = sum(c.kind == "task" for c in sess.cells)
    for c in sess.cells:
        print(f"{c.kind:4} {c.cell_id}  flash-attn on")
    est = (n_ppl * GUESS_PPL_CELL_MIN + n_task * GUESS_TASK_CELL_MIN) / 60
    print(f"{n_ppl} perplexity cells + {n_task} task cells; rough estimate {est:.1f} h "
          "(unmeasured guesses; the plan says about 1.5 h on the 12 GB desktop)")  # fmt: skip
    return 0


def _prepare(args: argparse.Namespace, with_task: bool):
    split_manifest = json.loads(SPLITS_MANIFEST.read_text(encoding="utf-8"))
    text = heldout_text(args.splits_dir, args.heldout_key, split_manifest)
    sess = Session(args)
    for _, m in sess.mans:
        for a in sess.picks[m.model_id]:
            verify_artefact(m, a, sess.gguf(m.model_id, a.name).parent)
    jobs = summary = None
    if with_task and not args.skip_task:
        _, jobs, summary = load_jobs(args.eval_dir)
    return sess, text, split_manifest["split_text_sha256"][text.name], jobs, summary


def cmd_run(args: argparse.Namespace) -> int:
    sess, text, text_sha, jobs, summary = _prepare(args, True)
    for cell in sess.cells:
        print(f"== {cell.cell_id}")
        if cell.kind == "ppl":
            run_ppl_cell(sess, cell, text, text_sha)
        else:
            run_task_cell(sess, cell, jobs, summary)
        write_report(sess, text_sha, jobs, summary)  # results on disk after every cell
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    sess, _, text_sha, jobs, summary = _prepare(args, True)
    return write_report(sess, text_sha, jobs, summary)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["plan", "run", "report"])
    ap.add_argument("--llama-dir", type=Path, default=None, help="llama.cpp build bin folder (run/report)")
    ap.add_argument("--manifest", type=Path, action="append", help="build manifest (repeatable)")
    ap.add_argument(
        "--config", action="append", help="QUANT or QUANT+imat-ID (repeatable); default Q8_0 and Q4_K_M+imat-greek"
    )
    ap.add_argument("--kv-type", action="append", help="KV type (repeatable); default from the registry")
    ap.add_argument("--ctx", type=int, action="append", help="perplexity ctx (repeatable); default from the registry")
    ap.add_argument("--device", default=None, help="explicit device, e.g. CUDA0 (required when --ngl > 0)")
    ap.add_argument("--ngl", type=int, default=99)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--token-budget", type=int, default=TOKEN_BUDGET, help="held-out tokens per perplexity run")
    ap.add_argument("--skip-task", action="store_true", help="perplexity cells only")
    ap.add_argument("--heldout-key", default=HELDOUT_KEY)
    ap.add_argument("--splits-dir", type=Path, default=ROOT / "data/corpora/splits")
    ap.add_argument("--eval-dir", type=Path, default=EVAL_DIR)
    ap.add_argument("--model-dir", type=Path, default=None, help="HF model dir with config.json (KV geometry)")
    ap.add_argument("--work-dir", type=Path, default=ROOT / "runs/kv_grid")
    ap.add_argument("--out", type=Path, default=OUT_BASE)
    return ap


def main(argv: list[str] | None = None) -> int:
    from edge_llm.compress import kv_grid as K
    from edge_llm.compress.llamacpp_tools import ToolError
    from edge_llm.compress.ppl import PplParseError
    from edge_llm.compress.task_eval import TaskEvalError

    args = build_parser().parse_args(argv)
    args.config = args.config or list(DEFAULT_CONFIGS)
    if not args.work_dir.resolve().is_relative_to((ROOT / "runs").resolve()):
        raise _fail("--work-dir must be under runs/ (git-ignored)")
    if args.command != "plan" and args.llama_dir is None:
        raise _fail("--llama-dir is required for run and report")
    try:
        return {"plan": cmd_plan, "run": cmd_run, "report": cmd_report}[args.command](args)
    except (K.KvGridError, ToolError, PplParseError, TaskEvalError) as e:
        raise _fail(f"{type(e).__name__}: {e}") from e


if __name__ == "__main__":
    raise SystemExit(main())
