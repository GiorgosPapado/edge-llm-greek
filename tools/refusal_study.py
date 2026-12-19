"""Refusal study P3: Qwen3-0.6B vs Qwen3-1.7B (Q4_K_M), context {gold only, top-4} x prompt {current, softened}.

DESKTOP PROXY, NOT A PHONE MEASUREMENT; INVENTED corpus and questions. The not-found gate is bypassed: the model is
shown the context and its own behaviour (refusing sentence or answer) is measured. Prompts come from
edge_llm.rag.prompt (byte-identical to the Dart builder on tests/fixtures/conformance/prompt.json); the softened
variant only replaces rule 4 with the text in data/prompts/refusal_variant_softened.txt (sha256 recorded in the result).
Greedy decoding, max 160 new tokens, no LLM judge. Sample: DEV split only of the gate study (same seed/fraction as
tools/gate_calibration.py); the test split and the test ledger are never read or written.

Commands (from the repo root; needs `pip install llama-cpp-python==0.3.37`, see pyproject extra `llm`):
  python tools/refusal_study.py run [--smoke N]   # generate (resumable: finished items in runs/refusal_study/ are kept)
  python tools/refusal_study.py report            # metrics + paired bootstrap -> results/rag/refusal_study.{json,md}
  python tools/refusal_study.py plan              # print the sample and job counts, no generation
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from edge_llm.eval import refusal_metrics as rm  # noqa: E402
from edge_llm.eval.answer_metrics import cluster_bootstrap_ci  # noqa: E402
from edge_llm.rag import prompt as P  # noqa: E402

DATA = ROOT / "data" / "eval" / "synthetic_retrieval"
# Explicit list (sorted names): files added later (key_facts.jsonl) must not change the recorded hash.
SNAPSHOT_FILES = ("passages.jsonl", "questions.jsonl", "questions_el_informal.jsonl", "questions_en.jsonl")


def data_snapshot_hash(data_dir: Path | None = None) -> str:
    d = DATA if data_dir is None else data_dir
    return hashlib.sha256(b"".join((d / n).read_bytes() for n in SNAPSHOT_FILES)).hexdigest()


VARIANT_FILE = ROOT / "data" / "prompts" / "refusal_variant_softened.txt"
FEATURES = ROOT / "runs" / "gate_calibration" / "features_onnx_int8.json"
RUNS = ROOT / "runs" / "refusal_study"
MODEL_DIR = ROOT / "models" / "llm"
REGISTRY = ROOT / "data" / "registry" / "app_models.yaml"
MODELS = {"qwen3-0.6b": "Qwen3-0.6B", "qwen3-1.7b": "Qwen3-1.7B"}
CONTEXTS = ("gold", "top4")
PROMPTS = ("current", "softened")
QUOTA = {"el": 30, "el_informal": 30, "en": 20, "greeklish": 30}  # answerable; plan P3
OOC_PER_LANGUAGE = 10  # 40 out-of-corpus
GOLD_WATCH = ("syn-002", "syn-041")  # always included when in dev (phone refusals)
SEED, DEV_FRACTION = 0, 0.6  # as tools/gate_calibration.py
MAX_NEW, N_CTX, THREADS, GEN_TIMEOUT_S = 160, 4096, 4, 120.0
WORKER_TIMEOUT_S, WORKER_RETRIES = 3 * 3600, 3
LABEL = "desktop proxy, not a phone measurement; INVENTED corpus"


def load_jsonl(path: Path) -> list[dict]:
    """Read a JSONL file."""
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def sha256_file(path: Path) -> str:
    """SHA-256 of a file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def variant_rule() -> str:
    """The softened rule-4 text, exactly the file's content (no trailing newline stripped silently)."""
    text = VARIANT_FILE.read_text(encoding="utf-8")
    if not text.strip() or P.NOT_FOUND_SENTENCE not in text:
        raise SystemExit(f"{VARIANT_FILE} must contain the not-found sentence (the refusal marker)")
    return text


def pick_sample(recs: list[dict]) -> tuple[list[dict], dict]:
    """Stratified, seeded DEV sample: QUOTA answerable per language (watch passages first) + OOC per language."""
    from edge_llm.eval import gate_report as gr

    dev, _test = gr.split_records(recs, DEV_FRACTION, SEED)  # the test half is dropped, never inspected
    rng = random.Random(SEED)
    chosen: list[dict] = []
    info: dict = {"dev_answerable_available": {}, "answerable_taken": {}, "ooc_taken": {}, "watch_items": []}
    for lang, quota in QUOTA.items():
        pool = sorted((r for r in dev if r["set"] == "in" and r["language"] == lang), key=lambda r: r["qid"])
        watch = [r for r in pool if r["gold"] in GOLD_WATCH]
        rest = [r for r in pool if r["gold"] not in GOLD_WATCH]
        take = watch + rng.sample(rest, min(len(rest), max(0, quota - len(watch))))
        info["dev_answerable_available"][lang] = len(pool)
        info["answerable_taken"][lang] = len(take)
        info["watch_items"] += [r["qid"] for r in watch]
        chosen += take
    for lang in QUOTA:
        pool = sorted((r for r in dev if r["set"] == "out" and r["language"] == lang), key=lambda r: r["qid"])
        take = rng.sample(pool, min(len(pool), OOC_PER_LANGUAGE))
        info["ooc_taken"][lang] = len(take)
        chosen += take
    return chosen, info


def passages() -> dict[str, str]:
    """doc id -> passage text."""
    return {p["id"]: p["text"] for p in load_jsonl(DATA / "passages.jsonl")}


def make_jobs(sample: list[dict], per_cell: int | None = None) -> list[dict]:
    """One job per (model, context, prompt, item). OOC items have no gold passage, so only the top-4 context."""
    texts, rule = passages(), variant_rule()
    jobs: list[dict] = []
    counts: dict[tuple, int] = {}
    for model in MODELS:
        for it in sample:
            answerable = it["set"] == "in"
            for ctx in CONTEXTS:
                if ctx == "gold" and not answerable:
                    continue
                ids = [it["gold"]] if ctx == "gold" else it["top4"]
                chunks = [texts[i] for i in ids]
                for pr in PROMPTS:
                    cell = (model, ctx, pr, answerable)
                    if per_cell is not None and counts.get(cell, 0) >= per_cell:
                        continue
                    counts[cell] = counts.get(cell, 0) + 1
                    prompt = P.build_prompt(it["text"], chunks, "qwen3", rule if pr == "softened" else None)
                    jobs.append({
                        "key": f"{model}|{ctx}|{pr}|{it['qid']}", "model": model, "context": ctx, "prompt_variant": pr,
                        "qid": it["qid"], "language": it["language"], "answerable": answerable, "gold": it["gold"],
                        "cluster": it["cluster"], "context_ids": ids, "prompt": prompt,
                        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                    })  # fmt: skip
    return jobs


def model_pin(model: str) -> dict:
    """Registry row (pinned repo, revision, file, sha256, size) of a model key."""
    import yaml

    reg = yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))
    row = next(m for m in reg["models"] if m["model"] == MODELS[model] and m["quant"] == "Q4_K_M")
    return row


def verified_model_path(model: str) -> Path:
    """Path of the GGUF after checking size and SHA-256 against the registry pin (read in 1 MiB blocks)."""
    row = model_pin(model)
    path = MODEL_DIR / row["file"]
    if not path.exists():
        raise SystemExit(f"missing GGUF: {path} (download the pinned file from {row['repo']}@{row['revision']})")
    if path.stat().st_size != row["size"]:
        raise SystemExit(f"{path} size {path.stat().st_size} != pinned {row['size']}")
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    if h.hexdigest() != row["sha256"]:
        raise SystemExit(f"{path} sha256 differs from the pin in {REGISTRY.name}")
    return path


def cuda_dll_dirs() -> list[str]:
    """Directories of pip-installed CUDA runtime/cublas DLLs (nvidia-cuda-runtime-cu12, nvidia-cublas-cu12), if any."""
    import importlib.util

    spec = importlib.util.find_spec("nvidia")
    if spec is None or not spec.submodule_search_locations:
        return []
    return [str(b) for root in spec.submodule_search_locations for b in Path(root).glob("*/bin") if b.is_dir()]


def done_keys(out: Path) -> set[str]:
    """Keys already generated (tolerates a torn last line from an interrupted run)."""
    keys: set[str] = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            try:
                keys.add(json.loads(line)["key"])
            except (json.JSONDecodeError, KeyError):
                continue
    return keys


def worker(model: str, jobs_file: Path, out: Path, gpu_layers: int) -> None:
    """Generate every pending job of one model, appending one JSON line per item (flushed)."""
    os.environ["PATH"] = os.pathsep.join(cuda_dll_dirs() + [os.environ.get("PATH", "")])
    import llama_cpp

    path = verified_model_path(model)
    jobs = [j for j in load_jsonl(jobs_file) if j["model"] == model]
    todo = [j for j in jobs if j["key"] not in done_keys(out)]
    print(f"[{model}] {len(todo)} pending of {len(jobs)}", flush=True)
    llm = llama_cpp.Llama(
        model_path=str(path), n_ctx=N_CTX, n_gpu_layers=gpu_layers, n_threads=THREADS, seed=SEED, verbose=False
    )
    for n, j in enumerate(todo, 1):
        llm.reset()
        deadline = time.monotonic() + GEN_TIMEOUT_S
        t0 = time.monotonic()
        res = llm.create_completion(
            j["prompt"], max_tokens=MAX_NEW, temperature=0.0, seed=SEED,
            stopping_criteria=llama_cpp.StoppingCriteriaList([lambda _ids, _logits: time.monotonic() > deadline]),
        )  # fmt: skip
        sec = time.monotonic() - t0
        ch = res["choices"][0]
        rec = {"key": j["key"], "text": ch["text"],
               "finish_reason": "timeout" if sec >= GEN_TIMEOUT_S else ch["finish_reason"],
               "n_prompt_tokens": res["usage"]["prompt_tokens"], "n_new_tokens": res["usage"]["completion_tokens"],
               "seconds": round(sec, 3)}  # fmt: skip
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if n % 25 == 0:
            print(f"[{model}] {n}/{len(todo)}", flush=True)


def run_generation(jobs: list[dict], tag: str, gpu_layers: int) -> None:
    """Write the jobs file, then run one worker subprocess per model (timeout, bounded retries; resumable)."""
    d = RUNS / tag
    d.mkdir(parents=True, exist_ok=True)
    jobs_file = d / "jobs.jsonl"
    jobs_file.write_text("\n".join(json.dumps(j, ensure_ascii=False) for j in jobs) + "\n", encoding="utf-8")
    for model in MODELS:
        out = d / f"results_{model}.jsonl"
        for attempt in range(1, WORKER_RETRIES + 1):
            if all(j["key"] in done_keys(out) for j in jobs if j["model"] == model):
                break
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "worker",
                model,
                str(jobs_file),
                str(out),
                str(gpu_layers),
            ]
            try:
                done = subprocess.run(cmd, timeout=WORKER_TIMEOUT_S, check=False)
            except subprocess.TimeoutExpired:
                print(f"worker {model} attempt {attempt} hit the {WORKER_TIMEOUT_S}s timeout; resuming", flush=True)
                continue
            print(f"worker {model} attempt {attempt} exit {done.returncode}", flush=True)
        else:
            raise SystemExit(f"{model}: unfinished after {WORKER_RETRIES} attempts; rerun the same command to resume")


def load_results(tag: str) -> dict[str, dict]:
    """key -> generation record across models."""
    out: dict[str, dict] = {}
    for model in MODELS:
        p = RUNS / tag / f"results_{model}.jsonl"
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                out[rec["key"]] = rec
    return out


def score_jobs(jobs: list[dict], results: dict[str, dict]) -> list[dict]:
    """Per-item rows: job fields (without prompt text) + generation fields + deterministic metrics."""
    texts = passages()
    rows = []
    for j in jobs:
        g = results.get(j["key"])
        if g is None:
            continue
        gold_idx = j["context_ids"].index(j["gold"]) + 1 if j["gold"] in j["context_ids"] else None
        m = rm.answer_metrics(
            g["text"], [texts[i] for i in j["context_ids"]], texts[j["gold"]] if j["answerable"] else None, gold_idx
        )
        rows.append(
            {**{k: v for k, v in j.items() if k != "prompt"}, **g, **m, "gold_in_context": gold_idx is not None}
        )
    return rows


def cell_stats(rows: list[dict], n_boot: int) -> dict:
    """Mean and passage-clustered 95% CI of every metric for one cell's rows (undefined values dropped)."""
    out: dict = {"n": len(rows)}
    for m in rm.METRICS:
        pairs = [(r[m], r["cluster"]) for r in rows if r[m] is not None]
        if pairs:
            mean, lo, hi = cluster_bootstrap_ci([v for v, _ in pairs], [c for _, c in pairs], n_boot=n_boot, seed=SEED)
            out[m] = {"mean": round(mean, 4), "lower": round(lo, 4), "upper": round(hi, 4), "n": len(pairs)}
        else:
            out[m] = None
    out["finish_reasons"] = {
        k: sum(r["finish_reason"] == k for r in rows) for k in sorted({r["finish_reason"] for r in rows})
    }
    out["mean_seconds"] = round(sum(r["seconds"] for r in rows) / len(rows), 3)
    return out


def analyse(rows: list[dict], n_boot: int) -> dict:
    """Cell table, language breakdown of refusal, and paired contrasts (model size, prompt wording)."""
    by: dict[tuple, dict[str, dict]] = {}
    clusters: dict[str, str] = {}
    for r in rows:
        by.setdefault((r["model"], r["context"], r["prompt_variant"], "answerable" if r["answerable"] else "ooc"), {})[
            r["qid"]
        ] = r
        clusters[r["qid"]] = r["cluster"]
    cells, size, wording = {}, {}, {}
    for (model, ctx, pr, kind), items in sorted(by.items()):
        cells[f"{model}|{ctx}|{pr}|{kind}"] = cell_stats(list(items.values()), n_boot)
    for (model, ctx, pr, kind), items in sorted(by.items()):
        big = by.get(("qwen3-1.7b", ctx, pr, kind))
        if model == "qwen3-0.6b" and big:
            size[f"{ctx}|{pr}|{kind}"] = {
                m: rm.contrast(big, items, m, clusters, SEED, n_boot) for m in rm.METRICS
            }  # a = 1.7B, b = 0.6B
        soft = by.get((model, ctx, "softened", kind))
        if pr == "current" and soft:
            wording[f"{model}|{ctx}|{kind}"] = {
                m: rm.contrast(soft, items, m, clusters, SEED, n_boot) for m in rm.METRICS
            }  # a = softened, b = current
    langs = {}
    for (model, ctx, pr, kind), items in sorted(by.items()):
        for lang in sorted({r["language"] for r in items.values()}):
            sub = [r for r in items.values() if r["language"] == lang]
            langs[f"{model}|{ctx}|{pr}|{kind}|{lang}"] = {
                "n": len(sub),
                "refused": round(sum(r["refused"] for r in sub) / len(sub), 4),
            }
    return {
        "cells": cells,
        "contrast_size_1.7B_minus_0.6B": size,
        "contrast_prompt_softened_minus_current": wording,
        "refusal_by_language_descriptive": langs,
    }


def findings(a: dict) -> list[str]:
    """Plain sentences derived from the contrasts; a direction is stated only when its CI excludes 0."""
    out: list[str] = []
    for name, key in (
        ("model size (1.7B minus 0.6B)", "contrast_size_1.7B_minus_0.6B"),
        ("prompt wording (softened minus current)", "contrast_prompt_softened_minus_current"),
    ):
        for cell, ms in a[key].items():
            r = ms["refused"]
            if r.get("excludes_zero"):
                out.append(
                    f"{name}, {cell}: refusal rate differs by {r['mean_diff']} (95% CI {r['lower']} to {r['upper']}, "
                    f"n={r['n']}); CI excludes 0."
                )
            else:
                out.append(
                    f"{name}, {cell}: refusal rate not distinguishable at this n "
                    f"(diff {r.get('mean_diff')}, CI {r.get('lower')} to {r.get('upper')}, n={r['n']})."
                )
    return out


def metadata(rows: list[dict], info: dict, n_boot: int, tag: str) -> dict:
    """Full REPORTING.md metadata block."""
    from importlib.metadata import version

    from edge_llm.common.env import git_sha, hardware_info

    hw = hardware_info()
    pins = {k: model_pin(k) for k in MODELS}
    tracked = (
        subprocess.run(
            ["git", "ls-files", "--error-unmatch", str(VARIANT_FILE.relative_to(ROOT))],
            cwd=ROOT,
            capture_output=True,
            timeout=30,
            check=False,
        ).returncode
        == 0
    )
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--", str(VARIANT_FILE.relative_to(ROOT))],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    ).stdout.strip()
    ptok = [r["n_prompt_tokens"] for r in rows]
    return {
        "device": f"{hw['device']} + NVIDIA GeForce RTX 3060 Laptop GPU 6 GB (full GPU offload)",
        "soc": hw["soc"], "os": hw["os"],
        "ram_gb": hw["ram_gb"], "runtime": "llama-cpp-python (llama.cpp CUDA build, wheel cu124), in-process, greedy",
        "runtime_version": f"llama-cpp-python {version('llama-cpp-python')}; bundled llama.cpp commit unknown; "
                           f"python {platform.python_version()}",
        "model": " vs ".join(f"{p['repo']}/{p['file']}" for p in pins.values()),
        "model_revision": "; ".join(f"{k}@{p['revision']} sha256 {p['sha256'][:12]}" for k, p in pins.items()),
        "quant": "Q4_K_M (both)", "ctx": N_CTX, "threads": f"{THREADS} CPU threads (all layers on GPU)",
        "prompt_length": f"{min(ptok)}-{max(ptok)} tokens (mean {round(sum(ptok) / len(ptok))})",
        "run_count": f"1 greedy run per cell (temperature 0, seed {SEED}), max {MAX_NEW} new tokens, n_boot {n_boot}",
        "generation_outcomes": "finish_reason counts over all generations: " + ", ".join(
            f"{k}={sum(r['finish_reason'] == k for r in rows)}"
            for k in sorted({r["finish_reason"] for r in rows})),
        "thinking_mode": "off: the qwen3 template pre-fills an empty <think></think> block in the assistant turn "
                         "(edge_llm.rag.prompt)",
        "date": date.today().isoformat(), "git_sha": git_sha(), "measurement_kind": "desktop_proxy",
        "label": LABEL,
        "corpus": "data/eval/synthetic_retrieval (64 passages, INVENTED) + data/eval/out_of_corpus (INVENTED)",
        "sample": info,
        "split": f"DEV only (seed {SEED}, dev fraction {DEV_FRACTION}); test split and ledger untouched",
        "variant_file": str(VARIANT_FILE.relative_to(ROOT)), "variant_sha256": sha256_file(VARIANT_FILE),
        "variant_file_tracked_in_git": tracked, "variant_file_uncommitted_changes": bool(dirty),
        "prompt_source": "edge_llm.rag.prompt (qwen3 template); Dart parity: tests/fixtures/conformance/prompt.json",
        "data_snapshot_hash": data_snapshot_hash(),
        "run_dir": f"runs/{RUNS.name}/{tag}", "licence_status": "unverified",
    }  # fmt: skip


CAVEATS = [
    LABEL + "; single run, single seed, single device; greedy decoding.",
    "Dev split only and one author wrote passages and questions: optimistic, not real farmer language. n per cell is "
    "small (about 110 answerable and 40 out-of-corpus items, passage-clustered), so intervals are wide.",
    "The gate is bypassed on purpose: these are model behaviours, not app behaviours. The app's sampler settings "
    "(top_p, top_k, seed) are not set by the app; greedy here is the plan's choice, not a measured app match.",
    "Desktop llama.cpp (llama-cpp-python CUDA wheel, GPU offload) is not llamadart's bundled llama.cpp; GPU float "
    "arithmetic can differ from the phone CPU, so token-level outputs may differ even with the same prompt.",
    "Refusal = the exact not-found sentence (strict); a broad Greek/English marker rate is also reported. Citation "
    "validity checks that [n] is the gold passage's position, not that the claim is supported. No LLM judge.",
    "Out-of-corpus items have no gold passage, so only the top-4 context exists for them; the 'gold' context row is "
    "answerable-only. Multiple metrics and cells are compared with unadjusted 95% intervals.",
    "The softened variant was written and its sha256 recorded before any generation; whether it was committed is in "
    "metadata (variant_file_tracked_in_git). Any change to the app prompt is a separate follow-up.",
]


def cmd_report(tag: str, n_boot: int) -> int:
    """Score finished generations and write the committed results."""
    from edge_llm.common.report import write_results

    sample, info = load_sample()
    jobs = make_jobs(sample, per_cell=smoke_per_cell(tag))
    rows = score_jobs(jobs, load_results(tag))
    if len(rows) != len(jobs):
        print(f"incomplete: {len(rows)} of {len(jobs)} items generated; run `run` again", file=sys.stderr)
        return 2
    analysis = analyse(rows, n_boot)
    res = {"n_items_scored": len(rows), **analysis, "findings": findings(analysis),
           "per_item": [{k: r[k] for k in ("key", "language", "finish_reason", "refused", "refused_broad",
                                           "greek_ratio", "citation_valid", "context_dump", "degenerate",
                                           "overlap_gold", "n_new_tokens",
                                           "text")} for r in rows]}  # fmt: skip
    out = ROOT / "results" / "rag" / "refusal_study" if tag == "full" else RUNS / tag / "report"
    jp, mp = write_results(out, res, metadata(rows, info, n_boot, tag), CAVEATS)
    print(f"wrote {jp} and {mp}")
    return 0


def smoke_per_cell(tag: str) -> int | None:
    """Items per cell of a smoke tag ('smoke3' -> 3), None for the full study."""
    return int(tag[5:]) if tag.startswith("smoke") else None


def load_sample() -> tuple[list[dict], dict]:
    """Gate-study feature records -> the stratified dev sample."""
    if not FEATURES.exists():
        raise SystemExit(
            f"{FEATURES} missing: run `python tools/gate_calibration.py --dev-only` first (retrieval features)"
        )
    recs = json.loads(FEATURES.read_text(encoding="utf-8"))["items"]
    return pick_sample(recs)


def main() -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "report", "plan"):
        p = sub.add_parser(name)
        p.add_argument("--smoke", type=int, default=None, help="only N items per cell (tag smokeN, own run dir)")
        p.add_argument("--n-boot", type=int, default=2000)
        p.add_argument("--gpu-layers", type=int, default=-1, help="-1 = all layers on the GPU, 0 = CPU only")
    w = sub.add_parser("worker")
    w.add_argument("model")
    w.add_argument("jobs_file", type=Path)
    w.add_argument("out", type=Path)
    w.add_argument("gpu_layers", type=int)
    args = ap.parse_args()
    if args.cmd == "worker":
        worker(args.model, args.jobs_file, args.out, args.gpu_layers)
        return 0
    tag = f"smoke{args.smoke}" if args.smoke else "full"
    if args.cmd == "report":
        return cmd_report(tag, args.n_boot)
    sample, info = load_sample()
    jobs = make_jobs(sample, per_cell=args.smoke)
    print(
        json.dumps(
            {"sample": info, "n_items": len(sample), "n_jobs": len(jobs), "variant_sha256": sha256_file(VARIANT_FILE)},
            indent=1,
        )
    )
    if args.cmd == "run":
        run_generation(jobs, tag, args.gpu_layers)
    return 0


if __name__ == "__main__":
    sys.exit(main())
