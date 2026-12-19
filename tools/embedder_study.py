"""Embedder study (P4): retrieval quality, latency, memory and size per embedder x backend, on a SYNTHETIC corpus.

Backends: torch fp32, onnx fp32, onnx int8 (ONNX Runtime dynamic quantisation). Conditions: Greek questions (128),
English questions (40, cross-lingual), Greeklish-converted Greek questions (128) and, as a reference, Greeklish
without conversion. Modes: dense only, and hybrid (BM25 + dense, RRF k=60, 20 candidates each).

Every embedder x backend runs in its own worker subprocess (clean peak RSS, hard timeout). Results are written
through common/report.py to results/rag/. NOT evidence about real farmer questions or real documents; nothing here
selects a ship model; licences are unverified.

Usage:
  python tools/embedder_study.py [--embedders multilingual-e5-small,bge-m3] [--out-dir results/rag]
Models must already be in models/embed/<id> (see `download_model` in edge_llm.rag.embedders; revisions pinned in
data/registry/embedders.yaml).
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import numpy as np  # noqa: E402

from edge_llm.common.stats import bootstrap_ci, latency_stats  # noqa: E402
from edge_llm.eval.retrieval_metrics import recall_at_k, reciprocal_rank  # noqa: E402
from edge_llm.rag import embedders as emb  # noqa: E402
from edge_llm.rag.bm25 import BM25Index  # noqa: E402
from edge_llm.rag.fusion import rrf  # noqa: E402

DATA = ROOT / "data" / "eval" / "synthetic_retrieval"
MODELS = ROOT / "models" / "embed"
BACKENDS = ("torch_fp32", "onnx_fp32", "onnx_int8")
CONDITIONS = ("greek", "english", "greeklish_converted", "greeklish_unconverted")
MODES = ("dense", "hybrid")
K = 4
CANDIDATES = 20
THREADS = 4
WARMUP, REPEATS, LAT_QUESTIONS = 3, 5, 20
WORKER_TIMEOUT_S = 3600
LABEL = "synthetic corpus, desktop proxy, not a phone measurement, licences unverified"
PARITY_SENTENCES = [
    "Πότε πρέπει να κλαδεύω την ελιά;", "Ο δάκος της ελιάς εμφανίζεται το καλοκαίρι.",
    "Η άδεια μητρότητας διαρκεί εννέα μήνες.", "When should olive trees be pruned?",
    "How is severance pay determined after dismissal?", "Spraying fungicide is not allowed on windy days.",
    "pote prepei na kladevo tin elia?", "I adeia mitrotitas diarkei ennea mines.",
    "O dakos tis elias emfanizetai to kalokairi.", "Το τρακτέρ χρειάζεται ετήσιο τεχνικό έλεγχο (ΚΤΕΟ).",
    "Tractor inspection (KTEO) is required every year.", "ΕΛΓΑ: δηλωση ζημιας εντος 20 ημερων",
]  # fmt: skip


def load_jsonl(path: Path) -> list[dict]:
    """Read a JSONL file."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def condition_texts() -> dict[str, tuple[list[str], list[list[str]]]]:
    """condition -> (query texts, gold id lists). Greeklish is the same rule-generated rendering as the BM25 study."""
    from greeklish_retrieval import SCHEMES, greeklish_version

    from edge_llm.text.greeklish import Vocabulary, process

    passages = load_jsonl(DATA / "passages.jsonl")
    vocab = Vocabulary.from_texts([p["text"] for p in passages])
    el, en = load_jsonl(DATA / "questions.jsonl"), load_jsonl(DATA / "questions_en.jsonl")
    raw, conv = [], []
    for i, q in enumerate(el):
        gl = greeklish_version(q["question"], SCHEMES[i % len(SCHEMES)], 0, q["qid"])
        raw.append(gl)
        conv.append(process(gl, vocab).matching_text)
    gold_el = [q["gold"] for q in el]
    return {
        "greek": ([q["question"] for q in el], gold_el),
        "english": ([q["question"] for q in en], [q["gold"] for q in en]),
        "greeklish_converted": (conv, gold_el),
        "greeklish_unconverted": (raw, gold_el),
    }


def onnx_path(model_id: str, kind: str) -> Path:
    """Where the exported fp32 / int8 model lives (one folder per model so sizes are unambiguous)."""
    return MODELS / "onnx" / model_id / kind / "model.onnx"


def prepare(model_id: str) -> dict:
    """Export fp32 ONNX and quantise to INT8 if missing; return timings."""
    spec = emb.load_specs()[model_id]
    out: dict = {}
    fp32, int8 = onnx_path(model_id, "fp32"), onnx_path(model_id, "int8")
    if not fp32.exists():
        t = time.perf_counter()
        emb.export_onnx(MODELS / model_id, fp32, spec.max_length)
        out["export_s"] = round(time.perf_counter() - t, 1)
    if not int8.exists():
        t = time.perf_counter()
        emb.quantize_int8(fp32, int8)
        out["quantise_s"] = round(time.perf_counter() - t, 1)
    return out


def peak_rss_mb() -> float:
    """Peak working set of this process in MiB (Windows peak_wset, else ru_maxrss)."""
    import psutil

    info = psutil.Process().memory_info()
    if hasattr(info, "peak_wset"):
        return info.peak_wset / 2**20
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def make_encoder(model_id: str, backend: str, max_length: int):
    """Encoder for one backend."""
    md = MODELS / model_id
    if backend == "torch_fp32":
        return emb.torch_encoder(md, max_length, THREADS)
    return emb.onnx_encoder(onnx_path(model_id, backend.split("_")[1]), md, max_length, THREADS)


def rank_ids(order: list[int], ids: list[str]) -> list[str]:
    """Row indices -> passage ids."""
    return [ids[i] for i in order]


def score_condition(
    qvecs: np.ndarray, texts: list[str], gold: list[list[str]], pvecs: np.ndarray, bm25: BM25Index, ids: list[str]
) -> dict:
    """Per-question recall@4 and RR for dense and hybrid."""
    sims = qvecs @ pvecs.T
    out = {m: {"recall": [], "rr": []} for m in MODES}
    for i, (text, g) in enumerate(zip(texts, gold, strict=True)):
        dense = [int(j) for j in sorted(range(len(ids)), key=lambda j: (-float(sims[i, j]), j))]
        bm = [d for d, _ in bm25.top_k(text, CANDIDATES)]
        fused = [int(d) for d, _ in rrf([bm, dense[:CANDIDATES]])]
        for mode, order in (("dense", dense), ("hybrid", fused)):
            ranked = rank_ids(order, ids)
            out[mode]["recall"].append(recall_at_k(ranked, g, K))
            out[mode]["rr"].append(reciprocal_rank(ranked, g))
    return out


def measure_latency(embedder: emb.TextEmbedder, questions: list[str]) -> dict:
    """Single-query embedding latency in ms: warmup, then REPEATS timed runs of each of LAT_QUESTIONS questions."""
    qs = questions[:LAT_QUESTIONS]
    for q in qs[:WARMUP]:
        embedder.embed_queries([q])
    samples = []
    for _ in range(REPEATS):
        for q in qs:
            t = time.perf_counter()
            embedder.embed_queries([q])
            samples.append((time.perf_counter() - t) * 1000.0)
    return latency_stats(samples)


def worker(model_id: str, backend: str, result_file: Path) -> None:
    """Run one embedder x backend and write a JSON result file."""
    spec = emb.load_specs()[model_id]
    t0 = time.perf_counter()
    embedder = emb.embedder_from_spec(spec, make_encoder(model_id, backend, spec.max_length))
    load_s = time.perf_counter() - t0
    passages = load_jsonl(DATA / "passages.jsonl")
    ids = [p["id"] for p in passages]
    bm25 = BM25Index.build([p["text"] for p in passages])
    pvecs = embedder.embed_passages([p["text"] for p in passages])
    conds = condition_texts()
    quality = {}
    for name, (texts, gold) in conds.items():
        quality[name] = score_condition(embedder.embed_queries(texts), texts, gold, pvecs, bm25, ids)
    latency = measure_latency(embedder, conds["greek"][0])
    parity = embedder.embed_queries(PARITY_SENTENCES)
    np.save(result_file.with_suffix(".parity.npy"), parity)
    dim = int(pvecs.shape[1])
    n = len(ids)
    kind = backend.split("_")[1]
    size = (
        emb.model_bytes(onnx_path(model_id, kind)) if backend != "torch_fp32"
        else sum(f.stat().st_size for f in (MODELS / model_id).glob("model.safetensors"))
        + sum(f.stat().st_size for f in (MODELS / model_id).glob("pytorch_model.bin"))
    )  # fmt: skip
    result = {
        "model": model_id, "backend": backend, "dim": dim, "load_s": round(load_s, 2), "quality": quality,
        "latency_ms": latency, "peak_rss_mb": round(peak_rss_mb(), 1), "model_bytes": int(size),
        "index_bytes_fp32": n * dim * 4, "index_bytes_int8": n * dim + n * 4, "n_passages": n,
    }
    result_file.write_text(json.dumps(result), encoding="utf-8")


def run_sub(args: list[str]) -> None:
    """Run this script as a subprocess with a hard timeout; raise on failure (stderr is shown by the caller)."""
    done = subprocess.run([sys.executable, str(Path(__file__).resolve()), *args], timeout=WORKER_TIMEOUT_S, check=False)
    if done.returncode != 0:
        raise RuntimeError(f"subprocess {args} failed with exit code {done.returncode}")


def ci(values: list[float], n_boot: int) -> dict:
    """Mean with percentile bootstrap CI over questions."""
    mean, lo, hi = bootstrap_ci(values, n_boot=n_boot, seed=0)
    return {"value": round(mean, 4), "ci95": [round(lo, 4), round(hi, 4)], "n": len(values)}


def paired_ci(a: list[float], b: list[float], n_boot: int) -> dict:
    """Paired difference a - b with bootstrap CI over questions."""
    return ci([x - y for x, y in zip(a, b, strict=True)], n_boot)


def summarise(run: dict, n_boot: int) -> dict:
    """recall@4 / MRR with CI per condition and mode, plus the run's cost columns."""
    def cell(c: str, m: str) -> dict:
        q = run["quality"][c][m]
        return {"recall_at_4": ci(q["recall"], n_boot), "mrr": ci(q["rr"], n_boot)}

    quality = {c: {m: cell(c, m) for m in MODES} for c in CONDITIONS}
    cost = {k: run[k] for k in (
        "dim", "load_s", "latency_ms", "peak_rss_mb", "model_bytes", "index_bytes_fp32", "index_bytes_int8",
    )}  # fmt: skip
    return {"quality": quality, **cost}


def parity_summary(model_id: str, work: Path) -> dict:
    """Cosine of each backend's query embeddings against torch fp32 on the parity sentences."""
    ref = np.load(work / f"{model_id}.torch_fp32.parity.npy")
    out = {}
    for b in BACKENDS[1:]:
        path = work / f"{model_id}.{b}.parity.npy"
        if path.exists():
            out[f"{b}_vs_torch_fp32"] = emb.cosine_parity(ref, np.load(path))
    out["onnx_int8_vs_onnx_fp32"] = emb.cosine_parity(
        np.load(work / f"{model_id}.onnx_fp32.parity.npy"), np.load(work / f"{model_id}.onnx_int8.parity.npy")
    )
    out["sentence_mix"] = "Greek, English, Greeklish and mixed-script/punctuation sentences (see PARITY_SENTENCES)"
    return out


def int8_vs_fp32_paired(runs: dict, n_boot: int) -> dict:
    """Paired recall@4 difference (onnx_int8 - torch_fp32) per condition and mode."""
    a, b = runs["onnx_int8"]["quality"], runs["torch_fp32"]["quality"]
    return {c: {m: paired_ci(a[c][m]["recall"], b[c][m]["recall"], n_boot) for m in MODES} for c in CONDITIONS}


def metadata(specs: list[emb.EmbedderSpec], n_boot: int) -> dict:
    """Full metadata block (several models, so model/revision/quant list them all)."""
    import onnxruntime
    import torch
    import transformers

    from edge_llm.common.env import git_sha, hardware_info

    hw = hardware_info()
    return {
        "device": hw["device"], "soc": hw["soc"], "os": hw["os"], "ram_gb": hw["ram_gb"],
        "runtime": "torch + onnxruntime (CPUExecutionProvider)",
        "runtime_version": f"torch {torch.__version__}, onnxruntime {onnxruntime.__version__}, "
                           f"transformers {transformers.__version__}, python {platform.python_version()}",
        "model": ", ".join(s.repo for s in specs), "model_revision": ", ".join(f"{s.id}@{s.revision}" for s in specs),
        "quant": "torch fp32 / onnx fp32 / onnx int8 (ORT dynamic quantisation, QInt8 weights)",
        "ctx": f"max_length {', '.join(f'{s.id}={s.max_length}' for s in specs)}", "threads": THREADS,
        "prompt_length": f"queries of 5-20 words, no generation; latency over {LAT_QUESTIONS} Greek questions",
        "run_count": f"{REPEATS} repeats x {LAT_QUESTIONS} questions after {WARMUP} warmup; quality 1 run",
        "date": date.today().isoformat(), "git_sha": git_sha(), "measurement_kind": "desktop_proxy",
        "corpus": "data/eval/synthetic_retrieval (64 passages, 128 Greek + 40 English questions, synthetic)",
        "k": K, "candidates": CANDIDATES, "n_boot": n_boot, "licence_status": "unverified",
    }  # fmt: skip


CAVEATS = [
    LABEL,
    "Synthetic invented corpus of 64 passages and one gold passage per question: every confidence interval is "
    "wide, many differences between embedders or backends are inside the noise, and nothing here selects a ship "
    "model.",
    "Greek/English questions were written by the same author as the passages; Greeklish is rule-generated by the "
    "same author's transliterator. Optimistic; not real farmer language.",
    "Hybrid on English questions is effectively dense only: BM25 shares no tokens with Greek passages.",
    "Latency is single-query on a desktop CPU with 4 threads (laptop, not a phone); peak RSS is the process peak "
    "working set including the Python runtime; the index sizes are for 64 passages (scale linearly).",
    "All licences are unverified (data/registry/embedders.yaml); weights are not committed. Retrieval is scored "
    "with the fp32 index for every backend; INT8 refers to the encoder weights.",
]


def orchestrate(ids: list[str], out_dir: Path, n_boot: int) -> None:
    """Prepare, run every worker, aggregate, write the report."""
    from edge_llm.common.report import write_results

    specs = emb.load_specs()
    chosen = [specs[i] for i in ids]
    work = MODELS / "work"
    work.mkdir(parents=True, exist_ok=True)
    results: dict = {"embedders": {}, "not_evaluated": {
        s.id: s.status for s in specs.values() if not s.evaluated}}  # fmt: skip
    for spec in chosen:
        run_sub(["--prepare", spec.id])
        runs = {}
        for b in BACKENDS:
            rf = work / f"{spec.id}.{b}.json"
            run_sub(["--worker", spec.id, b, str(rf)])
            runs[b] = json.loads(rf.read_text(encoding="utf-8"))
        results["embedders"][spec.id] = {
            "backends": {b: summarise(r, n_boot) for b, r in runs.items()},
            "int8_minus_torch_fp32_recall_at_4": int8_vs_fp32_paired(runs, n_boot),
            "cosine_parity_on_sentences": parity_summary(spec.id, work),
        }
    meta = metadata(chosen, n_boot)
    jp, mp = write_results(out_dir / "embedder_study", results, meta, CAVEATS)
    print(f"wrote {jp} and {mp}")


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--embedders", default="multilingual-e5-small,bge-m3")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "rag")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--prepare", metavar="ID", help="internal: export + quantise one embedder")
    ap.add_argument("--worker", nargs=3, metavar=("ID", "BACKEND", "RESULT_FILE"), help="internal: one run")
    args = ap.parse_args()
    if args.prepare:
        print(json.dumps(prepare(args.prepare)))
    elif args.worker:
        worker(args.worker[0], args.worker[1], Path(args.worker[2]))
    else:
        orchestrate([s for s in args.embedders.split(",") if s], args.out_dir, args.n_boot)


if __name__ == "__main__":
    main()
