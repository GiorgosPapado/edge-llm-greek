"""Not-found gate calibration study (P1): in-corpus vs out-of-corpus score distributions on the phone's setup.

DESKTOP PROXY, NOT A PHONE MEASUREMENT; INVENTED corpus and questions; PROVISIONAL threshold. Setup mirrored from the
S25 test build: bundle built as tools/build_app_assets.py does (passages -> 900/120 chunks -> torch fp32 e5-small
passage vectors, fp32 index, BM25), queries encoded by the e5-small ONNX int8 encoder with the `query: ` prefix and
the Greeklish query transform of app/lib/text/query_transform.dart (variants retrieved, best score over variants).
Reference row: the same with torch fp32 query encoding.

Scores (higher = more answerable): S1 best dense cosine, S2 margin over the next 19, S3 z-score over all passage
cosines, S4 logit(S1, best BM25) fitted on dev. Protocol: split by gold passage / topic group, threshold and score
chosen on dev (FRR <= --max-frr, then minimal false accepts), test evaluation ledger-guarded (runs/test_ledger.jsonl).

Usage:
  python tools/gate_calibration.py [--dev-only] [--reuse-features] [--n-boot 2000] [--max-frr 0.05]
--dev-only never touches the test split and writes under runs/ only. --refresh-descriptive re-writes the committed
results with extra descriptive/dev-only sections and never evaluates the test split. Needs the `embed` extra and
models in models/embed/ (the worker subprocess is skipped with a clear error when they are missing).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import tempfile
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import numpy as np  # noqa: E402

from edge_llm.eval import gate_report as gr  # noqa: E402
from edge_llm.rag import gate  # noqa: E402

DATA = ROOT / "data" / "eval" / "synthetic_retrieval"
OOC = ROOT / "data" / "eval" / "out_of_corpus" / "questions.jsonl"
RUNS = ROOT / "runs" / "gate_calibration"
MODEL_ID = "multilingual-e5-small"
BACKENDS = ("onnx_int8", "torch_fp32")  # first = the phone's query encoder, second = reference
THREADS = 4
WORKER_TIMEOUT_S = 1800
SEED = 0
DEV_FRACTION = 0.6
PHONE_QID = "ooc-001-el_informal"
GOLD_WATCH = ("syn-002", "syn-041")  # questions the 0.6B model refused on the phone
LABEL = "desktop proxy, not a phone measurement; INVENTED corpus; provisional threshold"
CAVEATS = [
    LABEL,
    "Passages and both question sets are invented by one author (data/eval/synthetic_retrieval, "
    "data/eval/out_of_corpus): optimistic, not real farmer language; 64 passages, 32 topic groups, so every "
    "interval is wide and the dev/test split has only ~26 test passages and ~13 test topic groups.",
    "Threshold and score are chosen on dev only; the test split evaluation is ledger-guarded (the ledger "
    "runs/test_ledger.jsonl is local and gitignored; its line hash is committed in "
    "results/rag/gate_calibration_ledger.txt). Distributions and descriptive AUCs use all items and nothing is "
    "chosen from them. Dev numbers are optimistic.",
    "In-corpus clusters are split by gold passage, so a topic pair can straddle dev/test (known limitation; a fix "
    "needs a new test split).",
    "Multiple comparisons: S2, S3 and S4 are each compared with S1 using an unadjusted 95% CI; with three "
    "comparisons the chance that at least one CI excludes 0 by luck is higher than 5%.",
    "FRR/FAR are descriptive of THIS invented test; real farmer questions are probably harder.",
    "The threshold is specific to this embedder, quantisation, corpus and query transform; it must not be reused "
    "for other corpora. Status stays 'provisional_synthetic' at best, never 'calibrated'.",
    "Single run, single seed (0), single desktop CPU; the phone's Dart tokenizer and ONNX build differ slightly "
    "from this run (int8 vs fp32 cosine parity 0.98-0.99 in embedder_study).",
    "Greeklish in-corpus questions are rule-generated (tools/make_greeklish_fixtures.py), informal Greek is "
    "rule-derived (tools/make_eval_variants.py); the four variants of one out-of-corpus question share a topic group.",
]


def load_jsonl(path: Path) -> list[dict]:
    """Read a JSONL file."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_items() -> list[dict]:
    """All questions: in-corpus (el, el_informal, en, greeklish) and out-of-corpus, with set/cluster fields."""
    from greeklish_retrieval import SCHEMES, greeklish_version

    items: list[dict] = []
    el = load_jsonl(DATA / "questions.jsonl")
    sources = [("el", el), ("el_informal", load_jsonl(DATA / "questions_el_informal.jsonl")),
               ("en", load_jsonl(DATA / "questions_en.jsonl"))]  # fmt: skip
    for lang, rows in sources:
        items += [{"qid": q["qid"], "text": q["question"], "set": "in", "language": lang,
                   "cluster": "p:" + q["gold"][0], "gold": q["gold"][0], "kind": "answerable"} for q in rows]
    for i, q in enumerate(el):
        text = greeklish_version(q["question"], SCHEMES[i % len(SCHEMES)], 0, q["qid"])
        items.append({"qid": q["qid"] + "-gl", "text": text, "set": "in", "language": "greeklish",
                      "cluster": "p:" + q["gold"][0], "gold": q["gold"][0], "kind": "answerable"})
    for q in load_jsonl(OOC):
        items.append({"qid": q["qid"], "text": q["question"], "set": "out", "language": q["language"],
                      "cluster": "g:" + q["topic_group"], "gold": None, "kind": q["kind"]})
    return items


def retrieval_variants(question: str, vocab) -> list[str]:
    """Python port of app/lib/text/query_transform.dart `retrievalVariants` (retrieval-side query rewriting)."""
    from edge_llm.text.greeklish import process
    from edge_llm.text.normalize import normalize

    res = process(question, vocab)
    out: list[str] = []

    def add(v: str) -> None:
        if v.strip() and v not in out:
            out.append(v)

    for m in res.matching_texts:
        if m == normalize(question):
            add(question)
        elif m == normalize(res.converted_text):
            add(res.converted_text)
        else:
            add(m)
    if not out or question not in out:
        add(question)
    return out


def build_chunks() -> list:
    """Chunks exactly as `build-index` makes them for the bundled corpus (passages.jsonl, 900/120)."""
    import shutil

    from edge_llm.rag.build import chunk_corpus, read_corpus

    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy(DATA / "passages.jsonl", Path(tmp) / "passages.jsonl")
        return chunk_corpus(read_corpus(Path(tmp)))


def item_features(cos_per_variant: list[np.ndarray], bm25_per_variant: list[float]) -> dict:
    """S1, S2, S3 (best over variants) and the best BM25 score for one question."""
    return {
        "S1": gate.best_over_variants([gate.best_cosine(c.tolist()) for c in cos_per_variant]),
        "S2": gate.best_over_variants([gate.margin(c.tolist()) for c in cos_per_variant]),
        "S3": gate.best_over_variants([gate.zscore(c.tolist()) for c in cos_per_variant]),
        "bm25": max(bm25_per_variant) if bm25_per_variant else 0.0,
    }


def worker(backend: str, out: Path) -> None:
    """Compute per-question features for one query-encoder backend and write them as JSON."""
    from embedder_study import MODELS, make_encoder

    from edge_llm.rag import embedders as emb
    from edge_llm.rag.bm25 import BM25Index
    from edge_llm.rag.dense import DenseIndex
    from edge_llm.text.greeklish import Vocabulary

    spec = emb.load_specs()[MODEL_ID]
    if not (MODELS / MODEL_ID).exists():
        raise SystemExit(f"model files missing: {MODELS / MODEL_ID} (see download_model in edge_llm.rag.embedders)")
    chunks = build_chunks()
    passage_emb = emb.embedder_from_spec(spec, make_encoder(MODEL_ID, "torch_fp32", spec.max_length))
    index = DenseIndex.from_vectors(passage_emb.embed_passages([c.text for c in chunks]), "fp32")
    query_emb = passage_emb if backend == "torch_fp32" else emb.embedder_from_spec(
        spec, make_encoder(MODEL_ID, backend, spec.max_length))
    bm25 = BM25Index.build([c.text for c in chunks])
    vocab = Vocabulary.from_texts([c.text for c in chunks])
    items = load_items()
    variants = [retrieval_variants(it["text"], vocab) for it in items]
    uniq = sorted({v for vs in variants for v in vs})
    vecs = dict(zip(uniq, query_emb.embed_queries(uniq), strict=True))
    for it, vs in zip(items, variants, strict=True):
        cos = [index.similarities(vecs[v]) for v in vs]
        it.update(item_features(cos, [max((s for _, s in bm25.top_k(v, 1)), default=0.0) for v in vs]))
        best = int(np.argmax([c.max() for c in cos]))
        it["top4"] = [chunks[int(j)].doc_id for j in np.argsort(-cos[best], kind="stable")[:4]]
        it["variants"] = vs
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"backend": backend, "n_chunks": len(chunks), "items": items}, ensure_ascii=False),
                   encoding="utf-8")


def run_worker(backend: str, out: Path) -> None:
    """Run `worker` in a subprocess with a hard timeout."""
    cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", backend, str(out)]
    done = subprocess.run(cmd, timeout=WORKER_TIMEOUT_S, check=False)
    if done.returncode != 0:
        raise RuntimeError(f"worker {backend} failed with exit code {done.returncode}")


def data_snapshot_hash() -> str:
    """SHA-256 over the question and passage files this study reads."""
    h = hashlib.sha256()
    for p in (DATA / "passages.jsonl", DATA / "questions.jsonl", DATA / "questions_en.jsonl",
              DATA / "questions_el_informal.jsonl", OOC):  # fmt: skip
        h.update(p.name.encode() + b"\0" + p.read_bytes())
    return h.hexdigest()


def metadata(n_boot: int, max_frr: float, n_items: int) -> dict:
    """Full metadata block."""
    import onnxruntime
    import torch
    import transformers

    from edge_llm.common.env import git_sha, hardware_info
    from edge_llm.rag import embedders as emb

    spec = emb.load_specs()[MODEL_ID]
    hw = hardware_info()
    return {
        "device": hw["device"], "soc": hw["soc"], "os": hw["os"], "ram_gb": hw["ram_gb"],
        "runtime": "onnxruntime (CPUExecutionProvider) query encoder; torch fp32 passage index and reference",
        "runtime_version": f"torch {torch.__version__}, onnxruntime {onnxruntime.__version__}, "
                           f"transformers {transformers.__version__}, python {platform.python_version()}",
        "model": spec.repo, "model_revision": f"{spec.id}@{spec.revision}",
        "quant": "queries: onnx int8 (ORT dynamic QInt8); passages: torch fp32, fp32 index (as build_app_assets.py)",
        "ctx": f"max_length {spec.max_length}", "threads": THREADS,
        "prompt_length": "queries of 1-20 words, no generation",
        "run_count": f"1 run, seed {SEED}, dev fraction {DEV_FRACTION}, n_boot {n_boot}",
        "date": date.today().isoformat(), "git_sha": git_sha(), "measurement_kind": "desktop_proxy",
        "corpus": "data/eval/synthetic_retrieval passages (64, INVENTED) + data/eval/out_of_corpus (128, INVENTED)",
        "n_questions": n_items, "max_frr_target": max_frr, "n_boot": n_boot, "licence_status": "unverified",
        "label": LABEL, "data_snapshot_hash": data_snapshot_hash(),
    }


def load_records(path: Path) -> list[dict]:
    """Feature records from a worker file."""
    return json.loads(path.read_text(encoding="utf-8"))["items"]


def watch_ids(recs: list[dict]) -> dict[str, str]:
    """qid -> tag for the in-corpus questions whose gold is syn-002 or syn-041."""
    return {r["qid"]: r["gold"] for r in recs if r["set"] == "in" and r["gold"] in GOLD_WATCH}


def pre_test_report(recs: list[dict], dev: list[dict], test: list[dict], args: argparse.Namespace) -> dict:
    """Everything that does not touch the test split: descriptive sections, dev AUCs, dev thresholds, selection."""
    dev_auc = gr.auc_report(dev, gr.SCORES, args.n_boot, SEED)
    ops = gr.dev_operating_points(dev, args.max_frr)
    selection = gr.select_score(dev_auc, ops)
    chosen = selection["kept"]
    ins_dev = [r for r in dev if r["set"] == "in"]
    return {
        "design": {
            "n_questions": len(recs), "n_dev": len(dev), "n_test": len(test), "dev_fraction": DEV_FRACTION,
            "seed": SEED, "split": "dev/test by gold passage (answerable) and by topic group (out-of-corpus)",
            "n_dev_in": len(ins_dev), "n_dev_out": len(dev) - len(ins_dev), "max_frr_on_dev": args.max_frr,
            "operating_point_rule": "highest threshold with FRR <= max_frr on dev in-corpus (minimises dev FAR); "
                                    "PROVISIONAL, owner has not confirmed",
        },
        "distributions_all_items": gr.distributions(recs),
        "band_test_all_items": gr.band_test(recs),
        "auc_all_items_descriptive": gr.all_items_auc(recs, args.n_boot, SEED),
        "s1_auc_by_language_all_items": gr.s1_auc_by_language(recs, args.n_boot, SEED),
        "dev": {
            "auc": dev_auc, "operating_points": ops, "selection": selection,
            "placeholder_0.3": gr.gate_rates(dev, "S1", gr.PLACEHOLDER_THRESHOLD, args.n_boot, SEED),
            "curve_S1": gr.curve(dev, "S1", gr.grid_for(recs, "S1")),
            "curve_chosen": gr.curve(dev, chosen, gr.grid_for(recs, chosen)) if chosen != "S1" else "same as S1",
        },
        "chosen_score": chosen,
    }


def evaluate_test_split(recs: list[dict], test: list[dict], pre: dict, n_boot: int) -> dict:
    """The single test-split evaluation of the frozen config (dev-chosen score and thresholds)."""
    ops = pre["dev"]["operating_points"]
    thresholds = {n: op["threshold"] for n, op in ops.items() if op}
    chosen = pre["chosen_score"]
    if chosen not in thresholds:
        raise RuntimeError(f"no dev threshold exists for {chosen}: cannot evaluate the test split")
    out = gr.evaluate_split(test, chosen, thresholds, n_boot, SEED)
    out["curve_S1"] = gr.curve(test, "S1", gr.grid_for(recs, "S1"))
    out["special_items"] = gr.special_items(
        recs, {"placeholder_0.3": gr.PLACEHOLDER_THRESHOLD, "dev_threshold_S1": thresholds["S1"]},
        PHONE_QID, watch_ids(recs))
    return out


def recommendation(pre: dict, test: dict | None) -> list[str]:
    """Plain-language findings derived from the numbers (no claim beyond them)."""
    band = pre["band_test_all_items"]
    lines = [
        f"Placeholder 0.3 refused {band['out_of_corpus_refused_by_placeholder']} of {band['n_out_of_corpus']} "
        f"out-of-corpus questions and {band['in_corpus_refused_by_placeholder']} of {band['n_in_corpus']} "
        f"in-corpus questions (all items, S1; query variants included).",
        f"Kept score: {pre['chosen_score']} (rule: paired AUC gain over S1 has a CI above 0 on dev AND lower dev "
        "false-accept rate; otherwise S1).",
    ]
    if test is not None:
        lo = test["auc"][pre["chosen_score"]]["ci95"]
        lines.append(f"Test AUC of the kept score: {test['auc'][pre['chosen_score']]['auc']} (95% CI {lo}).")
        if lo is None or lo[0] < gr.MIN_TEST_AUC_LOWER:
            lines.append(f"Test AUC CI lower bound is below {gr.MIN_TEST_AUC_LOWER} (owner to confirm the bound): "
                         "no score separates well enough; gate status stays 'placeholder'.")
        else:
            lines.append("Status may be 'provisional_synthetic' only; never 'calibrated' on this invented data.")
        lines += delta_lines(pre["chosen_score"], test)
    lines.append(
        "'Refuses nothing' (placeholder 0.3) was only checked for sentence-length, well-formed questions: gibberish, "
        "one-word and empty queries were not tested.")
    return lines


def delta_lines(chosen: str, test: dict) -> list[str]:
    """The kept score's test AUC delta against S1 with its CI, plus the multiple-comparisons caveat."""
    if chosen == "S1":
        return []
    d = test["auc"][chosen].get("delta_vs_S1")
    if not d:
        return []
    verdict = "excludes 0" if d["excludes_zero"] else "includes 0"
    return [
        f"Test AUC delta {chosen} minus S1: {d['delta']} (95% CI {d['ci95']}, {verdict}). Unadjusted: S2, S3 and S4 "
        "were each compared with S1 (three comparisons, no multiplicity correction).",
    ]


def refresh_descriptive(args: argparse.Namespace) -> int:
    """Add descriptive/dev-only sections to the committed results WITHOUT touching the test split.

    Loads `results/rag/gate_calibration.json` (its `test` section and every existing number are kept verbatim), reads
    the feature files under runs/gate_calibration/, and adds: false-accept by out-of-corpus kind on DEV at the dev S2
    threshold, a sensitivity row for the torch fp32 query encoder at that frozen threshold (descriptive, all items,
    nothing chosen), and the rewritten recommendation list. No ledger access, no test evaluation.
    """
    from edge_llm.common.env import git_sha
    from edge_llm.common.report import write_results

    path = args.out_dir / "gate_calibration.json"
    old = json.loads(path.read_text(encoding="utf-8"))
    res = old["results"]
    if "test" not in res:
        raise SystemExit("committed results have no test section; refusing to refresh (run the full study first)")
    recs = load_records(RUNS / f"features_{BACKENDS[0]}.json")
    dev, test = gr.split_records(recs, DEV_FRACTION, SEED)
    gr.add_s4(dev, test, SEED)
    chosen = res["pre_test"]["chosen_score"]
    thr = res["pre_test"]["dev"]["operating_points"][chosen]["threshold"]
    ref = load_records(RUNS / f"features_{BACKENDS[1]}.json")
    res["pre_test"]["dev"]["false_accept_by_kind"] = {
        "note": f"DEV items only, {chosen} at the dev threshold; descriptive, chooses nothing. Few items per kind.",
        **gr.far_by_kind(dev, chosen, thr, args.n_boot, SEED),
    }
    res["reference_torch_fp32"]["at_shipped_threshold_all_items"] = {
        "note": f"DESCRIPTIVE, all items (dev and test), no selection: {chosen} computed from the torch fp32 query "
                f"encoder at the shipped threshold {gr.r4(thr)} (chosen with the onnx int8 query encoder). Shows how "
                "far the threshold moves with the encoder; not a test-split evaluation.",
        "overall": gr.gate_rates(ref, chosen, thr, args.n_boot, SEED),
        "per_language": gr.per_language_rates(ref, chosen, thr, args.n_boot, SEED),
        "false_accept_by_kind": gr.far_by_kind(ref, chosen, thr, args.n_boot, SEED),
    }
    res["recommendation"] = recommendation(res["pre_test"], res["test"])
    meta = dict(old["metadata"], descriptive_sections_refreshed=date.today().isoformat(),
                refresh_git_sha=git_sha(),
                refresh_note="added false_accept_by_kind, at_shipped_threshold_all_items, recommendation, caveats; "
                             "test section and all other numbers unchanged (no test evaluation)")
    jp, mp = write_results(args.out_dir / "gate_calibration", res, meta, CAVEATS)
    print(f"refreshed {jp} and {mp}; test split not evaluated")
    return 0


def ledger_config(args: argparse.Namespace) -> dict:
    """The frozen config whose test evaluation is logged."""
    from edge_llm.common.env import git_sha

    return {
        "code_commit": git_sha(), "data_snapshot_hash": data_snapshot_hash(),
        "prompt_hash": "none: retrieval only, no generation", "split_id": f"gate-cal-seed{SEED}-dev{DEV_FRACTION}",
        "max_frr": args.max_frr, "n_boot": args.n_boot, "scores": list(gr.SCORES), "backend": BACKENDS[0],
    }


def reference_report(recs: list[dict], n_boot: int) -> dict:
    """torch fp32 query-encoder reference: descriptive only (no test-split evaluation)."""
    return {
        "note": "torch fp32 query encoder with the same fp32 index; descriptive, all items, no threshold chosen",
        "band_test": gr.band_test(recs), "auc": gr.all_items_auc(recs, n_boot, SEED),
        "S1_distribution": gr.distributions(recs)["S1"],
    }


def near_domain_review(recs: list[dict]) -> list[dict]:
    """Top-4 retrieved passages for every near-domain Greek question (input to the reviewed_by check)."""
    return [{"qid": r["qid"], "question": r["text"], "top4": r["top4"], "S1": gr.r4(r["S1"])}
            for r in recs if r["kind"] == "near_domain" and r["language"] == "el"]


def orchestrate(args: argparse.Namespace) -> int:
    """Workers -> split -> dev analysis -> (unless --dev-only) ledger-guarded test evaluation -> results."""
    from edge_llm.common.report import write_results
    from edge_llm.eval.ledger import LedgerError, TestLedger, require_ledger_continuity

    files = {b: RUNS / f"features_{b}.json" for b in BACKENDS}
    for b, f in files.items():
        if not (args.reuse_features and f.exists()):
            run_worker(b, f)
    recs = load_records(files[BACKENDS[0]])
    dev, test = gr.split_records(recs, DEV_FRACTION, SEED)
    gr.add_s4(dev, test, SEED)
    pre = pre_test_report(recs, dev, test, args)
    results: dict = {"pre_test": pre, "reference_torch_fp32": reference_report(load_records(files[BACKENDS[1]]),
                                                                              args.n_boot),
                     "near_domain_top4_review": near_domain_review(recs)}  # fmt: skip
    if args.dev_only:
        RUNS.mkdir(parents=True, exist_ok=True)
        (RUNS / "dev_only.json").write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(recommendation(pre, None), indent=1, ensure_ascii=False))
        print(f"dev only: wrote {RUNS / 'dev_only.json'}; test split untouched")
        return 0
    ledger, cfg = TestLedger(ROOT / "runs" / "test_ledger.jsonl", root=ROOT), ledger_config(args)
    try:
        require_ledger_continuity(ledger.path, ROOT)
    except LedgerError as exc:
        print(f"ledger refused: {exc}")
        return 2
    if ledger.is_spent(cfg):
        print("test split already evaluated for this frozen config (runs/test_ledger.jsonl); refusing a second look")
        return 2
    results["test"] = evaluate_test_split(recs, test, pre, args.n_boot)
    try:
        ledger.record(cfg, {"chosen_score": pre["chosen_score"], "test_auc": results["test"]["auc"]})
    except LedgerError as exc:
        print(f"ledger refused: {exc}")
        return 2
    results["recommendation"] = recommendation(pre, results["test"])
    jp, mp = write_results(args.out_dir / "gate_calibration", results, metadata(args.n_boot, args.max_frr, len(recs)),
                           CAVEATS)
    print(f"wrote {jp} and {mp}")
    return 0


def main() -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "rag")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--max-frr", type=float, default=0.05)
    ap.add_argument("--dev-only", action="store_true", help="never touch the test split; write under runs/ only")
    ap.add_argument("--reuse-features", action="store_true", help="reuse runs/gate_calibration/features_*.json")
    ap.add_argument("--refresh-descriptive", action="store_true",
                    help="add descriptive/dev-only sections to the committed results; never evaluates the test split")
    ap.add_argument("--worker", nargs=2, metavar=("BACKEND", "OUT"), help="internal: compute features")
    args = ap.parse_args()
    if args.worker:
        worker(args.worker[0], Path(args.worker[1]))
        return 0
    if args.refresh_descriptive:
        return refresh_descriptive(args)
    return orchestrate(args)


if __name__ == "__main__":
    sys.exit(main())
