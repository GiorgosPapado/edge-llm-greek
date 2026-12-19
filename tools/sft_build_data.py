"""Build the invented SFT data (phases A2a and A2b). CPU-only, deterministic; needs no weights, GPU or network.

    python tools/sft_build_data.py answers                     # A2a: sft_answers.v0.jsonl + review sheet + manifest
    python tools/sft_build_data.py review --reviewer NAME      # after the owner filled the review sheet
    python tools/sft_build_data.py build [--tokenizer DIR --max-seq 2048]   # A2b: synthetic_sft.v0.jsonl + manifest

Inputs are the allowlist of `edge_llm.train.sft_data.ALLOWED_INPUTS` (old invented set, dev side only, and the answers
file). Outputs go to data/train/. `answers` never overwrites an owner-filled review sheet. The tokenizer is optional
(`tokenizers` package, tokenizer.json in DIR); without it only character lengths are reported and the token checks
(parity, max_seq) are recorded as NOT RUN in the manifest. Files are written with LF line endings.

OWNER SPOT-CHECK (answers are 'unreviewed' until this is done; reports must say so):
  1. open data/train/sft_answers.v0.review.csv (UTF-8; Excel or any editor);
  2. for every row with sampled=yes (25%, more is welcome; at least 20% of ALL rows must carry a verdict) read the
     question, passage and answer, then fill owner_verdict: ok / fix / reject (note in owner_note);
  3. python tools/sft_build_data.py review --reviewer "<your name>"  -> writes sft_answers.v0.review_status.json
     status 'spot-checked' only when nothing is fix/reject; otherwise fix the rule and regenerate (answers file changes
     invalidate the status because it is bound to the answers file sha256).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from make_eval_variants import greeklish_of  # noqa: E402

from edge_llm.common.env import git_sha  # noqa: E402
from edge_llm.common.report import report_paths, write_results  # noqa: E402
from edge_llm.train import sft_build as sb  # noqa: E402
from edge_llm.train import sft_data as sd  # noqa: E402

TRAIN_DIR = ROOT / "data" / "train"
ANSWERS = ROOT / sd.ANSWERS_FILE
REVIEW_CSV = TRAIN_DIR / "sft_answers.v0.review.csv"
REVIEW_STATUS = TRAIN_DIR / "sft_answers.v0.review_status.json"
ANSWERS_MANIFEST = TRAIN_DIR / "sft_answers.v0.manifest"
DATASET = TRAIN_DIR / "synthetic_sft.v0.jsonl"
DATASET_MANIFEST = TRAIN_DIR / "synthetic_sft.v0.manifest"
DEFAULT_MAX_SEQ = 2048
NA = "n/a (data artefact, no model run)"
CONTEXT_CONSTRUCTION = (
    "Contexts use the eval's own retrieval (compress.task_eval.build_retriever: BM25 top-4, ties to the lower index, "
    "with greeklish_query_fn for Greeklish queries) over the passages of the example's split only (train or val; "
    "test-side and held-out passages never enter). answer: BM25 top-4 with the gold at its natural rank, or, when BM25 "
    "misses it, inserted into the top-3 at a seeded position (gold_forced). refusal_gold_not_retrieved: an answerable "
    "variant shown BM25 top-4 of the pool without its gold passage. refusal_on_topic_no_gold: authored near_domain "
    "out-of-corpus questions, or answerable variants with the gold and all fact-bearing passages removed; neither "
    "invents a question or a fact. refusal_off_domain: authored off_domain/chitchat out-of-corpus questions. "
    "Every example carries base_qid; the split is by gold passage (answerable) or topic group (out-of-corpus)."
)


def _write_lf(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))


def _metadata() -> dict[str, Any]:
    return {
        "device": NA, "soc": NA, "os": NA, "runtime": "none (python data build)", "runtime_version": NA,
        "model": "none", "model_revision": "none", "quant": "none", "ctx": NA, "threads": 1,
        "prompt_length": "see counts / percentiles in results", "run_count": 1, "date": date.today().isoformat(),
        "git_sha": git_sha(), "measurement_kind": "desktop_proxy",
    }  # fmt: skip


def _write_manifest(base: Path, results: dict[str, Any], caveats: list[str]) -> None:
    write_results(base, results, _metadata(), caveats)
    for path in report_paths(base):  # write_results uses the platform line ending; the repo wants LF
        path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))


def _status_doc() -> dict[str, Any] | None:
    return json.loads(REVIEW_STATUS.read_text(encoding="utf-8")) if REVIEW_STATUS.is_file() else None


def cmd_answers(_: argparse.Namespace) -> int:
    old = sd.load_old_dev(ROOT)
    rows = sd.build_answer_rows(old)
    text = sd.dump_jsonl(rows)
    _write_lf(ANSWERS, text)
    sheet = sd.review_sheet_rows(rows, old.passages)
    if REVIEW_CSV.is_file() and any(r["owner_verdict"] for r in sd.read_review_csv(REVIEW_CSV)):
        print(f"{REVIEW_CSV} holds owner verdicts: not overwritten (delete it to regenerate)")
    else:
        sd.write_review_csv(REVIEW_CSV, sheet)
    n = len(rows)
    sampled = sum(r["sampled"] == "yes" for r in sheet)
    results = {
        "answers_file": sd.ANSWERS_FILE, "answers_sha256": sd.sha256_text(text), "n_answers": n,
        "per_language": {k: sum(r["language"] == k for r in rows) for k in ("el", "en")},
        "per_split": {k: sum(r["split"] == k for r in rows) for k in ("train", "val")},
        "extraction": {k: sum(r["extraction"] == k for r in rows) for k in ("sentences", "whole_passage")},
        "needs_disclaimer": sum(r["needs_disclaimer"] for r in rows),
        "dev_passages": len(old.passages), "test_passages_dropped_at_load": old.n_test_passages_dropped,
        "review": {"status": sd.review_status(text, _status_doc()), "sample_share": sd.REVIEW_SAMPLE_SHARE,
                   "n_sampled": sampled, "min_checked_share": sd.MIN_REVIEW_SHARE, "sheet": REVIEW_CSV.name},
        "refusal_target": sd.REFUSAL_TARGET, "refusal_target_sha256": sd.sha256_text(sd.REFUSAL_TARGET),
        "origin": sd.ORIGIN,
    }  # fmt: skip
    caveats = [
        "INVENTED passages and EXTRACTIVE answers: pipeline validity, not agronomic quality",
        "answers are 'unreviewed' until the owner spot-check (>= 20%) is recorded; never report as verified",
        "needs_disclaimer is a stem/dose heuristic (system rule 6), visible per row in the review sheet",
    ]
    _write_manifest(ANSWERS_MANIFEST, results, caveats)
    print(f"{n} answers, sha256 {results['answers_sha256']}, {sampled} marked for review; status "
          f"{results['review']['status']}")  # fmt: skip
    return 0


def cmd_review(args: argparse.Namespace) -> int:
    text = ANSWERS.read_text(encoding="utf-8")
    answers = [json.loads(line) for line in text.splitlines() if line.strip()]
    verdict = sd.evaluate_review(sd.read_review_csv(REVIEW_CSV), answers)
    doc = {**verdict, "reviewer": args.reviewer, "date": date.today().isoformat(),
           "answers_sha256": sd.sha256_text(text), "review_csv": REVIEW_CSV.name}  # fmt: skip
    _write_lf(REVIEW_STATUS, json.dumps(doc, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(verdict, ensure_ascii=False))
    return 0 if verdict["status"] == "spot-checked" else 1


def _encoder(tokenizer_dir: str):
    from tokenizers import Tokenizer  # lazy: optional dependency

    tok = Tokenizer.from_file(str(Path(tokenizer_dir) / "tokenizer.json"))
    return lambda s: tok.encode(s).ids


def cmd_build(args: argparse.Namespace) -> int:
    old = sd.load_old_dev(ROOT)
    answers = sd.load_answers(ROOT)
    examples, dropped = sb.build_examples(old, answers, greeklish_of)
    token_stats: dict[str, Any] = {"status": "NOT RUN: no --tokenizer given (parity and max_seq unchecked)"}
    if args.tokenizer:
        examples, token_stats = sb.token_checks(examples, _encoder(args.tokenizer), args.max_seq)
        token_stats["status"] = "run"
        token_stats["tokenizer_dir"] = Path(args.tokenizer).as_posix()
        token_stats["max_seq_check"] = (
            f"passed: {token_stats['dropped_over_length']} examples over max_seq {args.max_seq}"
            if not token_stats["dropped_over_length"]
            else f"{token_stats['dropped_over_length']} examples over max_seq {args.max_seq} were dropped"
        )
    sb.assert_no_empty(examples)
    text = sd.dump_jsonl(examples)
    out = Path(args.out)
    _write_lf(out, text)
    answers_text = ANSWERS.read_text(encoding="utf-8")
    review = sd.review_status(answers_text, _status_doc())
    char_lengths = [len(e["prompt"]) + len(e["completion"]) for e in examples]
    results = {
        "dataset_file": out.relative_to(ROOT).as_posix() if out.is_relative_to(ROOT) else out.name,
        "dataset_sha256": sd.sha256_text(text), "answers_sha256": sd.sha256_text(answers_text),
        "answers_review_status": review, "counts": sb.counts(examples), "dropped": dropped,
        "char_length_percentiles": sb.percentiles(char_lengths), "tokens": token_stats,
        "split": {"old_set": "gate-cal-seed0-dev0.6 dev side", "train_val": f"split_clusters seed {sd.TRAIN_SEED}, "
                  f"{sd.TRAIN_FRACTION} by passage (answerable) and by topic group (out-of-corpus)",
                  "test_passages_dropped_at_load": old.n_test_passages_dropped},
        "inputs": list(sd.ALLOWED_INPUTS), "seed": sb.SEED, "refusal_target": sd.REFUSAL_TARGET,
        "context_construction": CONTEXT_CONSTRUCTION,
        "refusal_plan": {"refusal_share_target": sb.REFUSAL_SHARE, "gold_absent_share_of_answerable_variants":
                         sb.GOLD_ABSENT_SHARE, "on_topic_share_of_remaining_refusals": sb.ON_TOPIC_SHARE_OF_REST},
        "not_built": dropped,
    }  # fmt: skip
    c = results["counts"]
    refusal = c["refusal_breakdown"]
    n_ref = sum(refusal.values())
    results["refusal_breakdown"] = {**refusal, "on_topic_share": round(
        (refusal[sb.KIND_ON_TOPIC] + refusal[sb.KIND_GOLD_ABSENT]) / n_ref, 4) if n_ref else None}  # fmt: skip
    dq, da = c["distinct_base_questions_per_split"], c["distinct_answers_per_split"]
    results["warnings"] = [
        f"rows are not independent: train has ~{da.get('train')} distinct answers and val ~{da.get('val')} "
        f"(the four script variants of one base question share one answer); distinct base questions per split: "
        f"{dq.get('train')} train / {dq.get('val')} val; val gives ~{da.get('val')} independent answerable questions, "
        "so the val loss is an overfitting alarm, not a generalisation estimate",
    ]
    caveats = [
        f"TINY: {c['n_examples']} examples from {len(old.passages)} dev passages "
        f"({c['n_distinct_train_passages']} train / {c['n_distinct_val_passages']} val): memorisation risk is high; "
        f"only ~{da.get('train')} distinct train answers / ~{da.get('val')} val answers; every passage appears in all "
        "four scripts and in refusal examples; the val loss is an overfitting alarm only",
        "INVENTED corpus, same author and topics as the v1 eval set: gains may reflect style match, not transfer",
        "targets are EXTRACTIVE reference answers, status " + review + " (the owner has NOT reviewed them unless "
        "'spot-checked'); lexical key-fact presence is not correctness",
        "contexts are BM25 top-4 (the eval's retrieval, task_eval.build_retriever + greeklish_query_fn) over the "
        "example's own split pool only (28 train / 10 val passages vs 64 in the eval corpus): neighbours are fewer "
        "and the pools are small, so train contexts remain easier than the eval's; English questions retrieve "
        "nothing (no word overlap) so their answer contexts hold the gold only (context_mode gold_forced)",
        "on-topic refusals reuse existing questions (authored near_domain ones, or answerable ones with the gold "
        "and every fact-bearing passage removed): no new question or fact was written; whether a near_domain "
        "question is truly unanswerable by the passages rests on its authoring, not on a new check",
        "gold-absent refusal share is " + f"{sb.GOLD_ABSENT_SHARE:.0%} of answerable variants, not 20%: 20% would make "
        "them 3/4 of all refusals at a 25% refusal share and crowd out off-domain ones",
        "Greeklish questions are rule-generated (tools/make_eval_variants.greeklish_of); informal and English "
        "questions come from the committed files",
    ]  # fmt: skip
    _write_manifest(DATASET_MANIFEST, results, caveats)
    print(f"{c['n_examples']} examples, sha256 {results['dataset_sha256']}, refusal share {c['refusal_share']}")
    return 1 if token_stats.get("tokenisation_mismatches") else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("answers").set_defaults(fn=cmd_answers)
    rv = sub.add_parser("review")
    rv.add_argument("--reviewer", required=True)
    rv.set_defaults(fn=cmd_review)
    b = sub.add_parser("build")
    b.add_argument("--tokenizer", help="directory with tokenizer.json (optional)")
    b.add_argument("--max-seq", type=int, default=DEFAULT_MAX_SEQ)
    b.add_argument("--out", default=str(DATASET))
    b.set_defaults(fn=cmd_build)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
