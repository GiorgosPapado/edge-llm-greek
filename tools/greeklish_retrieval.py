"""Retrieval recall@4 (BM25 only) for Greek questions vs Greeklish versions of the same questions.

SYNTHETIC corpus (data/eval/synthetic_retrieval/, invented passages, ids syn-*), BM25 only, offline, no weights.
NOT evidence of real-world Greeklish quality; desktop proxy. Greeklish questions are produced by the rule-based
transliterator in tools/make_greeklish_fixtures.py, written by the same author as the engine, so figures are
optimistic and measure this engine on this distribution only.

Conditions per question: `greek` (original), `greeklish_converted` (Greeklish -> engine with a vocabulary built from
the corpus passages only -> BM25), `greeklish_unconverted` (raw Latin text straight into BM25). Reported: recall@4 with
bootstrap CI, and paired-difference CIs (bootstrap over questions).

Usage: python tools/greeklish_retrieval.py [--out-dir results] [--n-boot N]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import subprocess
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from make_greeklish_fixtures import render  # noqa: E402

from edge_llm.common.report import write_results  # noqa: E402
from edge_llm.common.stats import bootstrap_ci  # noqa: E402
from edge_llm.eval.retrieval_metrics import recall_at_k  # noqa: E402
from edge_llm.rag.bm25 import BM25Index  # noqa: E402
from edge_llm.text.greeklish import Vocabulary, process  # noqa: E402

DATA = ROOT / "data" / "eval" / "synthetic_retrieval"
SCHEMES = ("phonetic", "visual", "latin", "typo")
K = 4
LABEL = "synthetic corpus, BM25 only, not evidence of real-world Greeklish quality, desktop proxy"
CONDITIONS = ("greek", "greeklish_converted", "greeklish_unconverted")


def load_jsonl(path: Path) -> list[dict]:
    """Read a JSONL file."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def greeklish_version(question: str, scheme: str, seed: int, qid: str) -> str:
    """Deterministic Greeklish rendering of a Greek question under one scheme."""
    return render(question, scheme, random.Random(f"{seed}/{qid}/{scheme}"))[0]


def rank(index: BM25Index, ids: list[str], query: str) -> list[str]:
    """Passage ids ranked by BM25 for `query`."""
    return [ids[i] for i, _ in index.top_k(query, K)]


def hits_for(index: BM25Index, ids: list[str], vocab: Vocabulary, questions: list[dict], scheme_of: dict[str, str],
             seed: int) -> tuple[dict[str, list[float]], dict]:  # fmt: skip
    """Per-question recall@4 for each condition (same question order), plus conversion diagnostics."""
    out: dict[str, list[float]] = {c: [] for c in CONDITIONS}
    changed = ambiguous = 0
    for q in questions:
        gl = greeklish_version(q["question"], scheme_of[q["qid"]], seed, q["qid"])
        res = process(gl, vocab)
        changed += int(res.matching_text != gl.lower())
        ambiguous += int(res.detection.ambiguous)
        texts = {"greek": q["question"], "greeklish_converted": res.matching_text, "greeklish_unconverted": gl}
        for cond, text in texts.items():
            out[cond].append(recall_at_k(rank(index, ids, text), q["gold"], K))
    n = len(questions)
    return out, {"text_changed_by_engine": round(changed / n, 4), "ambiguous_fraction": round(ambiguous / n, 4)}


def ci(values: list[float], n_boot: int, seed: int = 0) -> dict:
    """Mean with percentile bootstrap CI over questions."""
    mean, lo, hi = bootstrap_ci(values, n_boot=n_boot, seed=seed)
    return {"value": round(mean, 4), "ci95": [round(lo, 4), round(hi, 4)], "n": len(values)}


def paired(a: list[float], b: list[float], n_boot: int) -> dict:
    """Paired difference a - b per question with bootstrap CI over questions."""
    return ci([x - y for x, y in zip(a, b, strict=True)], n_boot)


def summarise(hits: dict[str, list[float]], n_boot: int) -> dict:
    """recall@4 per condition and paired differences."""
    g, c, u = (hits[k] for k in CONDITIONS)
    return {
        "recall_at_4": {k: ci(v, n_boot) for k, v in hits.items()},
        "paired_difference": {
            "greek_minus_greeklish_converted": paired(g, c, n_boot),
            "greek_minus_greeklish_unconverted": paired(g, u, n_boot),
            "greeklish_converted_minus_unconverted": paired(c, u, n_boot),
        },
    }


def git_sha() -> str:
    """Short commit hash, or 'unknown'."""
    try:
        done = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                              timeout=10, check=False)  # fmt: skip
        return done.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def evaluate(passages: list[dict], questions: list[dict], n_boot: int, seed: int = 0) -> dict:
    """Run all conditions: headline (round-robin scheme per question) and each scheme over all questions."""
    ids = [p["id"] for p in passages]
    texts = [p["text"] for p in passages]
    index = BM25Index.build(texts)
    vocab = Vocabulary.from_texts(texts)  # corpus passages only; questions never feed the vocabulary
    rr = {q["qid"]: SCHEMES[i % len(SCHEMES)] for i, q in enumerate(questions)}
    hits, diag = hits_for(index, ids, vocab, questions, rr, seed)
    result: dict = {"headline_round_robin_schemes": {**summarise(hits, n_boot), "diagnostics": diag},
                    "by_scheme": {}}  # fmt: skip
    for scheme in SCHEMES:
        h, d = hits_for(index, ids, vocab, questions, {q["qid"]: scheme for q in questions}, seed)
        result["by_scheme"][scheme] = {**summarise(h, n_boot), "diagnostics": d}
    result["vocabulary_size"] = len(vocab)
    return result


def metadata(passages_path: Path, questions_path: Path, n_questions: int, n_passages: int, n_boot: int) -> dict:
    """Full metadata block; fields that do not apply say so explicitly instead of being left out."""
    sha = hashlib.sha256(passages_path.read_bytes() + questions_path.read_bytes()).hexdigest()[:16]
    return {
        "device": "desktop CPU (generic)", "soc": platform.machine() or "unknown", "os": platform.platform(),
        "runtime": "pure Python (edge_llm.rag.bm25, edge_llm.text.greeklish)",
        "runtime_version": f"python {platform.python_version()}",
        "model": "none (lexical BM25 only, no model)", "model_revision": "n/a", "quant": "n/a", "ctx": "n/a",
        "threads": 1, "prompt_length": "n/a (retrieval over questions, no generation)", "run_count": 1,
        "date": date.today().isoformat(), "git_sha": git_sha(), "measurement_kind": "desktop_proxy",
        "corpus": "data/eval/synthetic_retrieval (synthetic)", "corpus_sha256_16": sha,
        "n_passages": n_passages, "n_questions": n_questions, "k": K, "n_boot": n_boot, "seed": 0,
        "bootstrap": "percentile, over questions, paired where stated",
    }  # fmt: skip


CAVEATS = [
    LABEL,
    "Passages and questions are invented by the engine's author; Greeklish is rule-generated by the same author's "
    "transliterator: optimistic. No real farmer Greeklish, no real corpus.",
    "The vocabulary is built from the 64 corpus passages, so most question words are in-vocabulary; with a real, "
    "larger and noisier corpus the converted condition may degrade.",
    "One gold passage per question; recall@4 equals hit rate. Single seed, single run, one rendering per question.",
    "Headline pools four schemes round-robin (phonetic, visual, latin, typo); by_scheme gives each over all questions.",
]


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--passages", type=Path, default=DATA / "passages.jsonl")
    ap.add_argument("--questions", type=Path, default=DATA / "questions.jsonl")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results")
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    passages, questions = load_jsonl(args.passages), load_jsonl(args.questions)
    res = evaluate(passages, questions, args.n_boot)
    meta = metadata(args.passages, args.questions, len(questions), len(passages), args.n_boot)
    jp, mp = write_results(args.out_dir / "greeklish_retrieval", res, meta, CAVEATS)
    print(f"wrote {jp} and {mp}")
    print(json.dumps(res["headline_round_robin_schemes"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
