"""Measure Greeklish recovery on data/eval/greeklish_fixtures.jsonl (word-level and question-level, bootstrap CI).

Writes runs/greeklish_recovery.{json,md}. runs/ is gitignored scratch output: this is NOT a committed results
file, so no Greeklish quality claim may rest on it (docs/REPORTING.md). The fixtures are synthetic sentences
transliterated by rule, so the numbers measure this engine on that distribution only, not on real farmers.

Vocabulary settings: none (priors only), full (vocabulary contains every gold word, an optimistic upper bound),
loso (leave-one-sentence-out: words appearing only in the evaluated sentence are out of vocabulary).

Usage: python tools/greeklish_recovery.py [--fixtures PATH] [--out-dir PATH] [--n-boot N]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import unicodedata
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from edge_llm.common.stats import bootstrap_ci  # noqa: E402
from edge_llm.text.greeklish import Vocabulary, process, sanitize  # noqa: E402
from edge_llm.text.normalize import normalize  # noqa: E402

TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
SETTINGS = ("none", "loso", "full")


def load(path: Path) -> list[dict]:
    """Read the JSONL fixtures."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _is_latin(w: str) -> bool:
    return any("a" <= c.lower() <= "z" for c in w)


def build_vocabs(rows: list[dict]) -> tuple[Vocabulary, dict[int, Vocabulary]]:
    """Full vocabulary and one leave-one-sentence-out vocabulary per sentence id."""
    gold: dict[int, str] = {r["sentence_id"]: r["gold_greek"] for r in rows if r["gold_greek"]}
    full = Vocabulary.from_texts(gold.values())
    loso = {sid: Vocabulary.from_texts(t for s, t in gold.items() if s != sid) for sid in gold}
    return full, loso


def score_item(row: dict, vocab: Vocabulary | None) -> dict:
    """Per-question counts for one Greeklish fixture row."""
    res = process(row["text"], vocab)
    gold_toks = TOKEN.findall(sanitize(row["gold_greek"]))
    got = res.words
    out = {"aligned": len(got) == len(gold_toks), "words": 0, "ok": 0, "acc_ok": 0, "loan": 0, "loan_ok": 0}
    for g, w in zip(gold_toks, got, strict=False):
        if _is_latin(g):
            out["loan"] += 1
            out["loan_ok"] += int(w.best.lower() == g.lower())
            continue
        out["words"] += 1
        out["ok"] += int(Vocabulary.key(w.best) == Vocabulary.key(g))
        out["acc_ok"] += int(unicodedata.normalize("NFC", w.best.lower()) == unicodedata.normalize("NFC", g.lower()))
    out["question_ok"] = bool(out["aligned"] and out["ok"] == out["words"] and out["loan_ok"] == out["loan"])
    out["lang_ok"] = res.detection.language == "greeklish"
    out["confidence"] = res.detection.confidence
    out["ambiguous"] = res.detection.ambiguous
    return out


def ratio_ci(num: np.ndarray, den: np.ndarray, n_boot: int, seed: int = 0) -> dict:
    """Cluster bootstrap over questions of sum(num)/sum(den)."""
    if den.sum() == 0:
        return {"value": None, "ci95": None, "n_questions": int(len(num)), "n_units": 0}
    idx = np.arange(len(num), dtype=float)

    def stat(sample: np.ndarray) -> float:
        i = sample.astype(int)
        return float(num[i].sum() / max(den[i].sum(), 1))

    point, lo, hi = bootstrap_ci(idx, stat=stat, n_boot=n_boot, seed=seed)
    return {"value": round(point, 4), "ci95": [round(lo, 4), round(hi, 4)], "n_questions": len(num),
            "n_units": int(den.sum())}  # fmt: skip


def summarise(scores: list[dict], n_boot: int) -> dict:
    """Word-level, accent-exact, question-level, loanword and language-detection figures with CIs."""
    col = {k: np.array([float(s[k]) for s in scores]) for k in ("words", "ok", "acc_ok", "loan", "loan_ok")}
    q = np.array([float(s["question_ok"]) for s in scores])
    lang = np.array([float(s["lang_ok"]) for s in scores])
    ones = np.ones(len(scores))
    return {
        "word_recovery_accent_insensitive": ratio_ci(col["ok"], col["words"], n_boot),
        "word_recovery_accent_exact": ratio_ci(col["acc_ok"], col["words"], n_boot),
        "question_recovery": ratio_ci(q, ones, n_boot),
        "loanword_preserved": ratio_ci(col["loan_ok"], col["loan"], n_boot),
        "detected_as_greeklish": ratio_ci(lang, ones, n_boot),
        "ambiguous_fraction": round(float(np.mean([s["ambiguous"] for s in scores])), 4),
        "misaligned_questions": int(sum(not s["aligned"] for s in scores)),
    }


def controls(rows: list[dict]) -> dict:
    """English and Greek controls: nothing may be transliterated or changed; language must be detected."""
    out: dict = {}
    for kind, want in (("english", "english"), ("greek", "greek")):
        items = [r for r in rows if r["kind"] == kind]
        same = np.array([float(process(r["text"]).matching_text == normalize(sanitize(r["text"]))) for r in items])
        lang = np.array([float(process(r["text"]).detection.language == want) for r in items])
        ones = np.ones(len(items))
        out[kind] = {"n": len(items), "text_unchanged": ratio_ci(same, ones, 500),
                     "language_correct": ratio_ci(lang, ones, 500)}  # fmt: skip
    return out


def git_sha() -> str:
    """Short commit hash, or 'unknown'."""
    try:
        done = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                              timeout=10, check=False)  # fmt: skip
        return done.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def run(fixtures: Path, n_boot: int) -> dict:
    """Evaluate all settings; return the report dict."""
    rows = load(fixtures)
    gl = [r for r in rows if r["kind"] == "greeklish"]
    full, loso = build_vocabs(rows)
    report: dict = {}
    for setting in SETTINGS:
        vocab = {"none": lambda r: None, "full": lambda r: full, "loso": lambda r: loso[r["sentence_id"]]}[setting]
        scores = [score_item(r, vocab(r)) for r in gl]
        entry = {"overall": summarise(scores, n_boot), "by_scheme": {}}
        for scheme in sorted({r["scheme"] for r in gl}):
            sub = [s for r, s in zip(gl, scores, strict=True) if r["scheme"] == scheme]
            entry["by_scheme"][scheme] = summarise(sub, n_boot)
        report[setting] = entry
    return {
        "metadata": {
            "date": date.today().isoformat(), "git_sha": git_sha(), "n_boot": n_boot,
            "bootstrap": "cluster over questions",
            "fixtures": str(fixtures.name), "fixtures_sha256": hashlib.sha256(fixtures.read_bytes()).hexdigest()[:16],
            "n_greeklish": len(gl), "n_rows": len(rows), "measurement_kind": "synthetic_rule_transliteration",
        },  # fmt: skip
        "caveats": [
            "Synthetic sentences transliterated by rules written by the same author as the engine: optimistic.",
            "Not real farmer Greeklish; no production claim. Not a committed results file.",
            "'full' vocabulary contains every gold word (upper bound); 'loso' leaves the sentence out.",
            "Retrieval recall@4 Greeklish vs Greek is NOT measured here (needs the P4 retriever).",
        ],
        "controls": controls(rows),
        "results": report,
    }


def render_md(rep: dict) -> str:
    """Compact Markdown table of overall figures."""
    lines = ["# Greeklish recovery (runs/, not a committed result)", ""]
    lines += [f"- {c}" for c in rep["caveats"]] + ["", f"Metadata: `{json.dumps(rep['metadata'])}`", ""]
    lines += ["| vocab | word (accent-insens.) | word (accent-exact) | question | detected greeklish |"]
    lines += ["|---|---|---|---|---|"]
    for setting, entry in rep["results"].items():
        o = entry["overall"]

        def f(k: str, o: dict = o) -> str:
            v = o[k]
            return f"{v['value']:.3f} {v['ci95']}"

        lines.append(f"| {setting} | {f('word_recovery_accent_insensitive')} | {f('word_recovery_accent_exact')} | "
                     f"{f('question_recovery')} | {f('detected_as_greeklish')} |")  # fmt: skip
    return "\n".join(lines) + "\n"


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fixtures", type=Path, default=ROOT / "data" / "eval" / "greeklish_fixtures.jsonl")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs")
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    rep = run(args.fixtures, args.n_boot)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    text = json.dumps(rep, indent=2, ensure_ascii=False)
    (args.out_dir / "greeklish_recovery.json").write_text(text, encoding="utf-8")
    (args.out_dir / "greeklish_recovery.md").write_text(render_md(rep), encoding="utf-8")
    print(render_md(rep))


if __name__ == "__main__":
    main()
