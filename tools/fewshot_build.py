"""Build the A1 few-shot example rows (phase 2 of PLAN_a1-a5-scorer-fixes.md). CPU-only, deterministic; needs no
weights, GPU or network.

    python tools/fewshot_build.py [--review-file runs/a1/fewshot_review.md] [--force]

Writes data/train/fewshot_examples.v0.jsonl (+ .manifest.json/.md) from the old invented set, dev TRAIN side only, and
the owner review file (default runs/a1/fewshot_review.md, git-ignored). Refuses to overwrite an existing examples
file unless --force (an owner `reviewed_by` entry would be lost).

OWNER REVIEW (2 rows, 5 minutes): read the review file; for `fewshot-synq-074` (the abstractive example p2-abs uses)
and `fewshot-synq-056` (its spare) check that the abstractive answer is correct Greek, answers only from the passage,
is not a copied sentence, cites [2] and carries the disclaimer. Then set `reviewed_by` to your name in those two rows of
data/train/fewshot_examples.v0.jsonl. The `run` command refuses the p2-abs arm until the example row has it.
The abstractive answers below are AGENT-DRAFTED text (authored here, not model-generated).
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from edge_llm.common.env import git_sha  # noqa: E402
from edge_llm.common.report import report_paths, write_results  # noqa: E402
from edge_llm.rag.prompt import ADVICE_DISCLAIMER  # noqa: E402
from edge_llm.train import prompt_variants as pv  # noqa: E402
from edge_llm.train import sft_data as sd  # noqa: E402

OUT = ROOT / pv.FEWSHOT_FILE
MANIFEST = ROOT / "data" / "train" / "fewshot_examples.v0.manifest"
DEFAULT_REVIEW = ROOT / "runs" / "a1" / "fewshot_review.md"
NA = "n/a (data artefact, no model run)"
# Agent-drafted abstractive answers (qid -> text, without the disclaimer, which is appended per rule 6).
DRAFTS = {
    "synq-074": "Τα ζιζάνια είναι έτοιμα για ψεκασμό το φθινόπωρο, όταν φτάσουν τα δύο με τρία φύλλα [2].",
    "synq-056": "Ναι, για ψεκασμό με φυτοφάρμακα χρειάζονται γάντια και μάσκα, μαζί με προστατευτική ενδυμασία [2].",
}


def _write_lf(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))


def review_markdown(rows: list[dict[str, Any]], passages: dict[str, str]) -> str:
    lines = [
        "# A1 few-shot examples: owner review (agent-drafted abstractive answers)", "",
        "INVENTED corpus, old-set dev TRAIN side only. The abstractive answers are written by the agent (no model "
        "output). Please review the 2 rows marked REVIEW; then set `reviewed_by` in "
        f"`{pv.FEWSHOT_FILE}` for them.", "",
    ]  # fmt: skip
    for r in rows:
        if r["kind"] != pv.KIND_ANSWER or not r["answer_abstractive"]:
            continue
        lines += [
            f"## REVIEW: {r['id']} ({r['role']}; needs_disclaimer={str(r['needs_disclaimer']).lower()})", "",
            f"Question: {r['question']}", "", "Context (as the model sees it):", "",
        ]  # fmt: skip
        lines += [f"[{i + 1}] {passages[p]}" for i, p in enumerate(r["passage_ids"])]
        lines += [
            "", f"Extractive answer (A2a style): {r['answer_extractive']}", "",
            f"Abstractive draft: {r['answer_abstractive']}", "",
            "Check: correct Greek / only from passage [2] / not a copied sentence / cites [2] / disclaimer.", "",
        ]  # fmt: skip
    lines += ["## Other example rows (no review needed: extractive text derived from owner-spot-checked answers)", ""]
    lines += [f"- {r['id']} ({r['kind']}, {r['role']}): {r['question']}" for r in rows if not r["answer_abstractive"]]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--review-file", type=Path, default=DEFAULT_REVIEW)
    ap.add_argument("--force", action="store_true", help="overwrite an existing examples file")
    args = ap.parse_args(argv)
    if OUT.is_file() and not args.force:
        raise SystemExit(f"{OUT} exists: pass --force to regenerate (reviewed_by entries are lost)")
    old = sd.load_old_dev(ROOT)
    train = {p: t for p, t in old.passages.items() if old.passage_split[p] == "train"}
    drafts = {q: f"{t} {ADVICE_DISCLAIMER}" for q, t in DRAFTS.items()}
    rows = pv.with_drafts(pv.select_examples(old, sd.load_answers(ROOT)), drafts)
    pv.validate_rows(rows, train)
    text = pv.dump_rows(rows)
    _write_lf(OUT, text)
    _write_lf(args.review_file, review_markdown(rows, train))
    results = {
        "examples_file": pv.FEWSHOT_FILE, "examples_sha256": pv.sha256_text(text), "n_rows": len(rows),
        "roles": {r["id"]: f"{r['kind']}/{r['role']}" for r in rows},
        "passages_used": sorted({p for r in rows for p in r["passage_ids"]}),
        "split": pv.SPLIT_LABEL, "origin": pv.ORIGIN, "selection": f"sha256 rank, salt {pv.SELECT_SALT!r}",
        "abstractive_review": {"rows": [r["id"] for r in rows if r["answer_abstractive"]], "status": "unreviewed"},
        "arms": {a: pv.ARM_IDS.index(a) for a in pv.ARM_IDS},
    }  # fmt: skip
    meta = {
        "device": NA, "soc": NA, "os": NA, "runtime": "none (python data build)", "runtime_version": NA,
        "model": "none", "model_revision": "none", "quant": "none", "ctx": NA, "threads": 1,
        "prompt_length": "2 passages per example context", "run_count": 1, "date": date.today().isoformat(),
        "git_sha": git_sha(), "measurement_kind": "desktop_proxy",
    }  # fmt: skip
    caveats = [
        "DESKTOP PROXY, NOT A PHONE MEASUREMENT",
        "INVENTED passages; text from the old set's dev TRAIN side only; never v1 dev/test",
        "abstractive answers are agent-authored and 'unreviewed' until the owner sets reviewed_by on those rows",
    ]
    write_results(MANIFEST, results, meta, caveats)
    for path in report_paths(MANIFEST):
        path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))
    print(f"wrote {OUT} ({len(rows)} rows), {MANIFEST}.json/.md and the review file {args.review_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
