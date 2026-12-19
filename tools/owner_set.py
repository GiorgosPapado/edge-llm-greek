"""Owner model-comparison set: drafting and freezing tools (CPU only; never runs a model, never prints set text).

    python tools/owner_set.py draft-skeleton --dir data/private/owner_set/v0   # empty passages.jsonl + items.jsonl
    python tools/owner_set.py build-contexts --dir <set dir> [--seed 0]        # fixed contexts, gold position seeded
    python tools/owner_set.py check          --dir <set dir>                   # schema + leak check, ids/scores only
    python tools/owner_set.py review-sheet   --dir <set dir>                   # <dir>/review.csv for the owner
    python tools/owner_set.py apply-review   --dir <set dir> --reviewer NAME   # verdicts -> items.jsonl + status
    python tools/owner_set.py manifest       --dir <set dir> --drafted-by NAME # freeze: sha256 + text-free manifest

The set is private by default (data/private/ is gitignored); only the text-free manifest is committed
(data/eval/owner_set/owner_set.v0.manifest.json). The set is an owner acceptance check: never training, few-shot,
prompt-design or threshold-tuning data. See data/eval/owner_set/SCHEMA.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path
from typing import Any

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(ROOT / "src"))

from edge_llm.eval import owner_set as os_  # noqa: E402
from edge_llm.eval import owner_set_build as osb  # noqa: E402

DEFAULT_DIR = "data/private/owner_set/v0"
COMMITTED_MANIFEST = "data/eval/owner_set/owner_set.v0.manifest.json"
PRE_REVIEW = "items.pre_review.jsonl"
REVIEW_CSV = "review.csv"


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("draft-skeleton", "build-contexts", "check", "review-sheet", "apply-review", "manifest"):
        p = sub.add_parser(name)
        p.add_argument("--dir", default=DEFAULT_DIR, help=f"set directory (default {DEFAULT_DIR})")
        if name == "build-contexts":
            p.add_argument("--seed", type=int, default=0)
        if name == "apply-review":
            p.add_argument("--reviewer", required=True)
        if name == "manifest":
            p.add_argument("--drafted-by", required=True)
            p.add_argument("--committed-out", default=COMMITTED_MANIFEST)
            p.add_argument("--allow-unreviewed", action="store_true", help="freeze an UNREVIEWED set (labelled)")
            p.add_argument("--accept-edit-after-results", action="store_true")
    return ap.parse_args(argv)


def _dir(args: argparse.Namespace) -> Path:
    path = Path(args.dir)
    return path if path.is_absolute() else ROOT / path


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))  # LF endings, UTF-8


def _load(directory: Path) -> tuple[list[os_.Passage], list[os_.Item]]:
    return (
        [os_.passage_from_row(r) for r in os_.read_jsonl(directory / "passages.jsonl")],
        [os_.item_from_row(r) for r in os_.read_jsonl(directory / "items.jsonl")],
    )


def _save_items(directory: Path, items: list[os_.Item]) -> str:
    text = os_.dump_jsonl(os_.item_to_row(i) for i in items)
    _write(directory / "items.jsonl", text)
    return text


def _validated(passages: list[os_.Passage], items: list[os_.Item]) -> None:
    problems = os_.validate(items, passages)
    if problems:
        for p in problems[:50]:
            print(f"  problem: {p}")
        raise os_.OwnerSetError(f"{len(problems)} schema problems")


def _leak_report(passages: list[os_.Passage], items: list[os_.Item]) -> dict[str, Any]:
    refs = os_.load_references(ROOT)
    if refs.empty:
        raise os_.OwnerSetError("no leak-check references found under data/eval and data/train")
    return os_.check_leaks(items, passages, refs)


def cmd_draft_skeleton(args: argparse.Namespace) -> int:
    d = _dir(args)
    for name in os_.SET_FILES:
        if (d / name).exists():
            raise os_.OwnerSetError(f"{d / name} exists: not overwritten")
    for name in os_.SET_FILES:
        _write(d / name, "")
    print(f"empty set files written to {d} (private: data/private/ is gitignored)")
    return 0


def cmd_build_contexts(args: argparse.Namespace) -> int:
    d = _dir(args)
    passages, items = _load(d)
    built = osb.build_contexts(items, passages, args.seed)
    _validated(passages, built)
    _save_items(d, built)
    print(
        f"contexts fixed for {sum(1 for i in built if i.category in os_.RAG_CATEGORIES)} rag items (seed {args.seed})"
    )
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    passages, items = _load(_dir(args))
    _validated(passages, items)
    report = _leak_report(passages, items)
    print(json.dumps(os_.counts(items), sort_keys=True))
    print(f"leak check: ok={report['ok']} max_jaccard={report['max_question_jaccard']} "
          f"(qid {report['max_question_jaccard_qid']}) shared_shingles={report['n_shared_shingles']}")  # fmt: skip
    for f in report["findings"]:
        print(f"  LEAK {f}")
    return 0 if report["ok"] else 1


def cmd_review_sheet(args: argparse.Namespace) -> int:
    d = _dir(args)
    path = d / REVIEW_CSV
    if path.is_file() and any(r["verdict"] for r in osb.read_review_csv(path)):
        raise os_.OwnerSetError(f"{path} holds owner verdicts: not overwritten (move it away to regenerate)")
    passages, items = _load(d)
    rows = osb.review_rows(items, passages)
    osb.write_review_csv(path, rows)
    print(
        f"{path}: {len(rows)} rows, {sum(r['sampled'] == 'yes' for r in rows)} to judge (all base + sampled variants)"
    )
    return 0


def cmd_apply_review(args: argparse.Namespace) -> int:
    d = _dir(args)
    pre = d / PRE_REVIEW
    if not pre.is_file():  # first run: keep the drafted items; later runs start from them again (idempotent)
        pre.write_bytes((d / "items.jsonl").read_bytes())
    passages = [os_.passage_from_row(r) for r in os_.read_jsonl(d / "passages.jsonl")]
    items = [os_.item_from_row(r) for r in os_.read_jsonl(pre)]
    new, status = osb.apply_review(items, osb.read_review_csv(d / REVIEW_CSV), args.reviewer, date.today().isoformat())
    _validated(passages, new)
    status["items_sha256"] = os_.sha256_bytes(_save_items(d, new).encode("utf-8"))
    _write(d / os_.REVIEW_STATUS_FILE, json.dumps(status, indent=2, sort_keys=True) + "\n")
    print(f"review applied: {status['status']}, {status['n_items']} items, {status['n_checked']} checked, "
          f"{status['n_dropped']} dropped, {status['n_edited']} edited")  # fmt: skip
    return 0


def cmd_manifest(args: argparse.Namespace) -> int:
    d = _dir(args)
    passages, items = _load(d)
    _validated(passages, items)
    status_path = d / os_.REVIEW_STATUS_FILE
    review = json.loads(status_path.read_text(encoding="utf-8")) if status_path.is_file() else {}
    reviewed = os_.is_base_review_complete(items) and review.get("status") == "reviewed"
    if not reviewed and not args.allow_unreviewed:
        raise os_.OwnerSetError(
            "base items are unreviewed: run review-sheet / apply-review, or pass --allow-unreviewed"
        )
    report = _leak_report(passages, items)
    if not report["ok"]:
        raise os_.OwnerSetError(f"leak check failed ({len(report['findings'])} findings): run `check`")
    old = json.loads((d / os_.MANIFEST_FILE).read_text(encoding="utf-8")) if (d / os_.MANIFEST_FILE).is_file() else {}
    looks = int(old.get("looks", 0))
    changed = old and old.get("set_sha256") != os_.set_sha256(d)
    if changed and looks and not args.accept_edit_after_results:
        raise os_.OwnerSetError(f"the set changed after {looks} report looks: pass --accept-edit-after-results (v1)")
    manifest = os_.build_manifest(
        d, items, report, review, args.drafted_by, date.today().isoformat(), looks,
        edited_after_results=bool(changed and looks), version=old.get("version", os_.SET_VERSION),
    )  # fmt: skip
    manifest["review_label"] = "reviewed" if reviewed else os_.LABEL_UNREVIEWED
    text = json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    _write(d / os_.MANIFEST_FILE, text)
    out = Path(args.committed_out)
    _write(out if out.is_absolute() else ROOT / out, text)
    print(f"frozen: set_sha256 {manifest['set_sha256']} ({manifest['review_label']}); text-free copy at {out}")
    return 0


COMMANDS = {
    "draft-skeleton": cmd_draft_skeleton, "build-contexts": cmd_build_contexts, "check": cmd_check,
    "review-sheet": cmd_review_sheet, "apply-review": cmd_apply_review, "manifest": cmd_manifest,
}  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        return COMMANDS[args.cmd](args)
    except (os_.OwnerSetError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
