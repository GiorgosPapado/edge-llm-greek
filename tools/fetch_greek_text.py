"""Fetch the pinned Greek Wikipedia parquet shard and build calibration / held-out document splits.

    python tools/fetch_greek_text.py fetch   # download + SHA-256 verify into data/corpora/ (gitignored)
    python tools/fetch_greek_text.py build   # split by document; text (gitignored) + manifest (committable)

Only the named, pinned file of `data/eval/sources.yaml` is downloaded (no crawling). Needs `huggingface_hub`
(fetch) and `pyarrow` (build); both are imported lazily. Text under data/corpora/ is never committed (licence
UNVERIFIED, share-alike open). EUR-Lex documents are not handled here: the site answers automated clients with a
WAF challenge (recorded in sources.yaml), and this script does not try to get around it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SOURCE_ID = "src-elwiki-20231101"
CORPORA = ROOT / "data" / "corpora"
MANIFEST = ROOT / "data" / "eval" / "corpora" / "greek_wikipedia_splits.manifest.json"
TARGET_TOKENS = {"calibration": 200_000, "heldout_wikipedia_shard2": 100_000}
SAMPLE_SEED = 0
SAMPLE_MODULUS = 10  # keep 1/10 of documents by id hash before filtering (bounded memory, deterministic)
TIMEOUT_S = 60
LABEL = "desktop proxy, not a phone measurement; token counts are a proxy; text not committed."
HELDOUT_CAVEAT = (
    "The held-out set is ONE Wikipedia shard in the same distribution as the calibration set: an imatrix built from "
    "the calibration text has an in-distribution advantage, absolute perplexity is likely contaminated, only "
    "within-model deltas are meaningful. No agri held-out set exists."
)


def sha256_file(path: Path) -> str:
    """Streaming SHA-256."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _row():
    from edge_llm.eval.sources import load_sources

    rows = {s.id: s for s in load_sources(ROOT / "data/eval/sources.yaml").sources}
    return rows[SOURCE_ID]


def shard_path() -> Path:
    """Local path of the pinned shard."""
    return CORPORA / SOURCE_ID / _row().file


def _download(row, target: Path) -> Path:
    """hf_hub_download of the pinned file (revision pinned, timeouts set)."""
    from huggingface_hub import constants, hf_hub_download

    constants.HF_HUB_DOWNLOAD_TIMEOUT = TIMEOUT_S
    return Path(
        hf_hub_download(
            row.hf_repo,
            row.file,
            repo_type="dataset",
            revision=row.revision,
            local_dir=str(target),
            etag_timeout=TIMEOUT_S,
        )
    )


def _discard(path: Path, target: Path, name: str) -> None:
    """Delete a bad download and the hub's metadata for it, so the next `fetch` cannot treat it as cached."""
    path.unlink(missing_ok=True)
    (target / ".cache" / "huggingface" / "download" / f"{name}.metadata").unlink(missing_ok=True)


def cmd_fetch() -> int:
    """Download the pinned shard and verify its SHA-256; a mismatching file is deleted."""
    row = _row()
    target = CORPORA / SOURCE_ID
    target.mkdir(parents=True, exist_ok=True)
    path = _download(row, target)
    digest = sha256_file(path)
    print(f"file={path.name} bytes={path.stat().st_size} sha256={digest}")
    if digest != row.sha256:
        _discard(path, target, row.file)
        print(f"SHA-256 MISMATCH: expected {row.sha256}; the downloaded file was deleted", file=sys.stderr)
        return 1
    print("sha256 matches sources.yaml")
    return 0


def _iter_docs(path: Path, stats):
    import pyarrow.parquet as pq

    from edge_llm.text.corpus import clean_document, in_sample

    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=2000, columns=["id", "text"]):
        for doc_id, text in zip(batch.column("id").to_pylist(), batch.column("text").to_pylist(), strict=True):
            did = f"elwiki-{doc_id}"
            if in_sample(did, SAMPLE_SEED, SAMPLE_MODULUS):
                stats.add(text)
                doc = clean_document(did, text)
                if doc is not None:
                    yield doc


def _write_splits(result, out: Path) -> dict[str, str]:
    """Write <split>.jsonl and <split>.txt (gitignored); returns the SHA-256 of each .txt file."""
    out.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name, items in result.splits.items():
        with (out / f"{name}.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for d in items:
                f.write(json.dumps({"doc_id": d.doc_id, "text": d.text}, ensure_ascii=False) + "\n")
        txt = out / f"{name}.txt"
        txt.write_text("\n\n".join(d.text for d in items) + "\n", encoding="utf-8", newline="\n")
        hashes[f"{name}.txt"] = sha256_file(txt)
    return hashes


def cmd_build() -> int:
    """Split by document, write text under data/corpora/ and the manifest under data/eval/corpora/.

    Exit code 2 (manifest still written, shortfall recorded in it) when a split is smaller than its target.
    """
    from edge_llm.common.env import git_sha, today_iso
    from edge_llm.text.corpus import FilterStats, assign_splits, build_manifest

    row = _row()
    path = shard_path()
    if not path.exists() or sha256_file(path) != row.sha256:
        print("shard missing or SHA-256 mismatch: run `fetch` first", file=sys.stderr)
        return 1
    stats = FilterStats()
    docs = list(_iter_docs(path, stats))
    result = assign_splits(docs, TARGET_TOKENS, seed=SAMPLE_SEED)
    txt_hashes = _write_splits(result, CORPORA / "splits")
    extra = {
        "date": today_iso(),
        "git_sha": git_sha(),
        "source": {"hf_repo": row.hf_repo, "revision": row.revision, "file": row.file, "sha256": row.sha256},
        "sample_seed": SAMPLE_SEED,
        "sample_modulus": SAMPLE_MODULUS,
        "sample": f"1/{SAMPLE_MODULUS} of documents by sha256(seed:doc_id); candidates after filter: {len(docs)}",
        "greek_ratio_filter": stats.as_dict(),
        "split_text_sha256": txt_hashes,
        "heldout_agri": "not built: EUR-Lex fetch blocked by WAF challenge (see sources.yaml); no agri held-out set",
        "label": f"{LABEL} {HELDOUT_CAVEAT}",
    }
    manifest = build_manifest(result, source_id=SOURCE_ID, seed=SAMPLE_SEED, extra=extra)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    for name, body in manifest["splits"].items():
        print(name, body["counts"], "target", result.targets[name])
    short = {n: v for n, v in result.shortfall.items() if v}
    if short:
        print(f"SHORTFALL (token proxy) below target: {short}", file=sys.stderr)
        return 2
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["fetch", "build"])
    args = ap.parse_args(argv)
    return cmd_fetch() if args.command == "fetch" else cmd_build()


if __name__ == "__main__":
    sys.exit(main())
