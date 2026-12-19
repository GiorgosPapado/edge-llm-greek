"""Copy the on-device embedder files into the gitignored app/assets/local/ so `flutter build apk` bundles them.

Sources (both gitignored under models/, never committed):
  models/embed/onnx/multilingual-e5-small/int8/model.onnx   (our int8 export of the pinned HF revision)
  models/multilingual-e5-small/tokenizer.edgetok            (built from the pinned tokenizer.json by a tools/ script)

Writes app/assets/local/{embedder.onnx,tokenizer.edgetok,embedder.json}; embedder.json carries the SHA-256 and
size the app re-checks after copying the asset to app-private storage. Re-running is idempotent.

Usage: python tools/prepare_local_assets.py [--model PATH] [--tokenizer PATH] [--out DIR]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models" / "embed" / "onnx" / "multilingual-e5-small" / "int8" / "model.onnx"
DEFAULT_TOKENIZER = ROOT / "models" / "multilingual-e5-small" / "tokenizer.edgetok"
DEFAULT_OUT = ROOT / "app" / "assets" / "local"
MODEL_NAME = "embedder.onnx"
TOKENIZER_NAME = "tokenizer.edgetok"


def sha256_file(p: Path) -> str:
    """Streaming SHA-256."""
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def prepare(model: Path, tokenizer: Path, out: Path) -> dict:
    """Copy both files and write embedder.json; returns the json content."""
    for p in (model, tokenizer):
        if not p.is_file():
            raise FileNotFoundError(f"{p} not found (models/ is gitignored; see docs/APP_TEST_BUILD.md)")
    spec = next(r for r in yaml.safe_load((ROOT / "data/registry/embedders.yaml").read_text("utf-8"))["rows"]
                if r["id"] == "multilingual-e5-small")  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    info = {"embedder_id": spec["id"], "embedder_revision": spec["revision"], "files": {}}
    for src, name in ((model, MODEL_NAME), (tokenizer, TOKENIZER_NAME)):
        shutil.copyfile(src, out / name)
        info["files"][name] = {"sha256": sha256_file(out / name), "size": (out / name).stat().st_size}
    (out / "embedder.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    return info


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    a = p.parse_args(argv)
    info = prepare(a.model, a.tokenizer, a.out)
    for n, f in info["files"].items():
        print(f"{n}: {f['size']} bytes sha256 {f['sha256'][:16]}...")
    return 0


if __name__ == "__main__":
    sys.exit(main())
