"""Builds the compact tokenizer asset (EDGETOK1) the Dart tokenizer loads, from a Hugging Face `tokenizer.json`.

Usage:
    python scripts/build_tokenizer_asset.py [--repo intfloat/multilingual-e5-small] [--revision SHA] [--out PATH]

Default output: models/multilingual-e5-small/tokenizer.edgetok (gitignored: it holds the full 250k-piece vocabulary,
a tokenizer dump, which never enters git). The app gets it at provisioning time like the model weights do: run this
script on a desktop and ship the file next to the model (see app/lib/embed/README in tokenizer.dart docs).
The only committed assets are the invented toy vocabulary (tests/fixtures/conformance/tokenizer_toy.edgetok).

The download pins `revision=`; the default is the commit the conformance vectors were generated from.

EDGETOK1 layout (little endian):
    8 bytes   magic "EDGETOK1"
    u32       header length H, then H bytes of UTF-8 JSON (source repo, revision, special ids, max_length, counts)
    u32       charsmap length C, then C bytes: the sentencepiece precompiled charsmap, verbatim (u32 trie size, trie
              units, normalised-string pool); C = 0 means "no precompiled normaliser"
    pieces    n x [u16 byte length L][L bytes UTF-8][f64 score]   (id = position; scores are the exact JSON doubles)
"""

from __future__ import annotations

import argparse
import base64
import json
import struct
from pathlib import Path

REPO = "intfloat/multilingual-e5-small"
REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
MAGIC = b"EDGETOK1"
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "models" / "multilingual-e5-small" / "tokenizer.edgetok"


def asset_from_tokenizer_json(tok: dict, *, repo: str, revision: str, max_length: int) -> bytes:
    """Convert a parsed tokenizer.json (Unigram + Precompiled/Replace normaliser + Metaspace) into EDGETOK1 bytes.

    Anything this converter does not model is rejected loudly rather than guessed.
    """
    model = tok["model"]
    if model["type"] != "Unigram":
        raise ValueError(f"only Unigram models are supported, got {model['type']}")
    pre = tok["pre_tokenizer"]
    if pre.get("type") != "Metaspace" or pre.get("replacement") != "▁" or not pre.get("add_prefix_space"):
        raise ValueError(f"unsupported pre_tokenizer: {pre}")
    charsmap = b""
    collapse = False
    norm = tok.get("normalizer") or {"type": "Sequence", "normalizers": []}
    steps = norm["normalizers"] if norm["type"] == "Sequence" else [norm]
    for step in steps:
        if step["type"] == "Precompiled":
            charsmap = base64.b64decode(step["precompiled_charsmap"])
        elif step["type"] == "Replace" and step["pattern"] == {"Regex": " {2,}"} and step["content"] == " ":
            collapse = True
        else:
            raise ValueError(f"unsupported normaliser step: {step['type']}")
    specials = {t["content"]: t["id"] for t in tok["added_tokens"] if t["special"]}
    post = tok["post_processor"]["special_tokens"]
    header = {
        "format": "EDGETOK1",
        "source_repo": repo,
        "source_revision": revision,
        "unk_id": model["unk_id"],
        "added_tokens": specials,
        "bos": "<s>",
        "eos": "</s>",
        "pad": "<pad>",
        "post_processor": {"single": ["<s>", "$A", "</s>"], "ids": {k: v["ids"][0] for k, v in post.items()}},
        "collapse_spaces": collapse,
        "max_length": max_length,
        "n_pieces": len(model["vocab"]),
    }
    hb = json.dumps(header, sort_keys=True).encode("utf-8")
    out = bytearray(MAGIC)
    out += struct.pack("<I", len(hb)) + hb
    out += struct.pack("<I", len(charsmap)) + charsmap
    for piece, score in model["vocab"]:
        pb = piece.encode("utf-8")
        out += struct.pack("<H", len(pb)) + pb + struct.pack("<d", float(score))
    return bytes(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--revision", default=REVISION)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--max-length", type=int, default=512)
    args = ap.parse_args()
    from huggingface_hub import hf_hub_download

    src = hf_hub_download(args.repo, "tokenizer.json", revision=args.revision, local_dir=args.out.parent)
    tok = json.loads(Path(src).read_text(encoding="utf-8"))
    blob = asset_from_tokenizer_json(tok, repo=args.repo, revision=args.revision, max_length=args.max_length)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(blob)
    print(f"wrote {args.out} ({len(blob)} bytes, {len(tok['model']['vocab'])} pieces) from {args.repo}@{args.revision}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
