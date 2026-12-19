"""Write runs/toolchain.json: llama.cpp tools, torch CUDA, bitsandbytes 4-bit, disk, WSL2 decision.

    python tools/toolchain_check.py [--llama-dir DIR] [--out runs/toolchain.json]

Installs nothing and downloads nothing; missing pieces are reported as such. Manual run, no marker.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main(argv: list[str] | None = None) -> int:
    """Collect the toolchain record and write it as JSON."""
    from edge_llm.common.env import git_sha, hardware_info, today_iso
    from edge_llm.compress.registry import load_compression_registry
    from edge_llm.compress.toolchain import collect, redact_record

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--llama-dir", type=Path, default=None, help="directory with the llama.cpp binaries")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "toolchain.json")
    args = ap.parse_args(argv)

    reg = load_compression_registry(ROOT / "data/registry/compression.yaml")
    record = collect(ROOT, args.llama_dir, reg.llamacpp.tag)
    meta = {
        "date": today_iso(),
        "git_sha": git_sha(),
        "host": hardware_info(),
        "label": "desktop proxy, not a phone measurement",
    }
    record["metadata"] = meta
    record = redact_record(record, ROOT)  # hostname (host.device) and host paths never reach the file
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
