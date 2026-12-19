"""Export data/registry/licences.yaml to app/assets/licences.json for the licence notices screen.

Only fields the app needs are exported. Status is passed through honestly (default "unverified"); a PLACEHOLDER
source_url is exported as null so the app never shows a fake link.

Usage: python tools/export_licences_for_app.py [--src PATH] [--out PATH]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from edge_llm.licences.register import is_placeholder, load_register  # noqa: E402

DEFAULT_SRC = ROOT / "data" / "registry" / "licences.yaml"
DEFAULT_OUT = ROOT / "app" / "assets" / "licences.json"


def export(src: Path, out: Path) -> int:
    """Write the JSON asset; return the number of rows."""
    rows = load_register(src)
    items = []
    for r in rows:
        items.append(
            {
                "id": r.id,
                "name": r.name,
                "kind": r.kind,
                "licence_id": r.licence_id,
                "commercial_ok": r.commercial_ok,
                "obligations": list(r.obligations),
                "status": r.status,
                "decision": r.decision,
                "ship_candidate": r.ship_candidate,
                "verified_on": r.verified_on.isoformat() if r.verified_on else None,
                "source_url": None if is_placeholder(r.source_url) else r.source_url,
                "verifier": r.verifier,
            }
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"rows": items}, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return len(items)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, default=DEFAULT_SRC)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    n = export(args.src, args.out)
    print(f"wrote {n} rows to {args.out}")


if __name__ == "__main__":
    main()
