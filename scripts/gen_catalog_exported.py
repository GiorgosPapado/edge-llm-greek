"""Regenerate app/test/device/fixtures/catalog_exported.json from seeded SYNTHETIC data.

Usage: python scripts/gen_catalog_exported.py
"""

from __future__ import annotations

import json
from pathlib import Path

from edge_llm.predictor.synthetic import build_fixture

OUT = Path(__file__).resolve().parents[1] / "app/test/device/fixtures/catalog_exported.json"


def main() -> int:
    OUT.write_text(json.dumps(build_fixture(), indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
