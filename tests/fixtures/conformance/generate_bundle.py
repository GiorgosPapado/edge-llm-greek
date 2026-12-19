"""Generate the small mobile bundle fixtures (bundle_fp32/, bundle_int8/, bundle_expected.json).

Run: python tests/fixtures/conformance/generate_bundle.py. Text and vectors are invented; no real embedder is used.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "src"))

from edge_llm.rag.bundle import build_bundle, save_bundle  # noqa: E402
from edge_llm.rag.chunking import Chunk  # noqa: E402

EMBEDDER_ID = "fixture-embedder"
EMBEDDER_REVISION = "r1"
CHUNKS = [
    Chunk("elia", 0, 0, 40, "Ο δάκος της ελιάς προσβάλλει τους καρπούς."),
    Chunk("elia", 1, 30, 70, "Ο ψεκασμός γίνεται το πρωί."),
    Chunk("greeklish", 0, 0, 25, "psekasmos elias me hali"),
    Chunk("en", 0, 0, 26, "Olive fly control in summer."),
]
VECTORS = np.array(
    [[0.9, 0.1, 0.0, 0.2], [0.2, 0.8, 0.1, 0.0], [0.1, 0.7, 0.3, 0.1], [0.5, 0.0, 0.9, -0.3]], dtype=np.float32
)
QUERY = [0.3, 0.9, 0.2, 0.0]


def main() -> None:
    expected: dict = {"query": QUERY, "embedder_id": EMBEDDER_ID, "embedder_revision": EMBEDDER_REVISION}
    for dtype in ("fp32", "int8"):
        bundle = build_bundle(CHUNKS, VECTORS, EMBEDDER_ID, EMBEDDER_REVISION, dtype)
        save_bundle(bundle, HERE / f"bundle_{dtype}")
        expected[dtype] = {
            "n_chunks": len(CHUNKS),
            "fingerprint": bundle.manifest.corpus_fingerprint,
            "similarities": [float(x) for x in bundle.dense.similarities(np.array(QUERY, dtype=np.float32))],
        }
    (HERE / "bundle_expected.json").write_text(json.dumps(expected, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
