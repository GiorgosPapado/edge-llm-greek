"""Conformance vectors for the retrieval query variants (Greeklish/accent rewriting before retrieval).

Run: python generate_query_variants.py [out]. Output: query_variants.json. The Python side is `retrieval_variants` in
tools/gate_calibration.py (the calibration study's port of app/lib/text/query_transform.dart `retrievalVariants`); the
Dart test app/test/text/query_variants_conformance_test.dart must produce exactly the same variants. If they disagree,
fix the Python port (the Dart code is what ships). Regenerate only on a deliberate change of the Greeklish engine.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from edge_llm.text.greeklish import Vocabulary  # noqa: E402

VOCAB_TEXTS = [
    "Πότε πρέπει να ψεκάσω τις ελιές μου;",
    "Ο δάκος της ελιάς προσβάλλει τους καρπούς το καλοκαίρι",
    "Ποια φάρμακα επιτρέπονται για τον περονόσπορο της αμπέλου",
    "Πόσο νερό χρειάζονται οι ντομάτες στο θερμοκήπιο",
    "ο ΕΛΓΑ αποζημιώνει μετά από χαλάζι",
    "Η πρωτεύουσα της Γαλλίας είναι το Παρίσι",
]
QUESTIONS = [
    # Greek, accented
    "Πότε πρέπει να ψεκάσω τις ελιές μου;",
    "Ποια η πρωτεύουσα της Γαλλίας;",
    # informal Greek: no accents, final sigma typed as sigma
    "ποια η πρωτευουσα τησ γαλλιασ",
    "ποτε ψεκαζω τισ ελιεσ",
    # English
    "How to control the olive fly?",
    "What is the capital of France?",
    # Greeklish
    "psekasmos elias",
    "pote prepei na psekaso tis elies",
    "poia h prwteuousa ths gallias",
    "pws na katalavw to xalazi",
    "ntomates kai 8ermokipio",
    # mixed script, uppercase, degenerate
    "Πότε prepei na ψεκάσω tis ελιές",
    "ELIES",
    "",
    "   ",
]


def _port():
    spec = importlib.util.spec_from_file_location("gate_calibration_tool", ROOT / "tools" / "gate_calibration.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.retrieval_variants


def build() -> dict[str, object]:
    retrieval_variants = _port()
    vocab = Vocabulary.from_texts(VOCAB_TEXTS)
    return {
        "note": "variants produced by tools/gate_calibration.py retrieval_variants (Python port of the Dart rule)",
        "vocab_texts": VOCAB_TEXTS,
        "cases": [{"in": q, "variants": retrieval_variants(q, vocab)} for q in QUESTIONS],
    }


def main(out: Path) -> None:
    (out / "query_variants.json").write_text(json.dumps(build(), ensure_ascii=True, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent)
