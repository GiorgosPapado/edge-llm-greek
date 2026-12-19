"""Conformance vectors for the Dart Greeklish port, produced by the PYTHON engine.

Run: python generate_greeklish.py [out]. Output: greeklish.json (ASCII-escaped JSON so lone surrogates survive).
Regenerate only on a deliberate behaviour change of `edge_llm.text.greeklish`. Cases: a deterministic sample of
data/eval/greeklish_fixtures.jsonl (all malformed rows included) plus hand-written English / Greek / mixed /
malformed-Unicode cases, single-word candidate cases and sanitize cases.

Determinism: the Python engine iterates a `set` (`_edits1`) when it ranks fuzzy matches, so the order of equal-cost
fuzzy candidates depends on PYTHONHASHSEED. The generator pins that order (sorted by code point) and the Dart port does
the same; that tie-break is the only place the Dart port deliberately refines the Python behaviour.
"""

from __future__ import annotations

import json
import random
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from edge_llm.text import greeklish as gl  # noqa: E402

FIXTURES = ROOT / "data" / "eval" / "greeklish_fixtures.jsonl"
SEED = 20261203
SAMPLE_SIZE = 120

BASE_VOCAB_TEXTS = [
    "Πότε πρέπει να ψεκάσω τις ελιές μου;",
    "Ποια φάρμακα επιτρέπονται για τον περονόσπορο της αμπέλου",
    "Πόσο νερό χρειάζονται οι ντομάτες στο θερμοκήπιο",
    "Ο δάκος της ελιάς το καλοκαίρι",
    "ο ΕΛΓΑ αποζημιώνει μετά από χαλάζι",
    "Ο ΛΟΓΟΣ ΤΩΝ ΕΛΙΩΝ ΣΑΣ",
    "Λόγος ελιάς και λόγος σταφυλιού",
]

ENGLISH_CASES = [
    "When should I prune my olive trees?",
    "How much water do tomatoes need in the greenhouse?",
    "What is the deadline for the subsidy application?",
    "Olive fly control in summer",
    "hello",
    "ph of the soil",
]
GREEK_CASES = [
    "Πότε πρέπει να ψεκάσω τις ελιές μου;",
    "ΠΟΣΟ ΝΕΡΟ ΧΡΕΙΑΖΟΝΤΑΙ ΟΙ ΝΤΟΜΑΤΕΣ",
    "Ο δάκος της ελιάς;",
    "ὁ λόγος τῶν ἀνθρώπων",
]
GREEKLISH_CASES = [
    "dakos tis elias",
    "psekasmos elias",
    "Pote prepei na psekaso tis elies mou",
    "8ermokipio ntomates",
    "xalazi ELGA",
    "kalokeri dakos",
    "pws na katalavw to xalazi",
    "ELIES",
    "elies",
    "mou",
    "ola kala",
    "ntomates kai 8ermokipio",
    "psekaso thn elia gia ton dako",
]
MIXED_CASES = [
    "Πότε prepei na ψεκάσω tis ελιές",
    "olive λάδι",
    "how to ψεκάσω the elies",
    "ELGA αποζημίωση xalazi",
]
MALFORMED_CASES = [
    "",
    "   \t\n ",
    "12345 6789",
    "?!... ,;",
    "psekasmos​elias dakos",
    "pote prepei na psekaso",
    "café elies",
    "óte elies",
    "dakos� tis elias",
    "dakos \ud800 tis elias",
    "dakos tis elias \x00",
    "dakos\x07 tis elias",
    "άΐ ό elies",
    "dakos tis elias ́",
    "x́ ys",
    "elias \U0001f600 dakos",
    "ΣΑΣ ΑΣ ELIES",
    "ΛΌΓΟΣ λόγος logos",
    "a" * 40,
    "ps" * 12,
    "kai " * 20,
]
WORD_CASES = [
    "elies",
    "psekaso",
    "ntomates",
    "domates",
    "8ermokipio",
    "3lies",
    "kalokeri",
    "xalazi",
    "chalazi",
    "ELGA",
    "elga",
    "dakos",
    "dako",
    "logos",
    "lugos",
    "psekasw",
    "peronosporos",
    "zzzz",
    "kapa",
    "ai",
    "a",
    "i",
    "th",
    "ps",
    "ou",
    "ΛΟΓΟΣ",
    "ελιες",
    "ελ1ες",
    "thermokipeio",
    "kalokairi",
    "elyes",
    "elies!",
    "",
    "  ",
    "x",
    "bbbb",
    "jaja",
]
SANITIZE_CASES = [
    "plain",
    "café ÉCOLE",
    "é",
    "x́",
    "á́",
    "ά",
    "Ά",
    "a​b",
    "a�b",
    "a\ud800b",
    "a\x00b",
    "a\tb",
    "a\x85b",
    "ab",
    "šŁØ",
    "اب",
    "́",
    "­",
    "a b",
    "‮ab‬",
    "﻿xy",
    "\U0001f600x",
    "￿",
]


def _vocab_texts(rows: list[dict]) -> list[str]:
    gold = {r["sentence_id"]: r["gold_greek"] for r in rows if r["sentence_id"] % 4 == 0}
    return [*BASE_VOCAB_TEXTS, *(gold[k] for k in sorted(gold))]


def _fixture_cases(rows: list[dict]) -> list[str]:
    clean = sorted((r for r in rows if not r["malformed"]), key=lambda r: r["id"])
    bad = sorted((r for r in rows if r["malformed"]), key=lambda r: r["id"])
    sample = random.Random(SEED).sample(clean, SAMPLE_SIZE)
    return [r["text"] for r in sorted(sample, key=lambda r: r["id"])] + [r["text"] for r in bad]


def _stable_edits(original):
    """Pin the iteration order of the fuzzy-candidate set so output does not depend on PYTHONHASHSEED."""

    def edits(key: str):
        return sorted(original(key))

    return edits


def _cand(c: gl.Candidate) -> dict:
    return {"text": c.text, "cost": c.cost, "match": c.match}


def _process_case(text: str, vocab: gl.Vocabulary | None) -> dict:
    r = gl.process(text, vocab)
    d = r.detection
    return {
        "in": text,
        "detection": asdict(d),
        "converted": r.converted_text,
        "matching": list(r.matching_texts),
        "words": [
            {"original": w.original, "kind": w.kind, "best": w.best, "resolved": w.resolved,
             "candidates": [_cand(c) for c in w.candidates]}
            for w in r.words
        ],
    }  # fmt: skip


def build() -> dict[str, object]:
    rows = [json.loads(line) for line in FIXTURES.read_text(encoding="utf-8").splitlines() if line.strip()]
    original = gl._edits1
    gl._edits1 = _stable_edits(original)
    try:
        vocab_texts = _vocab_texts(rows)
        vocab = gl.Vocabulary.from_texts(vocab_texts)
        texts = _fixture_cases(rows)
        extras = [*ENGLISH_CASES, *GREEK_CASES, *GREEKLISH_CASES, *MIXED_CASES, *MALFORMED_CASES]
        return {
            "version": 1,
            "seed": SEED,
            "vocab_texts": vocab_texts,
            "vocab_size": len(vocab),
            "float_tolerance": 1e-9,
            "process": [_process_case(t, vocab) for t in [*texts, *extras]],
            "process_no_vocab": [_process_case(t, None) for t in [*GREEKLISH_CASES, *ENGLISH_CASES, *MIXED_CASES]],
            "candidates": [
                {
                    "in": w,
                    "with_vocab": [_cand(c) for c in gl.to_greek_candidates(w, vocab)],
                    "no_vocab": [_cand(c) for c in gl.to_greek_candidates(w)],
                }
                for w in WORD_CASES
            ],  # fmt: skip
            "sanitize": [{"in": s, "out": gl.sanitize(s)} for s in SANITIZE_CASES],
        }
    finally:
        gl._edits1 = original


def main(out: Path) -> None:
    out.write_text(json.dumps(build(), ensure_ascii=True, separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "greeklish.json")
