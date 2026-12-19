"""Pins that the tokenizer conformance vectors the Dart tokenizer is tested against are not stale.

- tokenizer_toy.json / tokenizer_toy.edgetok (INVENTED vocabulary): must equal what generate_tokenizer.py builds now.
  Needs the Hugging Face `tokenizers` package (skips with a reason when absent). Pure otherwise: no weights, network.
- tokenizer_e5_small.json (real intfloat/multilingual-e5-small at the pinned revision): checked against the gitignored
  models/multilingual-e5-small/tokenizer.json when it is cached (skips with a reason otherwise; never downloads).
  Spot-checks a deterministic sample of vectors against the library instead of rebuilding the 1.1M code point digest;
  regenerate everything on purpose with `python tests/fixtures/conformance/generate_tokenizer.py`.
Run: pytest tests/unit/test_tokenizer_conformance.py
"""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

CONF = Path(__file__).resolve().parents[1] / "fixtures" / "conformance"
ROOT = Path(__file__).resolve().parents[2]
REAL_JSON = ROOT / "models" / "multilingual-e5-small" / "tokenizer.json"

tokenizers = pytest.importorskip("tokenizers", reason="the Hugging Face `tokenizers` package is not installed")


def _generator():
    spec = importlib.util.spec_from_file_location("conformance_generate_tokenizer", CONF / "generate_tokenizer.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _stored(name: str) -> dict:
    return json.loads((CONF / name).read_text(encoding="utf-8"))


def test_toy_vectors_and_asset_are_not_stale():
    fixture, blob = _generator().build_toy()
    built = json.loads(json.dumps(fixture))
    stored = _stored("tokenizer_toy.json")
    for section, expected in built.items():
        assert stored[section] == expected, (
            f"tokenizer_toy.json section {section!r} drifted: rerun generate_tokenizer.py"
        )
    assert set(stored) == set(built)
    assert (CONF / "tokenizer_toy.edgetok").read_bytes() == blob, "tokenizer_toy.edgetok drifted"


def test_toy_vectors_cover_every_language_and_malformed_unicode():
    stored = _stored("tokenizer_toy.json")
    cats = {r["category"] for r in stored["encode"]}
    assert cats >= {"english", "greek", "greeklish", "malformed", "specials", "unknown", "long"}
    assert any("\ud800" in r["text"] for r in stored["encode"]), "lone surrogate case missing"


def test_toy_asset_is_small_and_labelled_invented():
    blob = (CONF / "tokenizer_toy.edgetok").read_bytes()
    assert len(blob) < 20_000
    assert b"invented" in blob[:400]


def test_real_vectors_meta_and_size():
    stored = _stored("tokenizer_e5_small.json")
    meta = stored["meta"]
    assert meta["repo"] == "intfloat/multilingual-e5-small"
    assert len(meta["revision"]) == 40
    assert len(stored["encode"]) >= 150
    cats = {r["category"] for r in stored["encode"]}
    assert cats >= {"greek_monotonic", "greek_polytonic", "english", "greeklish", "mixed_script", "emoji", "malformed"}
    assert (CONF / "tokenizer_e5_small.json").stat().st_size < 2_000_000


@pytest.fixture(scope="module")
def real_tokenizer():
    if not REAL_JSON.exists():
        pytest.skip(
            f"{REAL_JSON} not cached (run `python scripts/build_tokenizer_asset.py`); real vectors not re-checked"
        )
    raw = REAL_JSON.read_bytes()
    stored = _stored("tokenizer_e5_small.json")
    assert hashlib.sha256(raw).hexdigest() == stored["meta"]["tokenizer_json_sha256"], (
        "cached tokenizer.json is not the revision the vectors were built from"
    )
    return tokenizers.Tokenizer.from_str(raw.decode("utf-8")), stored


def test_real_vectors_match_the_library(real_tokenizer):
    tok, stored = real_tokenizer
    gen = _generator()
    rows = stored["encode"][::3]
    for row in rows:
        text = row.get("reference_text", gen.reference_text(row["text"]))
        assert tok.encode(text).ids == row["ids"], f"stale e5 vector for category {row['category']}"
    norm = tok.normalizer
    for row in stored["normalise"][::25]:
        assert norm.normalize_str(gen.reference_text(row["in"])) == row["out"], "stale e5 normalisation vector"
