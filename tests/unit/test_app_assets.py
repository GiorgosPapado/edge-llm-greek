"""Committed app assets (signed manifest, catalog, index) stay consistent with the registry and the pinned DEV key.

No network, no weights. The signature checks need `cryptography` (skipped with a reason without it). Text cases cover
Greek, English and Greeklish payloads.
"""
from __future__ import annotations

import base64
import json
import re
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import build_app_assets as baa  # noqa: E402
import sign_manifest as sm  # noqa: E402

ASSETS = ROOT / "app" / "assets"
DART_VERIFIER = ROOT / "app" / "lib" / "download" / "ed25519_verifier.dart"


def test_entry_name_matches_the_dart_rule() -> None:
    """Names are what `entryNameFor` produces for candidate ids (model-quant): separators collapse to '-'."""
    assert baa.entry_name("Qwen3-1.7B", "Q4_K_M") == "Qwen3-1-7B-Q4-K-M.gguf"
    assert baa.entry_name("ελιά", "Q4") == "Q4.gguf"  # non-ASCII is dropped like the Dart regex does
    assert baa.entry_name("psekasmos elias", "Q8") == "psekasmos-elias-Q8.gguf"
    assert baa.entry_name("olive fly", "Q4_0") == "olive-fly-Q4-0.gguf"


def test_registry_is_fully_pinned_and_urls_use_the_commit() -> None:
    reg = baa.load_registry()
    assert len(reg["models"]) >= 2
    for m in reg["models"]:
        assert baa.resolve_url(m) == f"https://huggingface.co/{m['repo']}/resolve/{m['revision']}/{m['file']}"
        assert "/main/" not in baa.resolve_url(m)
        assert m["licence_register_id"] in {r["id"] for r in yaml.safe_load(
            (ROOT / "data/registry/licences.yaml").read_text("utf-8"))["rows"]}  # fmt: skip


def test_catalog_is_labelled_synthetic_and_lists_every_manifest_entry() -> None:
    reg = baa.load_registry()
    cat = baa.build_catalog(reg)
    assert cat["synthetic"] is True and "unmeasured placeholder" in cat["label"]
    names = {baa.entry_name(c["model"], c["quant"]) for c in cat["candidates"]}
    payload = json.loads(baa.build_payload(reg))
    assert names == {e["name"] for e in payload["entries"]}


def test_committed_manifest_payload_matches_the_registry() -> None:
    env = json.loads((ASSETS / "manifest.json").read_text("utf-8"))
    assert env["payload"] == baa.build_payload(baa.load_registry()), "run: python tools/build_app_assets.py manifest"
    assert json.loads((ASSETS / "catalog.json").read_text("utf-8")) == baa.build_catalog(baa.load_registry())


def _pinned_public_key() -> bytes:
    m = re.search(r"devManifestPublicKeyHex = '([0-9a-f]{64})'", DART_VERIFIER.read_text("utf-8"))
    assert m, "pinned key constant not found"
    return bytes.fromhex(m.group(1))


def test_committed_manifest_signature_verifies_under_the_pinned_dev_key() -> None:
    pytest.importorskip("cryptography", reason="pip install cryptography")
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    env = json.loads((ASSETS / "manifest.json").read_text("utf-8"))
    pub = Ed25519PublicKey.from_public_bytes(_pinned_public_key())
    pub.verify(base64.b64decode(env["signature"]), env["payload"].encode("utf-8"))
    with pytest.raises(InvalidSignature):
        pub.verify(base64.b64decode(env["signature"]), (env["payload"] + " ").encode("utf-8"))


@pytest.mark.parametrize("note", ["Ελιά και δάκος", "olive fly", "psekasmos elias"])
def test_sign_roundtrip_and_wrong_key(tmp_path: Path, note: str) -> None:
    pytest.importorskip("cryptography", reason="pip install cryptography")
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    k1, k2 = tmp_path / "k1.seed", tmp_path / "k2.seed"
    pub1 = sm.keygen(k1)
    sm.keygen(k2)
    with pytest.raises(FileExistsError):
        sm.keygen(k1)  # never overwrites a signing key
    env = json.loads(sm.sign_payload(json.dumps({"note": note}, ensure_ascii=False), k1))
    sig = base64.b64decode(env["signature"])
    Ed25519PublicKey.from_public_bytes(bytes.fromhex(pub1)).verify(sig, env["payload"].encode("utf-8"))
    with pytest.raises(InvalidSignature):
        Ed25519PublicKey.from_public_bytes(bytes.fromhex(sm.public_hex(k2))).verify(sig, env["payload"].encode("utf-8"))


def test_bundled_index_matches_the_pinned_embedder_and_is_small() -> None:
    idx = ASSETS / "index"
    man = json.loads((idx / "manifest.json").read_text("utf-8"))
    spec = next(r for r in yaml.safe_load((ROOT / "data/registry/embedders.yaml").read_text("utf-8"))["rows"]
                if r["id"] == "multilingual-e5-small")  # fmt: skip
    assert man["embedder_id"] == spec["id"] and man["embedder_revision"] == spec["revision"]
    assert man["dense_dtype"] == "fp32" and man["n_chunks"] == 64
    assert sum(p.stat().st_size for p in idx.iterdir()) < 2_000_000
    corpus = (ROOT / "data/eval/synthetic_retrieval/passages.jsonl").read_text("utf-8").splitlines()
    assert man["n_chunks"] == len([line for line in corpus if line.strip()])  # one chunk per short synthetic passage
