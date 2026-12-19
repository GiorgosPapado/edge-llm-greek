"""Ed25519 signing of the app's download manifest. The PRIVATE key never lives in the repo.

Envelope (matches app/lib/download/manifest.dart): {"payload": "<json text>", "signature": "<base64>"}; the signature
covers the exact UTF-8 bytes of ``payload``.

Commands (the private key is only ever read from / written to --key, default ~/.edge-llm/dev_manifest_ed25519.seed):
  keygen              create a DEV key (refuses to overwrite) and print ONLY the public key (hex)
  pubkey              print the public key (hex) of the key file
  sign PAYLOAD OUT    sign the payload JSON file, write the envelope to OUT

Requires `cryptography` (pip install cryptography). The DEV key signs a personal test build only: it is not a release
key and the public half is a constant in app/lib/download/ed25519_verifier.dart.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
from pathlib import Path

DEFAULT_KEY = Path.home() / ".edge-llm" / "dev_manifest_ed25519.seed"


def _load(key_path: Path):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    seed = bytes.fromhex(key_path.read_text(encoding="ascii").strip())
    if len(seed) != 32:
        raise ValueError(f"{key_path}: expected a 32-byte hex seed")
    return Ed25519PrivateKey.from_private_bytes(seed)


def public_hex(key_path: Path) -> str:
    """Public key (hex) for the seed file."""
    from cryptography.hazmat.primitives import serialization

    raw = _load(key_path).public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    return raw.hex()


def keygen(key_path: Path) -> str:
    """Create a new seed file (mode 0600 where supported); refuses to overwrite. Returns the public key hex."""
    if key_path.exists():
        raise FileExistsError(f"{key_path} exists; refusing to overwrite a signing key")
    key_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="ascii") as f:
        f.write(os.urandom(32).hex() + "\n")
    return public_hex(key_path)


def sign_payload(payload_text: str, key_path: Path) -> str:
    """Envelope JSON text for ``payload_text`` (signature over its UTF-8 bytes)."""
    sig = _load(key_path).sign(payload_text.encode("utf-8"))
    return json.dumps({"payload": payload_text, "signature": base64.b64encode(sig).decode("ascii")}, ensure_ascii=False)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--key", type=Path, default=DEFAULT_KEY)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("keygen")
    sub.add_parser("pubkey")
    s = sub.add_parser("sign")
    s.add_argument("payload", type=Path)
    s.add_argument("out", type=Path)
    a = p.parse_args(argv)
    if a.cmd == "keygen":
        print(keygen(a.key))
    elif a.cmd == "pubkey":
        print(public_hex(a.key))
    else:
        text = a.payload.read_text(encoding="utf-8")
        json.loads(text)  # must be valid JSON
        a.out.write_text(sign_payload(text, a.key), encoding="utf-8")
        print(f"signed {a.payload} -> {a.out} (public key {public_hex(a.key)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
