"""Build the small committed assets of the Android test build from data/registry/app_models.yaml.

  check      re-query Hugging Face (HEAD on /resolve/<revision>/<file>, 30 s timeout, no token) and fail if the pinned
             size or SHA-256 differ from the yaml. Needs network.
  manifest   write app/assets/manifest.json (signed envelope; the PRIVATE key stays outside the repo, see
             tools/sign_manifest.py) and app/assets/catalog.json (candidates + tier models, UNMEASURED placeholders).
  index      build-index (multilingual-e5-small, pinned revision, passage prefix, fp32 rows) over the invented synthetic
             corpus data/eval/synthetic_retrieval/passages.jsonl, copy the 4 mobile files into app/assets/index/.
             Needs the `embed` extra and models/embed/multilingual-e5-small. Also writes the not-found `gate` block
             (S2 margin, PROVISIONAL, INVENTED corpus) from results/rag/gate_calibration.json into the index manifest.

  gate       rewrite only the gate block of app/assets/index/manifest.json (after the study changed) and bump the
             index asset version; checks that results_file exists and matches results_sha256.

Usage: python tools/build_app_assets.py {check|manifest|index|gate} [--key PATH]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from edge_llm.rag.gate import provisional_from_study  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sign_manifest  # noqa: E402

REGISTRY = ROOT / "data" / "registry" / "app_models.yaml"
ASSETS = ROOT / "app" / "assets"
CORPUS = ROOT / "data" / "eval" / "synthetic_retrieval" / "passages.jsonl"
GATE_STUDY = ROOT / "results" / "rag" / "gate_calibration.json"
GATE_STUDY_REL = "results/rag/gate_calibration.json"
HTTP_TIMEOUT_S = 30
BUILD_TIMEOUT_S = 1800
INDEX_FILES = ("manifest.json", "chunks.json", "bm25.json", "vectors.bin")
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
REV_RE = re.compile(r"^[0-9a-f]{40}$")


def entry_name(model: str, quant: str) -> str:
    """Same rule as `entryNameFor` in app/lib/app/services.dart (candidate id = '<model>-<quant>')."""
    base = re.sub(r"[^A-Za-z0-9]+", "-", f"{model}-{quant}")
    return re.sub(r"^-+|-+$", "", base) + ".gguf"


def load_registry(path: Path = REGISTRY) -> dict:
    """Parse and validate the yaml (pinned 40-hex revision, 64-hex sha, positive size)."""
    reg = yaml.safe_load(path.read_text(encoding="utf-8"))
    for m in reg["models"]:
        if not REV_RE.match(m["revision"]) or not SHA_RE.match(m["sha256"]) or int(m["size"]) <= 0:
            raise ValueError(f"{m['model']}: revision/sha256/size not pinned")
    return reg


def resolve_url(m: dict) -> str:
    """Commit-pinned download URL (never /main/)."""
    return f"https://huggingface.co/{m['repo']}/resolve/{m['revision']}/{m['file']}"


def build_payload(reg: dict) -> str:
    """Manifest payload JSON text (deterministic key order)."""
    entries = [
        {
            "name": entry_name(m["model"], m["quant"]),
            "url": resolve_url(m),
            "sha256": m["sha256"],
            "size": int(m["size"]),
            "version": "1",
        }
        for m in reg["models"]
    ]
    return json.dumps({"entries": entries, "resolved_on": reg["resolved_on"]}, indent=1, ensure_ascii=False)


def build_catalog(reg: dict) -> dict:
    """Catalog JSON for CandidateCatalog.fromJsonString; `synthetic: true`, placeholder tiers."""
    cands = []
    for m in reg["models"]:
        cands.append(
            {
                "model": m["model"],
                "quant": m["quant"],
                "params_b": m["params_b"],
                "bits_per_weight": m["bits_per_weight"],
                "n_layers": m["n_layers"],
                "n_kv_heads": m["n_kv_heads"],
                "head_dim": m["head_dim"],
                "download_gb": round(int(m["size"]) / 1e9, 2),
                "size_bytes": int(m["size"]),  # exact file size: the RAM estimate never goes below it
            }
        )
        if m.get("quality") is not None:  # only from a committed eval result; never invented
            cands[-1]["quality"] = m["quality"]
    return {"synthetic": True, "label": reg["catalog_label"], "candidates": cands, "tiers": reg["tiers"]}


def cmd_check(reg: dict) -> int:
    """HEAD every pinned file; compare LFS size and sha256 with the yaml."""

    class _NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *a, **k):  # the first response carries x-linked-* headers
            return None

    opener = urllib.request.build_opener(_NoRedirect)
    bad = 0
    for m in reg["models"]:
        req = urllib.request.Request(resolve_url(m), method="HEAD")
        try:
            resp = opener.open(req, timeout=HTTP_TIMEOUT_S)
        except urllib.error.HTTPError as e:  # 302 to the CDN is expected
            resp = e
        h = resp.headers
        size = int(h.get("x-linked-size", -1))
        etag = (h.get("x-linked-etag") or "").strip('"')
        ok = size == int(m["size"]) and etag == m["sha256"]
        print(f"{'ok ' if ok else 'BAD'} {m['file']} size={size} sha256={etag[:12]}")
        bad += not ok
    return 1 if bad else 0


def cmd_manifest(reg: dict, key: Path) -> int:
    """Write the signed manifest and the catalog assets."""
    ASSETS.mkdir(parents=True, exist_ok=True)
    (ASSETS / "manifest.json").write_text(sign_manifest.sign_payload(build_payload(reg), key), encoding="utf-8")
    (ASSETS / "catalog.json").write_text(json.dumps(build_catalog(reg), indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {ASSETS / 'manifest.json'} (public key {sign_manifest.public_hex(key)}) and catalog.json")
    return 0


def file_sha256(path: Path) -> str:
    """SHA-256 (lowercase hex) of a file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_results_hash(block: dict, root: Path = ROOT) -> None:
    """The block's ``results_file`` must exist under ``root`` and match ``results_sha256``; raises ValueError."""
    rel, want = block.get("results_file"), block.get("results_sha256")
    if not rel or not want:
        raise ValueError("gate block needs results_file and results_sha256 to be verified")
    path = root / rel
    if not path.is_file():
        raise ValueError(f"gate results file {rel} does not exist")
    if file_sha256(path) != want:
        raise ValueError(f"gate results file {rel} does not match results_sha256 (regenerate the block)")


def add_gate_block(manifest_path: Path, study_path: Path = GATE_STUDY) -> dict:
    """Add the not-found gate block (margin score S2, status provisional_synthetic) to an index manifest.json.

    The threshold is the raw dev value at the FRR <= 5% operating point of the committed study; the corpus is INVENTED,
    so the status can never be `calibrated` here. The block records the index's ``corpus_fingerprint`` (read from the
    manifest) and the SHA-256 of the study file, which is re-checked (file exists, hash matches) before writing.
    """
    study = json.loads(study_path.read_text(encoding="utf-8"))
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if "corpus_fingerprint" not in data:
        raise ValueError(f"{manifest_path} has no corpus_fingerprint to bind the gate block to")
    block = provisional_from_study(
        study, GATE_STUDY_REL, "S2", data["corpus_fingerprint"], file_sha256(study_path)).to_dict()
    verify_results_hash(block, study_path.parents[2])  # study_path = <root>/results/rag/<file>
    data["gate"] = block
    manifest_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return block


def cmd_gate() -> int:
    """Rewrite only the gate block of the bundled index manifest (no re-embedding) and bump the index version."""
    out = ASSETS / "index"
    manifest = out / "manifest.json"
    before = manifest.read_bytes()
    add_gate_block(manifest)
    if manifest.read_bytes() == before:
        print("gate block unchanged")
        return 0
    ver_file = out / "index_version.json"
    version = json.loads(ver_file.read_text())["version"] + 1
    ver_file.write_text(json.dumps({"version": version}), encoding="utf-8")
    print(f"gate block rewritten in {manifest}; index asset version -> v{version}")
    return 0


def cmd_index() -> int:
    """Rebuild the bundled index; bump the integer version when the bundle content changed."""
    out = ASSETS / "index"
    with tempfile.TemporaryDirectory() as tmp:
        corpus = Path(tmp) / "corpus"
        corpus.mkdir()
        shutil.copy(CORPUS, corpus / "passages.jsonl")
        bundle = Path(tmp) / "bundle"
        cmd = [sys.executable, "-m", "edge_llm.cli", "build-index", "--corpus", str(corpus), "--out", str(bundle),
               "--embedder", "multilingual-e5-small", "--backend", "torch_fp32", "--dtype", "fp32"]  # fmt: skip
        subprocess.run(cmd, cwd=ROOT, check=True, timeout=BUILD_TIMEOUT_S)
        add_gate_block(bundle / "manifest.json")
        out.mkdir(parents=True, exist_ok=True)
        old_ver_file = out / "index_version.json"
        old = json.loads(old_ver_file.read_text()) if old_ver_file.exists() else {"version": 0}
        changed = any(not (out / f).exists() or (out / f).read_bytes() != (bundle / f).read_bytes()
                      for f in INDEX_FILES)
        for f in INDEX_FILES:
            shutil.copy(bundle / f, out / f)
    version = old["version"] + (1 if changed else 0)
    if version == 0:
        version = 1
    old_ver_file.write_text(json.dumps({"version": version}), encoding="utf-8")
    size = sum((out / f).stat().st_size for f in INDEX_FILES)
    print(f"index asset v{version}: {size} bytes in {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["check", "manifest", "index", "gate"])
    p.add_argument("--key", type=Path, default=sign_manifest.DEFAULT_KEY)
    a = p.parse_args(argv)
    if a.cmd == "index":
        return cmd_index()
    if a.cmd == "gate":
        return cmd_gate()
    reg = load_registry()
    return cmd_check(reg) if a.cmd == "check" else cmd_manifest(reg, a.key)


if __name__ == "__main__":
    sys.exit(main())
