"""Pins tools/refusal_study.py::data_snapshot_hash: it hashes an explicit file list, so adding key_facts.jsonl to
data/eval/synthetic_retrieval does not change the hash recorded in results/rag/refusal_study.json.

Pure (reads committed data, writes only to tmp_path). Run: pytest tests/unit/test_refusal_snapshot_hash.py
"""

import importlib.util
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load():
    spec = importlib.util.spec_from_file_location("refusal_study_under_test", ROOT / "tools/refusal_study.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_hash_ignores_extra_jsonl_files(tmp_path):
    tool = _load()
    for name in tool.SNAPSHOT_FILES:
        shutil.copy(tool.DATA / name, tmp_path / name)
    before = tool.data_snapshot_hash(tmp_path)
    (tmp_path / "key_facts.jsonl").write_bytes('{"fact": "Δεκέμβριος dekemvrios December"}\n'.encode())
    assert tool.data_snapshot_hash(tmp_path) == before, "key_facts.jsonl changed the snapshot hash"


def test_hash_matches_recorded_study():
    tool = _load()
    recorded = json.loads((ROOT / "results/rag/refusal_study.json").read_text(encoding="utf-8"))
    meta = recorded.get("metadata", recorded)
    assert tool.data_snapshot_hash() == meta["data_snapshot_hash"], "dataset hash no longer reproduces the study"
