"""Real-model check of the gate-calibration worker: e5-small int8 queries against the shipped-style bundle.

Needs models/embed/multilingual-e5-small, models/embed/onnx/multilingual-e5-small/int8/model.onnx and the `embed`
extra (marker `model`; skips with a reason otherwise). Takes about a minute on CPU.
Run: python -m pytest -q -rs -m model tests/integration/test_gate_calibration_real.py
Pins the finding (not a correctness claim): on this invented corpus the 0.3 placeholder refuses nothing, and the
phone query "ποια η πρωτευουσα τησ γαλλιασ" scores above 0.3 and below the median in-corpus score.
"""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
EMB = ROOT / "models" / "embed"
INT8 = EMB / "onnx" / "multilingual-e5-small" / "int8" / "model.onnx"

pytestmark = pytest.mark.model


def test_worker_features_phone_query_passes_the_placeholder(tmp_path):
    """Run the worker into tmp_path and check the recorded scores (Greek, English, Greeklish, informal Greek)."""
    if not (EMB / "multilingual-e5-small").exists():
        pytest.skip(f"model files missing: {EMB / 'multilingual-e5-small'}")
    if not INT8.exists():
        pytest.skip(f"int8 ONNX missing: {INT8}")
    spec = importlib.util.spec_from_file_location("gate_calibration_tool_real", ROOT / "tools" / "gate_calibration.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    out = tmp_path / "features.json"
    tool.worker("onnx_int8", out)
    items = json.loads(out.read_text(encoding="utf-8"))["items"]
    assert {i["language"] for i in items} == {"el", "el_informal", "en", "greeklish"}
    phone = next(i for i in items if i["qid"] == tool.PHONE_QID)
    assert phone["text"] == "ποια η πρωτευουσα τησ γαλλιασ" and phone["S1"] >= 0.3
    in_s1 = sorted(i["S1"] for i in items if i["set"] == "in")
    assert phone["S1"] < in_s1[len(in_s1) // 2]
    assert all(i["S1"] >= 0.3 for i in items), "the 0.3 placeholder was expected to refuse nothing on this corpus"
