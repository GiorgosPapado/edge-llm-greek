"""Pins the not-found gate configuration: status semantics, the provisional block built from the committed study, the
decision rule, and the bundle-assets builder block (tools/build_app_assets.py).

Needs nothing (pure; reads the committed results/rag/gate_calibration.json).
Run: python -m pytest tests/unit/test_gate.py
Conformance with the Dart port is tests/fixtures/conformance/gate.json (drift test in test_rag_components.py).
Scores are SYNTHETIC arrays; Greek, informal Greek, English and Greeklish cases carry no model.
"""
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from edge_llm.rag import gate
from edge_llm.rag.gate import GateConfig, GateConfigError

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "results" / "rag" / "gate_calibration.json"


def _load(path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"score": "margin", "threshold": 0.02, "status": "provisional_synthetic", "results_file": "r.json",
         "n": 330, "calibration_corpus": "INVENTED"},
        {"score": "cosine", "threshold": 0.5, "status": "calibrated", "results_file": "results/real.json",
         "n": 800, "calibration_corpus": "real Greek sources, agronomist-reviewed", "results_sha256": "ab" * 32,
         "n_clusters": 120, "corpus_fingerprint": "cd" * 32},
        {"score": "margin", "threshold": 0.0001, "status": "placeholder"},  # bounds: margin 0 < t < 0.5
        {"score": "margin", "threshold": 0.499, "status": "placeholder"},
        {"score": "cosine", "threshold": 1.0, "status": "placeholder"},  # cosine 0 < t <= 1
        {"score": "cosine", "threshold": 0.0001, "status": "placeholder"},
    ],
)
def test_accepted_configs(kwargs):
    cfg = GateConfig(**kwargs)
    assert cfg.calibrated == (cfg.status == "calibrated")
    assert GateConfig.from_dict(cfg.to_dict()) == cfg


@pytest.mark.parametrize(
    "kwargs",
    [
        {"status": "calibrated"},  # no results file, no corpus
        {"status": "calibrated", "results_file": "r.json"},  # no corpus
        {"status": "calibrated", "results_file": "r.json", "calibration_corpus": "INVENTED"},
        {"status": "calibrated", "results_file": "r.json", "calibration_corpus": "synthetic passages"},
        {"status": "calibrated", "results_file": "results/rag/synthetic_gate.json", "calibration_corpus": "real",
         "results_sha256": "ab" * 32},
        {"status": "calibrated", "results_file": "r.json", "calibration_corpus": "real"},  # no results_sha256
        {"status": "calibrated", "results_file": "r.json", "calibration_corpus": "real", "results_sha256": "xyz"},
        {"status": "calibrated", "results_file": "r.json", "calibration_corpus": "real", "results_sha256": "AB" * 32},
        {"corpus_fingerprint": "not-hex"},
        {"score": "margin", "threshold": 0.0},  # bounds
        {"score": "margin", "threshold": 0.5},
        {"score": "margin", "threshold": 1.5},
        {"score": "margin", "threshold": -0.01},
        {"score": "cosine", "threshold": 0.0},
        {"score": "cosine", "threshold": 1.01},
        {"status": "done"},
        {"score": "zscore"},
        {"threshold": float("nan")},
        {"threshold": True},
    ],
)
def test_rejected_configs(kwargs):
    with pytest.raises(GateConfigError):
        GateConfig(**kwargs)


def test_from_dict_requires_the_core_keys():
    with pytest.raises(GateConfigError):
        GateConfig.from_dict({"score": "margin"})


@pytest.mark.parametrize(
    ("score", "threshold", "refused"),
    [(None, 0.3, True), (0.29, 0.3, True), (0.3, 0.3, False), (0.9, 0.3, False), (-0.1, 0.0, True)],
)
def test_refuses_boundaries(score, threshold, refused):
    assert gate.refuses(score, threshold) is refused


def test_gate_score_margin_and_cosine_over_variants():
    flat = [0.8] * 20
    greek = [0.88] + [0.5] * 19  # margin 0.38
    greeklish = [[0.7] + [0.69] * 19, [0.6] + [0.2] * 19]  # second variant wins on margin, first on cosine
    margin_cfg = GateConfig("margin", 0.1, "provisional_synthetic", "r.json", 1, "INVENTED")
    assert gate.gate_score(margin_cfg, [greek]) == pytest.approx(0.38)
    assert gate.gate_score(margin_cfg, [flat]) == pytest.approx(0.0)
    assert gate.gate_score(margin_cfg, greeklish) == pytest.approx(0.4)
    assert gate.gate_score(GateConfig.placeholder(), greeklish) == pytest.approx(0.7)
    assert gate.gate_score(margin_cfg, [[0.9]]) is None and gate.gate_score(margin_cfg, []) is None


def test_provisional_block_comes_from_the_committed_study_and_is_never_calibrated():
    study = json.loads(STUDY.read_text(encoding="utf-8"))
    point = study["results"]["pre_test"]["dev"]["operating_points"]["S2"]
    cfg = gate.provisional_from_study(study, "results/rag/gate_calibration.json")
    assert cfg.score == "margin" and cfg.threshold == point["threshold"]
    assert cfg.status == "provisional_synthetic" and not cfg.calibrated
    assert cfg.n == point["n_in_corpus"] + point["n_out_of_corpus"] == 330
    assert cfg.calibration_corpus == "INVENTED"
    with pytest.raises(GateConfigError):  # the same block cannot be promoted without real data
        GateConfig(**{**cfg.to_dict(), "status": "calibrated"})


FP = "ab" * 32


def test_build_app_assets_writes_the_gate_block_into_the_index_manifest(tmp_path):
    tool = _load("tools/build_app_assets.py", "build_app_assets_gate_test")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"bundle_version": 1, "corpus_fingerprint": FP}), encoding="utf-8")
    tool.add_gate_block(manifest)
    written = json.loads(manifest.read_text(encoding="utf-8"))
    assert written["bundle_version"] == 1
    cfg = GateConfig.from_dict(written["gate"])
    assert cfg.status == "provisional_synthetic" and cfg.score == "margin"
    assert cfg.results_file == "results/rag/gate_calibration.json"
    assert cfg.corpus_fingerprint == FP and cfg.n_clusters == 57 and cfg.n == 330
    assert cfg.results_sha256 == hashlib.sha256(STUDY.read_bytes()).hexdigest()


def test_build_app_assets_needs_a_fingerprint_and_verifies_the_results_hash(tmp_path):
    tool = _load("tools/build_app_assets.py", "build_app_assets_gate_test2")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"bundle_version": 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="corpus_fingerprint"):
        tool.add_gate_block(manifest)
    good = {"results_file": "results/rag/gate_calibration.json",
            "results_sha256": hashlib.sha256(STUDY.read_bytes()).hexdigest()}
    tool.verify_results_hash(good, ROOT)
    with pytest.raises(ValueError, match="does not match"):
        tool.verify_results_hash({**good, "results_sha256": "0" * 64}, ROOT)
    with pytest.raises(ValueError, match="does not exist"):
        tool.verify_results_hash({**good, "results_file": "results/rag/nope.json"}, ROOT)
    with pytest.raises(ValueError, match="needs"):
        tool.verify_results_hash({"results_file": good["results_file"]}, ROOT)


def test_committed_asset_gate_block_matches_the_committed_study_and_index():
    block = json.loads((ROOT / "app/assets/index/manifest.json").read_text(encoding="utf-8"))
    tool = _load("tools/build_app_assets.py", "build_app_assets_gate_test3")
    tool.verify_results_hash(block["gate"], ROOT)  # study regenerated -> run build_app_assets.py gate
    cfg = GateConfig.from_dict(block["gate"])
    assert cfg.corpus_fingerprint == block["corpus_fingerprint"], "gate block bound to another index"


@pytest.mark.parametrize(
    "raw",
    [{"score": "margin", "threshold": 0.2, "status": "provisional_synthetic", "results_file": 5},  # non-string
     {"score": "margin", "threshold": "0.2", "status": "placeholder"},
     {"score": ["margin"], "threshold": 0.2, "status": "placeholder"}],
)
def test_from_dict_wraps_type_errors_as_gate_config_error(raw):
    with pytest.raises(GateConfigError):
        GateConfig.from_dict(raw)


def _block(**over):
    base = {"score": "margin", "threshold": 0.02, "status": "provisional_synthetic", "results_file": "r.json",
            "n": 3, "calibration_corpus": "INVENTED", "corpus_fingerprint": FP}
    return {**base, **over}


@pytest.mark.parametrize(
    ("raw", "bundle_fp", "want_score", "want_fallback"),
    [
        (None, FP, "cosine", None),
        (_block(), FP, "margin", None),
        (_block(), "ef" * 32, "cosine", gate.FALLBACK_MISMATCH),
        ({k: v for k, v in _block().items() if k != "corpus_fingerprint"}, FP, "cosine", gate.FALLBACK_MISSING),
        ({"score": "cosine", "threshold": 0.4, "status": "placeholder"}, "ef" * 32, "cosine", None),
    ],
)
def test_resolve_bundle_gate_falls_back_to_the_placeholder_on_a_fingerprint_problem(
    raw, bundle_fp, want_score, want_fallback
):
    cfg, why = gate.resolve_bundle_gate(raw, bundle_fp)
    assert (cfg.score, why) == (want_score, want_fallback)
    if want_fallback:
        assert cfg == GateConfig.placeholder()  # 0.3 cosine, status placeholder


def test_resolve_bundle_gate_raises_for_an_invalid_block():
    with pytest.raises(GateConfigError):
        gate.resolve_bundle_gate(_block(threshold=2.0), FP)
