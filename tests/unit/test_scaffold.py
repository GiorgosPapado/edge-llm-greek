"""Scaffold invariants: the package imports and git blocks weight files."""
import subprocess
from pathlib import Path

import edge_llm

ROOT = Path(__file__).resolve().parents[2]


def test_version_present():
    """The package exposes a version string."""
    assert edge_llm.__version__


def test_gitignore_blocks_weights():
    """Weight and run artefacts are ignored by git (no weights in git invariant)."""
    paths = [
        "models/x.bin", "a.gguf", "b.litertlm", "c.onnx", "runs/r.json",
        "data/private/questions.csv",
    ]
    out = subprocess.run(
        ["git", "check-ignore", *paths], cwd=ROOT, capture_output=True, text=True, timeout=30
    ).stdout.split()
    assert sorted(out) == sorted(paths)
