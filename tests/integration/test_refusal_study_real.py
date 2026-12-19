"""Opt-in (marker `model`): one real greedy generation through the refusal-study worker path.

Needs: models/llm/Qwen3-0.6B-Q4_K_M.gguf (pinned in data/registry/app_models.yaml) and llama-cpp-python (extra `llm`).
Skips with a reason naming what is missing. Run: pytest -m model tests/integration/test_refusal_study_real.py
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import refusal_study as rs  # noqa: E402


@pytest.mark.model
def test_worker_generates_greedy_answer_for_greek_prompt(tmp_path):
    gguf = rs.MODEL_DIR / "Qwen3-0.6B-Q4_K_M.gguf"
    if not gguf.exists():
        pytest.skip(f"missing GGUF {gguf} (pinned in data/registry/app_models.yaml)")
    if importlib.util.find_spec("llama_cpp") is None:
        pytest.skip("llama-cpp-python not installed (pip install -e '.[llm]'); needed to run the GGUF")
    prompt = rs.P.build_prompt("Πότε εμφανίζεται ο δάκος της ελιάς;", ["Ο δάκος της ελιάς εμφανίζεται το καλοκαίρι."])
    job = {"key": "qwen3-0.6b|gold|current|t1", "model": "qwen3-0.6b", "prompt": prompt}
    jobs, out = tmp_path / "jobs.jsonl", tmp_path / "out.jsonl"
    jobs.write_text(json.dumps(job, ensure_ascii=False) + "\n", encoding="utf-8")
    cmd = [sys.executable, str(ROOT / "tools" / "refusal_study.py"), "worker", "qwen3-0.6b", str(jobs), str(out), "0"]
    done = subprocess.run(cmd, timeout=600, check=False, capture_output=True, text=True, encoding="utf-8")
    assert done.returncode == 0, done.stderr[-300:]
    rec = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
    assert rec["text"].strip() and rec["n_new_tokens"] <= rs.MAX_NEW and rec["finish_reason"] in ("stop", "length")
