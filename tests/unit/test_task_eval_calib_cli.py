"""tools/task_eval.py --jobs calib (plan, run) and calib-report with a fake llama.cpp backend (no GPU or model).

The eval set is the committed v1 data (read only, dev jobs only); everything else lives under tmp_path. The fake
answers are Greek; the questions cover Greek, English and Greeklish scripts.
Run: pytest tests/unit/test_task_eval_calib_cli.py
"""

import json

import pytest
from task_eval_cli_helpers import FakeWorld, common_args, cuda_dir, load_tool, make_env, make_manifests, run_dev

from edge_llm.compress import task_eval_calib as tc


@pytest.fixture(scope="module")
def tool():
    return load_tool()


@pytest.fixture()
def manifests(tmp_path):
    return make_manifests(tmp_path / "runs")


def run_calib(tool, tmp_path, world, manifests, tag="t1"):
    argv = ["run", *common_args(tmp_path, manifests, tag), "--jobs", "calib", "--llama-dir", cuda_dir(tmp_path)]
    return tool.main([*argv, "--device", "CUDA0"], make_env(tool, tmp_path, world))


def test_plan_calib_reports_the_family_and_writes_nothing(tool, tmp_path, manifests):
    world = FakeWorld()
    assert (
        tool.main(["plan", *common_args(tmp_path, manifests), "--jobs", "calib"], make_env(tool, tmp_path, world)) == 0
    )
    text = world.text
    assert "jobs per config: 44" in text and "(A5 calib)" in text and "'wrong4': 44" in text
    assert "'wrong4': 11" in text and "on-topic unanswerable: not present" in text
    assert "configs: 10" in text and text.count("[pending]") == 10 and world.backends == []
    assert not (tmp_path / "runs" / "task_eval").exists()


def test_standard_plan_is_unchanged(tool, tmp_path, manifests):
    world = FakeWorld()
    assert tool.main(["plan", *common_args(tmp_path, manifests)], make_env(tool, tmp_path, world)) == 0
    assert "jobs per config: 100" in world.text and "(A5 calib)" not in world.text


def test_calib_run_has_its_own_cache_and_prompt_set(tool, tmp_path, manifests):
    assert run_dev(tool, tmp_path, FakeWorld(), manifests) == 0  # standard run first (same tag)
    world = FakeWorld()
    assert run_calib(tool, tmp_path, world, manifests) == 0
    assert all(b.calls == 44 for b in world.backends) and len(world.backends) == 10
    std = json.loads((tmp_path / "runs" / "task_eval" / "t1" / "results.json").read_text(encoding="utf-8"))
    cal = json.loads((tmp_path / "runs" / "task_eval" / "t1-calib" / "results.json").read_text(encoding="utf-8"))
    e_std, e_cal = next(iter(std["entries"].values())), next(iter(cal["entries"].values()))
    assert len(e_std["answers"]) == 100 and len(e_cal["answers"]) == 44  # the standard cache was not overwritten
    assert e_std["prompt_set_sha256"] != e_cal["prompt_set_sha256"]
    assert all(k.endswith("|wrong4") for k in e_cal["answers"])


def test_calib_report_joins_the_two_caches(tool, tmp_path, manifests):
    assert run_dev(tool, tmp_path, FakeWorld(), manifests) == 0
    assert run_calib(tool, tmp_path, FakeWorld(), manifests) == 0
    out = tmp_path / "results" / "adaptation" / "sft_calibration"
    world = FakeWorld()
    argv = ["calib-report", *common_args(tmp_path, manifests), "--out", str(out), "--n-boot", "50"]
    assert tool.main(argv, make_env(tool, tmp_path, world)) == 0
    data = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    res = data["results"]
    assert res["families"] == {"wrong4": 44} and res["clusters"] == {"wrong4": 11}
    assert len(res["configs"]) == 10 and res["comparisons"] == [] and res["pairs_note"] == "no SFT pairs"
    cfg = res["configs"]["qwen3-1.7b/Q8_0"]
    assert cfg["gap"]["n_clusters"] == 11 and cfg["gap"]["refusal_wrong_retrieval"] == 0.0  # the fake never refuses
    meta = data["metadata"]
    assert meta["job_family"] == "calib" and meta["scorer_version"] >= 2 and meta["measurement_kind"] == "desktop_proxy"
    md = out.with_suffix(".md").read_text(encoding="utf-8")
    assert "Refusal calibration" in md and "desktop proxy, not a phone measurement" in md
    assert not (tmp_path / "results" / "compression").exists()  # never the standard report location


def test_calib_report_needs_both_runs_and_an_out_path(tool, tmp_path, manifests):
    argv = ["calib-report", *common_args(tmp_path, manifests), "--out", str(tmp_path / "x")]
    with pytest.raises(SystemExit, match="complete GPU run"):
        tool.main(argv, make_env(tool, tmp_path, FakeWorld()))
    with pytest.raises(SystemExit):  # --out is required by the parser
        tool.main(["calib-report", *common_args(tmp_path, manifests)], make_env(tool, tmp_path, FakeWorld()))
    assert tc.DEVEXT_DIR == "data/eval/synthetic_retrieval_v1_devext"
