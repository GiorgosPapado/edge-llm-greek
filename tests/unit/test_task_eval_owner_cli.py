"""tools/task_eval.py --jobs owner (plan, run) with a fake llama.cpp backend (no GPU, model or private data).

The set is the INVENTED fixture `tests/fixtures/owner_set_tiny/`. `--arm-data-root` points the leak references and the
A1 few-shot rows at the repo; the run cache lives under tmp_path.
Run: python -m pytest tests/unit/test_task_eval_owner_cli.py
"""

import json

import pytest
from task_eval_cli_helpers import (
    ROOT,
    FakeWorld,
    cuda_dir,
    load_tool,
    make_env,
    make_manifests,
)

from edge_llm.compress import task_eval_run as run
from edge_llm.eval import owner_set as os_

FIXTURE = ROOT / "tests" / "fixtures" / "owner_set_tiny"


@pytest.fixture(scope="module")
def tool():
    return load_tool()


@pytest.fixture()
def manifests(tmp_path):
    return make_manifests(tmp_path / "runs")


def _args(tmp_path, manifests, *extra, tag="o1", owner_set=FIXTURE):
    out = ["--tag", tag, "--jobs", "owner", "--owner-set", str(owner_set), "--arm-data-root", str(ROOT)]
    for m in manifests:
        out += ["--manifest", str(m)]
    return [*out, *extra]


def _run(tool, tmp_path, world, manifests, *extra, tag="o1"):
    argv = ["run", *_args(tmp_path, manifests, "--llama-dir", cuda_dir(tmp_path), "--device", "CUDA0", *extra, tag=tag)]
    return tool.main(argv, make_env(tool, tmp_path, world))


def _cache(tmp_path, tag="o1"):
    path = tmp_path / "runs" / "task_eval" / f"{tag}-owner" / "results.json"
    return json.loads(path.read_text(encoding="utf-8"))["entries"]


def test_plan_owner_prints_counts_shas_estimate_and_writes_nothing(tool, tmp_path, manifests):
    world = FakeWorld()
    assert tool.main(["plan", *_args(tmp_path, manifests)], make_env(tool, tmp_path, world)) == 0
    text = world.text
    assert world.backends == [] and not (tmp_path / "runs" / "task_eval").exists()
    assert "jobs per config: 6" in text and "'rag': 4, 'general': 2" in text and "'gen_mc': {'greeklish': 1}" in text
    assert "general-v0 text sha256" in text and "per family" in text and "set reviewed" in text
    assert "GPU estimate (unmeasured)" in text and "desktop proxy, not a phone measurement" in text
    assert "configs: 10" in text and text.count("[pending]") == 10 and "runs/task_eval/o1-owner/" in text
    assert "prompt tokens" in text or "SKIPPED" in text  # token maxima through check_budget when a tokenizer exists


def test_plan_owner_arm_and_all_arms(tool, tmp_path, manifests):
    world = FakeWorld()
    assert (
        tool.main(["plan", *_args(tmp_path, manifests, "--prompt-arm", "p0-abs")], make_env(tool, tmp_path, world)) == 0
    )
    assert "arm p0-abs: jobs per config: 4" in world.text and "applies to: rag family" in world.text
    world = FakeWorld()
    assert tool.main(["plan", *_args(tmp_path, manifests, "--prompt-arm", "all")], make_env(tool, tmp_path, world)) == 0
    assert world.text.count("jobs per config:") == 5


def test_owner_set_is_required_and_verified(tool, tmp_path, manifests):
    world = FakeWorld()
    with pytest.raises(SystemExit, match="--owner-set"):
        tool.main(["plan", "--jobs", "owner", "--tag", "o1"], make_env(tool, tmp_path, world))
    empty = tmp_path / "nope"
    empty.mkdir()
    with pytest.raises(SystemExit, match="owner set refused"):
        tool.main(["plan", *_args(tmp_path, manifests, owner_set=empty)], make_env(tool, tmp_path, world))


def test_run_owner_has_its_own_cache_and_keys_differ_per_arm(tool, tmp_path, manifests):
    world = FakeWorld()
    assert _run(tool, tmp_path, world, manifests, "--only", "qwen3-1.7b/Q8_0") == 0
    assert not (tmp_path / "runs" / "task_eval" / "o1").exists()
    entries = _cache(tmp_path)
    ((name, entry),) = entries.items()
    assert name.startswith("gpu:b13024-cuda|") and "|arm=" not in name and entry["complete"] is True
    assert set(entry["answers"]) == {
        "os-a-001|ctx", "os-a-001-en|ctx", "os-b-001|ctx", "os-b-002|ctx", "os-c-001|gen", "os-c-002|gen"
    }  # fmt: skip
    assert len(entry["answers"]) == 6 and entry["split_id"] == "owner-set-v0"
    assert entry["data_snapshot_hash"] == os_.load_manifest(FIXTURE)["set_sha256"]
    assert _run(tool, tmp_path, world, manifests, "--only", "qwen3-1.7b/Q8_0", "--prompt-arm", "p0-abs") == 0
    entries = _cache(tmp_path)
    arm_name = f"{name}|arm=p0-abs"
    assert set(entries) == {name, arm_name}
    arm_entry = entries[arm_name]
    assert len(arm_entry["answers"]) == 4 and all(k.endswith("|ctx") for k in arm_entry["answers"])  # (c) not re-run
    assert arm_entry["key"] != entry["key"] and arm_entry["prompt_set_sha256"] != entry["prompt_set_sha256"]
    assert "resume" in _rerun_text(tool, tmp_path, manifests)


def _rerun_text(tool, tmp_path, manifests):
    world = FakeWorld()
    assert _run(tool, tmp_path, world, manifests, "--only", "qwen3-1.7b/Q8_0") == 0
    assert world.backends == []
    return world.text


def test_cache_key_differs_per_family_and_arm(tool, tmp_path, manifests):
    from edge_llm.compress import task_eval_owner as owner

    rung = run.rungs_from_manifest(
        __import__("edge_llm.compress.ladder", fromlist=["Manifest"]).Manifest.model_validate_json(
            manifests[0].read_text(encoding="utf-8")
        ),
        manifests[0].parent,
    )[0]
    oset = os_.load_set(FIXTURE, os_.load_references(ROOT))
    jobs = owner.owner_jobs(oset)
    plan = owner.owner_plan_summary(oset, jobs)
    arm_jobs, info = owner.arm_setup(jobs, "p0-abs", ROOT)
    arm_plan = owner.owner_plan_summary(oset, arm_jobs, "p0-abs", info["sha256"])
    prov, settings = {"code_version": "x"}, {"ctx": 4096}
    keys = {run.cache_key(rung, prov, p, settings) for p in (plan, arm_plan)}
    plain = {k: v for k, v in plan.items() if k not in ("job_family", "prompt_set_sha256_by_family")}
    keys.add(run.cache_key(rung, prov, plain, settings))  # the same plan without the family marker
    assert len(keys) == 3
    assert run.entry_name("gpu:b", rung) != run.entry_name("gpu:b", rung, "p0-abs")


def test_unreviewed_set_needs_the_flag(tool, tmp_path, manifests):
    import shutil

    src = tmp_path / "set"
    shutil.copytree(FIXTURE, src)
    (src / "review_status.json").unlink()
    world = FakeWorld()
    with pytest.raises(SystemExit, match="unreviewed"):
        tool.main(["plan", *_args(tmp_path, manifests, owner_set=src)], make_env(tool, tmp_path, world))
    assert tool.main(["plan", *_args(tmp_path, manifests, "--allow-unreviewed", owner_set=src)],
                     make_env(tool, tmp_path, world)) == 0  # fmt: skip
    assert "set UNREVIEWED" in world.text
