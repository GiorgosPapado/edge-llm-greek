"""C4c: tools/task_eval.py plan / run / parity / report with a fake llama.cpp backend (no GPU, model, network).

The eval set is the committed v1 data (read only); manifests, GGUF stand-ins, cache and results live under tmp_path.
Greek, English and Greeklish appear in the questions (per-script retrieval rows) and in the answer-script cases.
Run: python -m pytest tests/unit/test_task_eval_cli.py
"""

import json

import pytest
from task_eval_cli_helpers import (
    ENGLISH,
    GREEK,
    GREEKLISH,
    V1,
    FakeWorld,
    common_args,
    cpu_dir,
    cuda_dir,
    load_tool,
    make_env,
    make_manifests,
    run_dev,
)

from edge_llm.compress import task_eval as te


@pytest.fixture(scope="module")
def tool():
    return load_tool()


@pytest.fixture()
def manifests(tmp_path):
    return make_manifests(tmp_path / "runs")


def _report(tool, tmp_path, world, manifests, *extra):
    argv = ["report", *common_args(tmp_path, manifests), "--n-boot", "60", *extra]
    code = tool.main(argv, make_env(tool, tmp_path, world))
    base = tmp_path / "results" / "compression" / "task_eval_dev"
    return code, base.with_suffix(".json"), base.with_suffix(".md")


# ------------------------------------------------------------ plan (dry run)


def test_plan_prints_jobs_and_configs_without_opening_a_backend(tool, tmp_path, manifests):
    world = FakeWorld()
    assert tool.main(["plan", *common_args(tmp_path, manifests)], make_env(tool, tmp_path, world)) == 0
    assert world.backends == []
    text = world.text
    assert "jobs per config: 100" in text and te.SPLIT_ID in text and "configs: 10" in text
    for script in ("el", "el_informal", "en", "greeklish"):
        assert f"retrieval {script}" in text
    assert text.count("[pending]") == 10 and "[cached]" not in text
    assert "not included" in text  # upstream app rows need --upstream-dir
    assert not (tmp_path / "runs" / "task_eval").exists()  # a dry run writes nothing


def test_plan_counts_recorded_configs_after_a_run(tool, tmp_path, manifests):
    assert run_dev(tool, tmp_path, FakeWorld(), manifests) == 0
    world = FakeWorld()
    tool.main(["plan", *common_args(tmp_path, manifests)], make_env(tool, tmp_path, world))
    assert world.text.count("[cached]") == 10 and "[pending]" not in world.text


# ------------------------------------------------------------ run: devices, jobs, resume


def test_run_covers_every_rung_with_the_dev_jobs_only(tool, tmp_path, manifests, monkeypatch):
    monkeypatch.setattr(te, "test_jobs", lambda *a, **k: pytest.fail("the dev run called test_jobs"))
    world = FakeWorld()
    assert run_dev(tool, tmp_path, world, manifests) == 0
    assert len(world.backends) == 10 and all(b.closed for b in world.backends)
    assert all(b.calls == 100 for b in world.backends)
    assert {b.opened_with for b in world.backends} == {("b13024-cuda", "CUDA0", 99, 8)}
    cache = json.loads((tmp_path / "runs" / "task_eval" / "t1" / "results.json").read_text(encoding="utf-8"))
    assert len(cache["entries"]) == 10
    e = next(iter(cache["entries"].values()))
    assert e["complete"] and len(e["answers"]) == 100 and e["split_id"] == te.SPLIT_ID
    test_qids = {q.qid for q in te.load_eval_set(V1).questions if q.side == "test"}
    assert test_qids and not {k.split("|")[0] for k in e["answers"]} & test_qids


def test_run_is_resumable_per_config(tool, tmp_path, manifests):
    assert run_dev(tool, tmp_path, FakeWorld(), manifests) == 0
    again = FakeWorld()
    assert run_dev(tool, tmp_path, again, manifests) == 0
    assert again.backends == [] and again.text.count("resume:") == 10


def test_a_changed_binary_code_or_device_does_not_reuse_the_cache(tool, tmp_path, manifests):
    assert run_dev(tool, tmp_path, FakeWorld(), manifests) == 0
    for kwargs in ({"code_version": "abc1234-dirty"},):
        world = FakeWorld()
        argv = ["run", *common_args(tmp_path, manifests), "--llama-dir", cuda_dir(tmp_path), "--device", "CUDA0"]
        assert tool.main(argv, make_env(tool, tmp_path, world, **kwargs)) == 0
        assert len(world.backends) == 10  # nothing reused: the code version is part of the key
    other_bin = FakeWorld()
    env = make_env(tool, tmp_path, other_bin)
    env.binary_sha = lambda d: "c" * 64
    argv = ["run", *common_args(tmp_path, manifests), "--llama-dir", cuda_dir(tmp_path), "--device", "CUDA0"]
    assert tool.main(argv, env) == 0 and len(other_bin.backends) == 10


def test_a_failing_rung_is_reported_and_resumes_inside_the_config(tool, tmp_path, manifests):
    world = FakeWorld()
    world.fail_after = {"qwen3-0.6b-Q4_K_M.gguf": 37}
    assert run_dev(tool, tmp_path, world, manifests) == 1  # the other 9 rungs still ran
    assert "FAILED: qwen3-0.6b/Q4_K_M" in world.text and "failure:" in world.text
    assert all(b.closed for b in world.backends)
    healthy = FakeWorld()
    assert run_dev(tool, tmp_path, healthy, manifests) == 0
    assert [b.rung.name for b in healthy.backends] == ["qwen3-0.6b-Q4_K_M.gguf"]
    assert healthy.backends[0].calls == 100 - 37  # the 37 saved answers were kept


def test_only_filters_and_unknown_label_is_refused(tool, tmp_path, manifests):
    world = FakeWorld()
    argv = ["run", *common_args(tmp_path, manifests), "--llama-dir", cuda_dir(tmp_path), "--device", "CUDA0"]
    assert tool.main([*argv, "--only", "qwen3-1.7b/Q8_0"], make_env(tool, tmp_path, world)) == 0
    assert [b.rung.name for b in world.backends] == ["qwen3-1.7b-Q8_0.gguf"]
    with pytest.raises(SystemExit, match="unknown config"):
        tool.main([*argv, "--only", "qwen3-1.7b/Q9_9"], make_env(tool, tmp_path, FakeWorld()))


@pytest.mark.parametrize(
    ("extra", "env_kw", "message"),
    [
        (["--device", "CUDA3"], {}, "does not exist"),
        (["--device", "CUDA0"], {"gpus": ()}, "no GPU"),
        (["--device", "cuda0"], {}, "unsupported device"),
        (["--device", "cpu", "--ngl", "5"], {}, "unsupported device"),
    ],
)
def test_the_device_is_explicit_and_validated_before_any_load(tool, tmp_path, manifests, extra, env_kw, message):
    world = FakeWorld()
    argv = ["run", *common_args(tmp_path, manifests), "--llama-dir", cuda_dir(tmp_path), *extra]
    with pytest.raises(SystemExit, match=message):
        tool.main(argv, make_env(tool, tmp_path, world, **env_kw))
    assert world.backends == []


def test_device_is_required_and_work_dir_is_under_runs(tool, tmp_path, manifests):
    with pytest.raises(SystemExit):
        tool.main(
            ["run", *common_args(tmp_path, manifests), "--llama-dir", cuda_dir(tmp_path)], tool.Env(root=tmp_path)
        )
    argv = ["plan", *common_args(tmp_path, manifests)]
    argv[2] = "../../escape"  # the --tag value
    with pytest.raises(SystemExit, match="under runs/"):
        tool.main(argv, make_env(tool, tmp_path, FakeWorld()))


def test_a_manifest_artefact_missing_on_disk_is_an_error_unless_allowed(tool, tmp_path, manifests):
    (manifests[0].parent / "qwen3-0.6b-Q2_K.gguf").unlink()
    argv = ["run", *common_args(tmp_path, manifests), "--llama-dir", cuda_dir(tmp_path), "--device", "CUDA0"]
    with pytest.raises(SystemExit, match="not on disk"):
        tool.main(argv, make_env(tool, tmp_path, FakeWorld()))
    world = FakeWorld()
    assert tool.main([*argv, "--allow-partial"], make_env(tool, tmp_path, world)) == 0
    assert len(world.backends) == 9 and "listed but not on disk" in world.text


def test_a_file_that_differs_from_its_manifest_is_refused(tool, tmp_path, manifests):
    (manifests[0].parent / "qwen3-0.6b-Q8_0.gguf").write_bytes(b"x")
    world = FakeWorld()
    assert run_dev(tool, tmp_path, world, manifests) == 1
    assert "FAILED: qwen3-0.6b/Q8_0" in world.text and "differs from its manifest" in world.text
    assert "qwen3-0.6b-Q8_0.gguf" not in {b.rung.name for b in world.backends}


# ------------------------------------------------------------ report


def test_report_needs_a_run_first(tool, tmp_path, manifests):
    with pytest.raises(SystemExit, match="nothing to report"):
        _report(tool, tmp_path, FakeWorld(), manifests)


def test_report_files_metadata_labels_and_lf(tool, tmp_path, manifests):
    assert run_dev(tool, tmp_path, FakeWorld(), manifests) == 0
    code, js, md = _report(tool, tmp_path, FakeWorld(), manifests)
    assert code == 0
    assert b"\r\n" not in js.read_bytes() and b"\r\n" not in md.read_bytes()
    doc = json.loads(js.read_text(encoding="utf-8"))
    meta, res = doc["metadata"], doc["results"]
    for k in ("device", "soc", "os", "runtime", "runtime_version", "model", "model_revision", "quant", "ctx",
              "threads", "prompt_length", "run_count", "date", "git_sha", "measurement_kind"):  # fmt: skip
        assert meta[k] not in (None, "")
    assert meta["measurement_kind"] == "desktop_proxy" and doc["label"] == "desktop proxy, not a phone measurement"
    assert "RTX 3060 12 GB desktop" in meta["device"] and "b13024 commit 2ed8d09" in meta["runtime_version"]
    assert meta["split_id"] == te.SPLIT_ID and meta["data_snapshot_hash"] == res["data_snapshot_hash"]
    assert meta["git_sha"] == "abc1234" and len(meta["artefact_sha256"]) == 10
    assert "dev only, optimistic" in res["split_label"] and "INVENTED" in res["label"]
    caveats = " ".join(doc["caveats"])
    assert "LOW POWER" in caveats and "DESKTOP PROXY, NOT A PHONE MEASUREMENT" in caveats
    assert "single seed" in caveats.lower() and "in-distribution upper bound" in caveats
    text = md.read_text(encoding="utf-8")
    assert "[imatrix*]" in text and "## Tables" in text and "Retrieval by script" in text


def test_report_cluster_caveat_states_the_computed_count_not_a_constant(tool, tmp_path, manifests):
    assert run_dev(tool, tmp_path, FakeWorld(), manifests) == 0
    _, js, _ = _report(tool, tmp_path, FakeWorld(), manifests)
    doc = json.loads(js.read_text(encoding="utf-8"))
    ev = te.load_eval_set(V1)
    gold = {q.gold_id for q in ev.questions if q.side == "dev" and q.answerable}
    assert doc["results"]["answerable_clusters"] == len(gold)
    assert f"only {len(gold)} answerable dev clusters" in " ".join(doc["caveats"])


def test_report_configs_contrasts_floor_and_imatrix_rows(tool, tmp_path, manifests):
    assert run_dev(tool, tmp_path, FakeWorld(), manifests) == 0
    _, js, _ = _report(tool, tmp_path, FakeWorld(), manifests)
    res = json.loads(js.read_text(encoding="utf-8"))["results"]
    rows = {r["config"]: r for r in res["configs"]}
    assert len(rows) == 10 and res["missing"] == {}
    assert rows["qwen3-0.6b/Q8_0"]["contrasts_vs_q8_0"] is None
    q4 = rows["qwen3-0.6b/Q4_K_M"]
    assert set(q4["contrasts_vs_q8_0"]) == set(te.SLICES) and q4["floor"]["passed"]
    assert q4["contrasts_vs_q8_0"]["answerable"]["false_refusal"]["mean_diff"] == 0.0
    assert not rows["qwen3-1.7b/Q2_K"]["floor"]["passed"]  # English answers: below the Greek-script floor
    assert (
        rows["qwen3-0.6b/Q4_K_M+imat-greek"]["notes"]
        and "in-distribution upper bound" in (rows["qwen3-0.6b/Q4_K_M+imat-greek"]["notes"][0])
    )
    assert "BF16" in rows["qwen3-0.6b/BF16"]["notes"][0]


def test_report_retrieval_per_script_before_and_after_the_rewrite(tool, tmp_path, manifests):
    assert run_dev(tool, tmp_path, FakeWorld(), manifests) == 0
    _, js, md = _report(tool, tmp_path, FakeWorld(), manifests)
    res = json.loads(js.read_text(encoding="utf-8"))["results"]
    by = res["retrieval"]["by_script_before_after_rewrite"]
    assert set(by) == {"el", "el_informal", "en", "greeklish"}
    gl, en, el = by["greeklish"], by["en"], by["el"]
    assert gl["without_rewrite"]["gold_in_top4"] == 0 and gl["with_rewrite"]["gold_in_top4"] > 0
    assert gl["without_rewrite"]["empty_top4_contexts"] > gl["with_rewrite"]["empty_top4_contexts"]
    assert en["with_rewrite"] == en["without_rewrite"] and en["with_rewrite"]["empty_top4_contexts"] == en["n_top4"]
    assert el["queries_rewritten"] == 0 and gl["queries_rewritten"] > 0
    assert res["retrieval"]["empty_top4_contexts_after_rewrite"] >= en["n_top4"]
    assert "| greeklish |" in md.read_text(encoding="utf-8")


def test_frozen_configs_are_written_in_the_dev_report(tool, tmp_path, manifests):
    assert run_dev(tool, tmp_path, FakeWorld(), manifests) == 0
    _, js, _ = _report(tool, tmp_path, FakeWorld(), manifests)
    res = json.loads(js.read_text(encoding="utf-8"))["results"]
    for model in ("qwen3-0.6b", "qwen3-1.7b"):
        f = res["frozen"][model]
        assert f["config_a"] == f"{model}/Q4_K_M"  # Q2_K fails the floor; Q4_K_M is the lowest passing rung
        assert f["config_b"] == f"{model}/Q4_K_M+imat-greek"
        assert "contrasts" not in f["rows"][0] and f["rule_sha256"]
    assert [e["label"] for e in res["frozen_entries"]] == [
        "qwen3-0.6b/Q4_K_M", "qwen3-0.6b/Q4_K_M+imat-greek", "qwen3-1.7b/Q4_K_M", "qwen3-1.7b/Q4_K_M+imat-greek",
    ]  # fmt: skip
    assert all(len(e["artefact_sha256"]) == 64 for e in res["frozen_entries"]) and len(res["frozen_sha256"]) == 64


@pytest.mark.parametrize(("text", "passes"), [(GREEK, True), (ENGLISH, False), (GREEKLISH, False)])
def test_the_floor_follows_the_answer_script(tool, tmp_path, manifests, text, passes):
    assert run_dev(tool, tmp_path, FakeWorld(lambda r: text), manifests) == 0
    _, js, _ = _report(tool, tmp_path, FakeWorld(), manifests)
    rows = json.loads(js.read_text(encoding="utf-8"))["results"]["configs"]
    assert all(r["floor"]["passed"] is passes for r in rows)
    frozen = json.loads(js.read_text(encoding="utf-8"))["results"]["frozen"]
    assert (frozen["qwen3-0.6b"]["config_a"] is not None) is passes  # nothing passes the floor: nothing to freeze


def test_report_refuses_entries_of_mixed_provenance_unless_allowed(tool, tmp_path, manifests):
    assert run_dev(tool, tmp_path, FakeWorld(), manifests) == 0
    cache_path = tmp_path / "runs" / "task_eval" / "t1" / "results.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8"))
    name = next(n for n in cache["entries"] if n.endswith("qwen3-1.7b-Q8_0.gguf"))
    cache["entries"][name]["provenance"]["code_version"] = "old1111"
    cache_path.write_text(json.dumps(cache), encoding="utf-8")
    with pytest.raises(SystemExit, match="different code, binary or device"):
        _report(tool, tmp_path, FakeWorld(), manifests)
    code, js, _ = _report(tool, tmp_path, FakeWorld(), manifests, "--allow-mixed-provenance")
    meta = json.loads(js.read_text(encoding="utf-8"))["metadata"]
    assert code == 0 and meta["provenance_mixed"] is True and meta["git_sha"].startswith("mixed")


def test_a_changed_artefact_is_dropped_from_the_report(tool, tmp_path, manifests):
    assert run_dev(tool, tmp_path, FakeWorld(), manifests) == 0
    man = json.loads(manifests[0].read_text(encoding="utf-8"))
    man["artefacts"][1]["sha256"] = "e" * 64  # Q8_0 now has another hash than the run recorded
    manifests[0].write_text(json.dumps(man), encoding="utf-8")
    _, js, _ = _report(tool, tmp_path, FakeWorld(), manifests)
    res = json.loads(js.read_text(encoding="utf-8"))["results"]
    assert res["missing"] == {"qwen3-0.6b/Q8_0": "artefact changed since the run"}
    assert res["models_without_q8_0"] == ["qwen3-0.6b"] and len(res["configs"]) == 9


# ------------------------------------------------------------ parity (CPU build)


def test_parity_runs_q8_and_frozen_config_a_on_the_cpu_build_and_is_reported(tool, tmp_path, manifests):
    assert run_dev(tool, tmp_path, FakeWorld(), manifests) == 0
    world = FakeWorld()
    argv = ["parity", *common_args(tmp_path, manifests), "--llama-dir", cpu_dir(tmp_path), "--device", "cpu"]
    assert tool.main([*argv, "--n-boot", "40"], make_env(tool, tmp_path, world)) == 0
    names = sorted(b.rung.name for b in world.backends)
    assert names == ["qwen3-0.6b-Q4_K_M.gguf", "qwen3-0.6b-Q8_0.gguf", "qwen3-1.7b-Q4_K_M.gguf", "qwen3-1.7b-Q8_0.gguf"]
    assert {b.opened_with for b in world.backends} == {("b13024-cpu", "cpu", 0, 8)}
    _, js, md = _report(tool, tmp_path, FakeWorld(), manifests)
    res = json.loads(js.read_text(encoding="utf-8"))["results"]
    assert len(res["parity"]) == 4 and all(p["n"] == 100 and p["byte_identical_share"] == 1.0 for p in res["parity"])
    assert "CPU-build parity" in md.read_text(encoding="utf-8")
    meta = json.loads(js.read_text(encoding="utf-8"))["metadata"]
    assert meta["primary_backend"] == "gpu:b13024-cuda" and meta["parity_backend"] == "cpu:b13024-cpu"
    assert len(res["configs"]) == 10  # CPU entries never enter the main table


def test_parity_without_a_gpu_run_is_refused(tool, tmp_path, manifests):
    argv = ["parity", *common_args(tmp_path, manifests), "--llama-dir", cpu_dir(tmp_path), "--device", "cpu"]
    with pytest.raises(SystemExit, match="no GPU run"):
        tool.main(argv, make_env(tool, tmp_path, FakeWorld()))


def test_a_cpu_build_with_gpu_offload_is_refused(tool, tmp_path, manifests):
    argv = ["run", *common_args(tmp_path, manifests), "--llama-dir", cpu_dir(tmp_path), "--device", "CUDA0"]
    with pytest.raises(SystemExit, match="CPU build"):
        tool.main(argv, make_env(tool, tmp_path, FakeWorld()))


def test_upstream_app_rows_join_only_when_the_pinned_file_is_present(tool, tmp_path, manifests):
    import hashlib

    import yaml

    reg = yaml.safe_load((tool.ROOT / "data/registry/app_models.yaml").read_text(encoding="utf-8"))
    pin = next(m for m in reg["models"] if m["file"] == "Qwen3-0.6B-Q4_K_M.gguf")
    up = tmp_path / "upstream"
    up.mkdir()
    (up / pin["file"]).write_bytes(b"not the pinned bytes")
    world = FakeWorld()
    argv = ["plan", *common_args(tmp_path, manifests), "--upstream-dir", str(up)]
    assert tool.main(argv, make_env(tool, tmp_path, world)) == 0
    assert "differs from the app_models.yaml pin" in world.text and "Qwen3-1.7B-Q4_K_M.gguf: not found" in world.text
    assert "configs: 10" in world.text and "@app-upstream" not in world.text
    assert hashlib.sha256(b"not the pinned bytes").hexdigest() != pin["sha256"]
