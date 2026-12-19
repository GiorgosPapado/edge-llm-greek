"""A1 prompt arms through tools/task_eval.py (plan / run / report --prompt-arm) with a fake backend: cache names, keys,
the `--out` rule, the token-budget refusal and the owner-review gate. No GPU, model or network; files in tmp_path.

Run: python -m pytest tests/unit/test_task_eval_arms.py
"""

import json

import pytest
from task_eval_cli_helpers import (
    ROOT,
    FakeBackend,
    FakeWorld,
    common_args,
    cuda_dir,
    load_tool,
    make_env,
    make_manifests,
)

from edge_llm.compress import task_eval as te
from edge_llm.compress import task_eval_run as run
from edge_llm.rag.prompt import build_prompt
from edge_llm.train import prompt_variants as pv
from edge_llm.train import sft_data as sd

ONLY = ["--only", "qwen3-1.7b/Q8_0", "--only", "qwen3-1.7b/Q4_K_M+imat-greek"]
ARM_ARGS = ["--arm-data-root", str(ROOT)]


@pytest.fixture(scope="module")
def tool():
    return load_tool()


@pytest.fixture()
def manifests(tmp_path):
    return make_manifests(tmp_path / "runs")


def _env(tool, tmp_path, world, tokens=lambda s: s.split()):
    env = make_env(tool, tmp_path, world)
    env.tokenizer = lambda d: tokens
    return env


def _run(tool, tmp_path, world, manifests, arm, tag="a1", only=ONLY, tokens=lambda s: s.split()):
    argv = ["run", *common_args(tmp_path, manifests, tag), "--llama-dir", cuda_dir(tmp_path), "--device", "CUDA0",
            *only, *ARM_ARGS]  # fmt: skip
    if arm:
        argv += ["--prompt-arm", arm]
    return tool.main(argv, _env(tool, tmp_path, world, tokens))


def _cache(tmp_path, tag="a1"):
    return json.loads((tmp_path / "runs" / "task_eval" / tag / "results.json").read_text(encoding="utf-8"))["entries"]


@pytest.fixture()
def prompts(monkeypatch):
    seen: list[str] = []
    original = FakeBackend.generate

    def generate(self, prompt):
        seen.append(prompt)
        return original(self, prompt)

    monkeypatch.setattr(FakeBackend, "generate", generate)
    return seen


# ------------------------------------------------------------ plan


def test_plan_prints_every_arm_per_config_with_token_counts(tool, tmp_path, manifests):
    world = FakeWorld()
    argv = ["plan", *common_args(tmp_path, manifests), *ONLY, *ARM_ARGS, "--prompt-arm", "all"]
    assert tool.main(argv, _env(tool, tmp_path, world)) == 0
    text = world.text
    for arm in pv.ARM_IDS:
        assert f"arm {arm}:" in text
    assert text.count("prompt tokens mean") == 2 * len(pv.ARM_IDS)  # 5 arms x 2 configs
    assert "identical to the app prompts" in text and "SKIPPED" not in text
    assert "not yet owner-reviewed" in text  # p2-abs: the abstractive example is unreviewed
    assert not (tmp_path / "runs" / "task_eval").exists()  # a dry run writes nothing


def test_plan_p0_prompt_set_equals_the_app_prompt_set(tool, tmp_path, manifests):
    world = FakeWorld()
    argv = ["plan", *common_args(tmp_path, manifests), *ONLY, *ARM_ARGS, "--prompt-arm", "p0"]
    assert tool.main(argv, _env(tool, tmp_path, world)) == 0
    app_sha = next(x for x in world.lines if x.startswith("prompt_set_sha256")).split()[1]
    assert f"prompt_set_sha256 {app_sha}" in world.text.split("arm p0:")[1]


def test_plan_without_a_tokenizer_says_the_budget_was_not_checked(tool, tmp_path, manifests):
    world = FakeWorld()
    env = make_env(tool, tmp_path, world)
    env.tokenizer = lambda d: None
    argv = ["plan", *common_args(tmp_path, manifests), *ONLY, *ARM_ARGS, "--prompt-arm", "p2-ext"]
    assert tool.main(argv, env) == 0
    assert "SKIPPED: no tokenizer.json" in world.text and "NOT checked" in world.text


def test_plan_and_run_refuse_an_arm_over_the_context_budget(tool, tmp_path, manifests):
    huge = lambda s: [0] * 5000  # noqa: E731
    world = FakeWorld()
    argv = ["plan", *common_args(tmp_path, manifests), *ONLY, *ARM_ARGS, "--prompt-arm", "p1-ext"]
    assert tool.main(argv, _env(tool, tmp_path, world, huge)) == 2
    assert "REFUSED" in world.text and "exceeds the context" in world.text
    world = FakeWorld()
    assert _run(tool, tmp_path, world, manifests, "p1-ext", tokens=huge) == 2
    assert world.backends == [] and "REFUSED" in world.text


# ------------------------------------------------------------ run: names, keys, prompts


def test_an_arm_run_uses_its_own_entries_prompts_and_key(tool, tmp_path, manifests, prompts):
    world = FakeWorld()
    assert _run(tool, tmp_path, world, manifests, "p2-ext") == 0
    entries = _cache(tmp_path)
    assert len(entries) == 2 and all(n.endswith("|arm=p2-ext") for n in entries)
    assert all(e["complete"] and len(e["answers"]) == 100 for e in entries.values())
    assert any("prompt arm p2-ext" in x and "prompt tokens" in x for x in world.lines)
    assert len(prompts) == 200
    ev = te.load_eval_set(ROOT / "data/eval/synthetic_retrieval_v1")
    base = {j.prompt for j in te.dev_jobs(ev, te.greeklish_query_fn(ev))}
    assert not set(prompts) & base  # no arm prompt equals an app prompt
    assert all(p.count("<|im_start|>user") == 3 for p in prompts)


def test_p0_sends_exactly_the_app_prompts_but_has_its_own_entries(tool, tmp_path, manifests, prompts):
    assert _run(tool, tmp_path, FakeWorld(), manifests, "p0", only=ONLY[:2]) == 0
    ev = te.load_eval_set(ROOT / "data/eval/synthetic_retrieval_v1")
    assert sorted(prompts) == sorted(j.prompt for j in te.dev_jobs(ev, te.greeklish_query_fn(ev)))
    assert all(n.endswith("|arm=p0") for n in _cache(tmp_path))


def test_arms_and_the_app_prompt_coexist_in_one_cache_without_reuse(tool, tmp_path, manifests):
    assert _run(tool, tmp_path, FakeWorld(), manifests, None, only=ONLY[:2]) == 0  # the app prompt
    world = FakeWorld()
    assert _run(tool, tmp_path, world, manifests, "p1-ext", only=ONLY[:2]) == 0
    assert len(world.backends) == 1  # the app entry was not reused for the arm
    entries = _cache(tmp_path)
    assert sorted(n.endswith("|arm=p1-ext") for n in entries) == [False, True]
    assert len({e["key"] for e in entries.values()}) == 2
    again = FakeWorld()
    assert _run(tool, tmp_path, again, manifests, "p1-ext", only=ONLY[:2]) == 0
    assert again.backends == [] and "resume:" in again.text


def test_the_cache_key_and_names_are_unchanged_for_the_app_prompt(tmp_path):
    rung = run.Rung(te.ConfigKey("qwen3-1.7b", "Q8_0"), "m.gguf", tmp_path / "m.gguf", "a" * 64, 1, "c", "t", "r", "v")
    plan = {"prompt_set_sha256": "p" * 64, "split_id": "s", "data_snapshot_hash": "d" * 64}
    prov, settings = {"code_version": "x"}, {"ngl": 99}
    assert run.entry_name("gpu:b", rung) == "gpu:b|m.gguf" == run.entry_name("gpu:b", rung, "app")
    assert run.entry_name("gpu:b", rung, "p1-ext") == "gpu:b|m.gguf|arm=p1-ext"
    app = run.cache_key(rung, prov, plan, settings)
    arm = run.cache_key(rung, prov, {**plan, "prompt_arm": "p1-ext", "prompt_arm_sha256": "1" * 64}, settings)
    other = run.cache_key(rung, prov, {**plan, "prompt_arm": "p1-ext", "prompt_arm_sha256": "2" * 64}, settings)
    assert len({app, arm, other}) == 3
    assert app == run.cache_key(rung, prov, {**plan, "prompt_arm": "app"}, settings)  # explicit app = no arm


def test_run_refuses_an_unreviewed_abstractive_example(tool, tmp_path, manifests):
    world = FakeWorld()
    with pytest.raises(SystemExit, match="not reviewed"):
        _run(tool, tmp_path, world, manifests, "p2-abs")
    assert world.backends == []


def test_run_accepts_a_reviewed_abstractive_example(tool, tmp_path, manifests, prompts):
    root = tmp_path / "repo"
    (root / "data" / "train").mkdir(parents=True)
    rows = [{**r, "reviewed_by": "owner"} for r in pv.load_rows(ROOT)]
    (root / pv.FEWSHOT_FILE).write_bytes(pv.dump_rows(rows).encode("utf-8"))
    for rel in sorted(sd.ALLOWED_INPUTS):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes((ROOT / rel).read_bytes())
    argv = ["run", *common_args(tmp_path, manifests, "a1"), "--llama-dir", cuda_dir(tmp_path), "--device", "CUDA0",
            *ONLY[:2], "--arm-data-root", str(root), "--prompt-arm", "p2-abs"]  # fmt: skip
    assert tool.main(argv, _env(tool, tmp_path, FakeWorld())) == 0
    assert len(prompts) == 100 and all(pv.ABSTRACTIVE_LINE not in p for p in prompts)
    assert all(rows[0]["answer_abstractive"] in p for p in prompts)


# ------------------------------------------------------------ report: --out rule and labels


def _report(tool, tmp_path, manifests, arm, *extra):
    argv = ["report", *common_args(tmp_path, manifests, "a1"), "--n-boot", "40", *ARM_ARGS, *extra]
    if arm:
        argv += ["--prompt-arm", arm]
    return tool.main(argv, _env(tool, tmp_path, FakeWorld()))


def test_report_of_an_arm_requires_out_and_never_writes_results_compression(tool, tmp_path, manifests):
    assert _run(tool, tmp_path, FakeWorld(), manifests, "p1-ext") == 0
    with pytest.raises(SystemExit, match="--out is required"):
        _report(tool, tmp_path, manifests, "p1-ext")
    inside = tmp_path / "results" / "compression" / "x"
    with pytest.raises(SystemExit, match="inside results/compression"):
        _report(tool, tmp_path, manifests, "p1-ext", "--out", str(inside))
    assert not (tmp_path / "results").exists()


def test_report_of_an_arm_carries_the_arm_sha_prompt_set_and_labels(tool, tmp_path, manifests):
    assert _run(tool, tmp_path, FakeWorld(), manifests, "p2-ext") == 0
    out = tmp_path / "runs" / "a1_out" / "p2-ext"
    assert _report(tool, tmp_path, manifests, "p2-ext", "--out", str(out)) == 0
    doc = json.loads(out.with_name("p2-ext.json").read_text(encoding="utf-8"))
    meta, res = doc["metadata"], doc["results"]
    assert meta["prompt_arm"] == "p2-ext" and len(meta["prompt_arm_sha256"]) == 64
    assert res["prompt_arm"]["sha256"] == meta["prompt_arm_sha256"]
    assert (
        res["prompt_arm"]["prompt_set_sha256"] == res["prompt_set_sha256"] != res["prompt_arm"]["app_prompt_set_sha256"]
    )
    label = " ".join(str(v) for v in (meta["prompt_arm_label"], res["prompt_arm"]["label"]))
    assert "dev only, optimistic" in label and "INVENTED" in label and "desktop proxy, not a phone measurement" in label
    assert doc["label"] == "desktop proxy, not a phone measurement" and meta["measurement_kind"] == "desktop_proxy"
    assert len(res["configs"]) == 2 and res["missing"]


def test_the_app_prompt_report_still_defaults_to_results_compression(tool, tmp_path, manifests):
    argv = [
        "run",
        *common_args(tmp_path, manifests, "a1"),
        "--llama-dir",
        cuda_dir(tmp_path),
        "--device",
        "CUDA0",
        *ONLY,
    ]
    assert tool.main(argv, _env(tool, tmp_path, FakeWorld())) == 0
    assert _report(tool, tmp_path, manifests, None) == 0
    assert (tmp_path / "results" / "compression" / "task_eval_dev.json").is_file()


def test_an_arm_report_does_not_see_app_prompt_entries(tool, tmp_path, manifests):
    argv = [
        "run",
        *common_args(tmp_path, manifests, "a1"),
        "--llama-dir",
        cuda_dir(tmp_path),
        "--device",
        "CUDA0",
        *ONLY,
    ]
    assert tool.main(argv, _env(tool, tmp_path, FakeWorld())) == 0  # only the app prompt was run
    with pytest.raises(SystemExit, match="no complete, valid entry"):
        _report(tool, tmp_path, manifests, "p1-ext", "--out", str(tmp_path / "runs" / "o"))


def test_question_scripts_are_all_composed_in_arm_jobs():
    ev = te.load_eval_set(ROOT / "data/eval/synthetic_retrieval_v1")
    jobs = te.dev_jobs(ev, te.greeklish_query_fn(ev))
    assert {j.language for j in jobs} == {"el", "el_informal", "en", "greeklish"}
    j = next(j for j in jobs if j.language == "greeklish")
    assert pv.compose(pv.ARMS["p0"], j.question, j.context) == build_prompt(j.question, j.context) == j.prompt
