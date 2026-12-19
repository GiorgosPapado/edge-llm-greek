"""T1: the ledger-gated test side of tools/task_eval.py, against a TEMPORARY ledger and a fake backend.

Nothing here reads or writes the real runs/test_ledger.jsonl or the real data/eval ledger notes: `Env.root` is
tmp_path, so TestLedger(root=tmp_path) checks the registration note this file writes under tmp_path. The test
questions of the committed v1 set are only fed to a fake generator. No model, GPU or network.
Run: python -m pytest tests/unit/test_task_eval_test_side.py
"""

import hashlib
import json
import re
from pathlib import Path

import pytest
from task_eval_cli_helpers import (
    ENGLISH,
    GREEK,
    GREEKLISH,
    FakeWorld,
    common_args,
    cuda_dir,
    load_tool,
    make_env,
    make_manifests,
    run_dev,
    write_registration,
)

from edge_llm.compress import task_eval as te
from edge_llm.compress import task_eval_freeze as freeze
from edge_llm.compress import task_eval_run as run
from edge_llm.compress import task_eval_test_side as side
from edge_llm.compress.llama_server import ServerError
from edge_llm.eval.ledger import TestLedger

ROOT = Path(__file__).resolve().parents[2]
FROZEN = [
    "qwen3-0.6b/Q4_K_M", "qwen3-0.6b/Q4_K_M+imat-greek", "qwen3-1.7b/Q4_K_M", "qwen3-1.7b/Q4_K_M+imat-greek",
]  # fmt: skip


@pytest.fixture(scope="module")
def tool():
    return load_tool()


@pytest.fixture()
def setup(tool, tmp_path):
    """Dev run + dev report (the frozen configs) + a temporary ledger with one registration line and its note."""
    manifests = make_manifests(tmp_path / "runs")
    assert run_dev(tool, tmp_path, FakeWorld(), manifests) == 0
    argv = ["report", *common_args(tmp_path, manifests), "--n-boot", "40"]
    assert tool.main(argv, make_env(tool, tmp_path, FakeWorld())) == 0
    ledger_path = tmp_path / "runs" / "test_ledger.jsonl"
    write_registration(tmp_path, ledger_path)
    return manifests, ledger_path


def score_cmd(tool, tmp_path, manifests, world, *extra, code_version="abc1234"):
    argv = ["test", *common_args(tmp_path, manifests), "--llama-dir", cuda_dir(tmp_path), "--device", "CUDA0", *extra]
    return tool.main(argv, make_env(tool, tmp_path, world, code_version=code_version))


def _entries(ledger_path):
    return [json.loads(x) for x in ledger_path.read_text(encoding="utf-8").splitlines()]


def _own(ledger_path):
    return [e for e in _entries(ledger_path) if e["config"].get("kind") == side.TEST_KIND]


def _out(tmp_path, suffix):
    return tmp_path / "results" / "compression" / f"task_eval_test.{suffix}"


# ------------------------------------------------------------ happy path


def test_scores_each_frozen_config_once_through_the_ledger(tool, tmp_path, setup):
    manifests, ledger_path = setup
    world = FakeWorld()
    assert score_cmd(tool, tmp_path, manifests, world) == 0
    assert len(world.backends) == 4 and all(b.closed and b.calls == 40 for b in world.backends)  # 16*2 + 8 test jobs
    assert sorted(b.rung.key.label for b in world.backends) == FROZEN
    own = _own(ledger_path)
    assert [e["config"]["config"] for e in own] == FROZEN and len(_entries(ledger_path)) == 5
    for e in own:
        c = e["config"]
        assert c["code_commit"] == "abc1234" and c["split_id"] == te.SPLIT_ID and len(c["data_snapshot_hash"]) == 64
        assert len(c["prompt_hash"]) == 64 and len(c["artefact_sha256"]) == 64 and c["kind"] == side.TEST_KIND
        assert e["results"]["n_jobs"] == 40 and e["split_id"] == te.SPLIT_ID
    assert len({e["config"]["prompt_hash"] for e in own}) == 1
    answers = tmp_path / "runs" / "task_eval" / "t1" / "test_answers_qwen3-0.6b-Q4_K_M.gguf.json"
    assert len(json.loads(answers.read_text(encoding="utf-8"))["answers"]) == 40


def test_results_files_are_point_estimates_with_ledger_hash_use_count_and_label(tool, tmp_path, setup):
    manifests, ledger_path = setup
    assert score_cmd(tool, tmp_path, manifests, FakeWorld()) == 0
    raw = _out(tmp_path, "json").read_bytes()
    assert b"\r\n" not in raw and b"\r\n" not in _out(tmp_path, "md").read_bytes()
    doc = json.loads(raw.decode("utf-8"))
    res, meta = doc["results"], doc["metadata"]
    assert res["point_estimates_only"] is True and "gross-failure check only" in res["label"]
    assert res["test_use_count"] == {"task_eval_entries": 4, "task_eval_budget": 4, "ledger_entries_total": 5}
    lines = {
        hashlib.sha256(x.encode("utf-8")).hexdigest() for x in ledger_path.read_text(encoding="utf-8").splitlines()
    }
    assert len(res["configs"]) == 4 and all(r["ledger_line_sha256"] in lines for r in res["configs"])
    flat = json.dumps(res)
    for forbidden in ('"lower"', '"upper"', '"excludes_zero"', "contrasts", "mean_diff"):
        assert forbidden not in flat
    assert doc["label"] == "desktop proxy, not a phone measurement" and meta["measurement_kind"] == "desktop_proxy"
    assert meta["split_id"] == te.SPLIT_ID and "RTX 3060 12 GB desktop" in meta["device"]
    caveats = " ".join(doc["caveats"]).lower()
    assert "test side" in caveats and "6 clusters" in caveats and "no confidence interval" in caveats
    assert "Test-side use: 4 of 4" in _out(tmp_path, "md").read_text(encoding="utf-8")


@pytest.mark.parametrize(("text", "floor"), [(GREEK, True), (ENGLISH, False), (GREEKLISH, False)])
def test_floor_verdicts_follow_the_answer_script_and_are_recorded_not_gated(tool, tmp_path, setup, text, floor):
    manifests, ledger_path = setup
    assert score_cmd(tool, tmp_path, manifests, FakeWorld(lambda r: text)) == 0
    assert all(e["results"]["floor"]["passed"] is floor for e in _own(ledger_path))


# ------------------------------------------------------------ refusals


def _refused(tool, tmp_path, setup, world, *extra, code_version="abc1234", message):
    manifests, ledger_path = setup
    before = ledger_path.read_text(encoding="utf-8")
    assert score_cmd(tool, tmp_path, manifests, world, *extra, code_version=code_version) == 2
    assert "REFUSED" in world.text and message in world.text
    assert world.backends == [] and ledger_path.read_text(encoding="utf-8") == before  # nothing generated or logged
    assert not _out(tmp_path, "json").exists()


def test_refuses_a_dirty_tree(tool, tmp_path, setup):
    _refused(tool, tmp_path, setup, FakeWorld(), code_version="abc1234-dirty", message="clean, committed tree")
    _refused(tool, tmp_path, setup, FakeWorld(), code_version="unknown", message="clean, committed tree")


def test_refuses_a_missing_ledger(tool, tmp_path):
    manifests = make_manifests(tmp_path / "runs")
    assert run_dev(tool, tmp_path, FakeWorld(), manifests) == 0
    assert (
        tool.main(
            ["report", *common_args(tmp_path, manifests), "--n-boot", "40"], make_env(tool, tmp_path, FakeWorld())
        )
        == 0
    )
    world = FakeWorld()
    assert score_cmd(tool, tmp_path, manifests, world) == 2
    assert "REFUSED" in world.text and "test_ledger.jsonl is missing" in world.text and world.backends == []
    assert not (tmp_path / "runs" / "test_ledger.jsonl").exists()  # not created by the refusal


def test_refuses_a_discontinuous_ledger(tool, tmp_path, setup):
    _, ledger_path = setup
    ledger_path.write_text(ledger_path.read_text(encoding="utf-8").replace("registration", "other"), encoding="utf-8")
    _refused(tool, tmp_path, setup, FakeWorld(), message="lacks the line registered")


def test_refuses_an_empty_ledger_when_a_registration_note_exists(tool, tmp_path, setup):
    _, ledger_path = setup
    ledger_path.write_text("", encoding="utf-8")
    _refused(tool, tmp_path, setup, FakeWorld(), message="zero entries")


def test_refuses_an_unfrozen_config(tool, tmp_path, setup):
    _refused(tool, tmp_path, setup, FakeWorld(), "--configs", "qwen3-0.6b/Q8_0", message="not a frozen config")
    _refused(tool, tmp_path, setup, FakeWorld(), "--configs", "qwen3-0.6b/Q2_K", message="not a frozen config")


def test_refuses_without_a_dev_report_or_with_an_edited_one(tool, tmp_path, setup):
    dev = _out(tmp_path, "json").with_name("task_eval_dev.json")
    doc = json.loads(dev.read_text(encoding="utf-8"))
    doc["results"]["frozen_entries"][0]["label"] = "qwen3-0.6b/Q2_K"  # edited after the freeze
    dev.write_text(json.dumps(doc), encoding="utf-8")
    _refused(tool, tmp_path, setup, FakeWorld(), message="edited")
    dev.unlink()
    _refused(tool, tmp_path, setup, FakeWorld(), message="task_eval_dev.json")


def test_refuses_when_the_artefact_is_not_the_frozen_one(tool, tmp_path, setup):
    manifests, _ = setup
    man = json.loads(manifests[0].read_text(encoding="utf-8"))
    man["artefacts"][2]["sha256"] = "e" * 64  # Q4_K_M of qwen3-0.6b is not the artefact that was frozen
    manifests[0].write_text(json.dumps(man), encoding="utf-8")
    _refused(tool, tmp_path, setup, FakeWorld(), message="frozen SHA-256")


def test_device_and_llama_dir_are_required_to_score(tool, tmp_path, setup):
    manifests, ledger_path = setup
    world = FakeWorld()
    argv = ["test", *common_args(tmp_path, manifests)]
    assert tool.main(argv, make_env(tool, tmp_path, world)) == 2
    assert "--llama-dir and --device are required" in world.text and world.backends == []
    assert len(_entries(ledger_path)) == 1


def test_an_unknown_gpu_is_refused_before_anything_is_generated(tool, tmp_path, setup):
    manifests, ledger_path = setup
    argv = ["test", *common_args(tmp_path, manifests), "--llama-dir", cuda_dir(tmp_path), "--device", "CUDA2"]
    world = FakeWorld()
    with pytest.raises(SystemExit, match="does not exist"):
        tool.main(argv, make_env(tool, tmp_path, world))
    assert world.backends == [] and len(_entries(ledger_path)) == 1


# ------------------------------------------------------------ exactly once


def test_a_scored_config_is_never_scored_again_even_on_another_commit_or_device(tool, tmp_path, setup):
    manifests, ledger_path = setup
    assert score_cmd(tool, tmp_path, manifests, FakeWorld()) == 0
    before = ledger_path.read_text(encoding="utf-8")
    for code_version in ("abc1234", "def5678"):  # same commit: same config hash; new commit: a different hash
        world = FakeWorld()
        assert score_cmd(tool, tmp_path, manifests, world, code_version=code_version) == 2
        assert "already scored" in world.text and world.backends == []
    assert ledger_path.read_text(encoding="utf-8") == before


def test_skip_scored_scores_only_the_rest_and_the_budget_holds(tool, tmp_path, setup):
    manifests, ledger_path = setup
    first = FakeWorld()
    assert score_cmd(tool, tmp_path, manifests, first, "--configs", "qwen3-0.6b/Q4_K_M") == 0
    assert [b.rung.key.label for b in first.backends] == ["qwen3-0.6b/Q4_K_M"]
    refused = FakeWorld()
    assert score_cmd(tool, tmp_path, manifests, refused) == 2 and refused.backends == []  # nothing scored: one is spent
    rest = FakeWorld()
    assert score_cmd(tool, tmp_path, manifests, rest, "--skip-scored") == 0
    assert sorted(b.rung.key.label for b in rest.backends) == FROZEN[1:]
    assert len(_own(ledger_path)) == 4
    assert (
        json.loads(_out(tmp_path, "json").read_text(encoding="utf-8"))["results"]["test_use_count"]["task_eval_entries"]
        == 4
    )


def test_a_failed_generation_leaves_the_config_unspent(tool, tmp_path, setup):
    manifests, ledger_path = setup
    world = FakeWorld()
    world.fail_after = {"qwen3-0.6b-Q4_K_M.gguf": 10}
    with pytest.raises(ServerError):
        score_cmd(tool, tmp_path, manifests, world)
    assert all(b.closed for b in world.backends) and _own(ledger_path) == []
    assert score_cmd(tool, tmp_path, manifests, FakeWorld()) == 0 and len(_own(ledger_path)) == 4


def test_report_only_rewrites_the_files_from_the_ledger_without_a_backend(tool, tmp_path, setup):
    manifests, _ = setup
    assert score_cmd(tool, tmp_path, manifests, FakeWorld()) == 0
    first = _out(tmp_path, "json").read_text(encoding="utf-8")
    _out(tmp_path, "json").unlink()
    world = FakeWorld()
    argv = ["test", *common_args(tmp_path, manifests), "--report-only"]
    assert tool.main(argv, make_env(tool, tmp_path, world, code_version="abc1234-dirty")) == 0
    assert (
        world.backends == []
        and json.loads(_out(tmp_path, "json").read_text(encoding="utf-8"))["results"] == (json.loads(first)["results"])
    )


def test_report_only_still_needs_a_continuous_ledger(tool, tmp_path, setup):
    manifests, ledger_path = setup
    ledger_path.unlink()
    world = FakeWorld()
    assert tool.main(["test", *common_args(tmp_path, manifests), "--report-only"], make_env(tool, tmp_path, world)) == 2
    assert "missing" in world.text


# ------------------------------------------------------------ pure parts of the module


def test_budget_of_four_entries_is_enforced(tmp_path):
    root = tmp_path
    ledger_path = root / "runs" / "test_ledger.jsonl"
    ledger = TestLedger(ledger_path, root=root)
    ev = te.load_eval_set(ROOT / "data" / "eval" / "synthetic_retrieval_v1")
    rungs, configs = {}, {}
    for i in range(5):
        r = run.Rung(te.ConfigKey("m", "Q4_K_M", f"v{i}"), f"a{i}.gguf", Path("x"), f"{i}" * 64, 1, "c", "t", "r", "v")
        rungs[r.key.label] = r
        entry = {"model": "m", "label": r.key.label, "role": "A", "artefact_sha256": r.sha256}
        configs[r.key.label] = side.ledger_config(entry, r, ev, "p" * 64, "abc", "f" * 64, {})
    selected = [{"model": "m", "label": k, "role": "A", "artefact_sha256": rungs[k].sha256} for k in rungs]
    for k in list(rungs)[:4]:
        ledger.record(configs[k], {"n": 1})
    with pytest.raises(side.TestSideError, match="test budget"):
        side.plan_test_run(ledger, selected[4:], rungs, False, configs)
    with pytest.raises(side.TestSideError, match="already scored"):
        side.plan_test_run(ledger, selected[:1], rungs, False, configs)
    assert side.plan_test_run(ledger, selected[:1], rungs, True, configs) == []


def test_open_ledger_enforces_the_guard_with_root_and_never_creates_the_file(tmp_path):
    with pytest.raises(side.TestSideError, match="missing"):
        side.open_ledger(tmp_path / "runs" / "test_ledger.jsonl", tmp_path)
    assert not (tmp_path / "runs").exists()
    write_registration(tmp_path, tmp_path / "runs" / "test_ledger.jsonl")
    ledger = side.open_ledger(tmp_path / "runs" / "test_ledger.jsonl", tmp_path)
    assert ledger.root == tmp_path


def test_read_frozen_and_select_entries_reject_bad_input():
    rule = {"rule_version": freeze.FREEZE_RULE_VERSION, "rule_sha256": freeze.FREEZE_RULE_SHA256}
    entries = [{"model": "m", "role": "A", "label": "m/Q4_K_M", "artefact_sha256": "s", **rule}]
    block = {"version": freeze.FREEZE_RULE_VERSION, "sha256": freeze.FREEZE_RULE_SHA256}
    ok = {"frozen_entries": entries, "frozen_sha256": run.frozen_sha256(entries), "split_id": te.SPLIT_ID,
          "freeze_rule": block}  # fmt: skip
    assert side.read_frozen(ok) == entries
    assert side.select_entries(entries, ["m/Q4_K_M", "m/Q4_K_M"]) == entries
    for bad, message in (
        ({**ok, "frozen_sha256": "0" * 64}, "edited"),
        ({**ok, "frozen_entries": [], "frozen_sha256": ""}, "no frozen configs"),
        ({**ok, "split_id": "gate-cal-seed0-dev0.6"}, "split"),
    ):
        with pytest.raises(side.TestSideError, match=message):
            side.read_frozen(bad)
    with pytest.raises(side.TestSideError, match="not a frozen config"):
        side.select_entries(entries, ["m/Q8_0"])


def test_read_frozen_refuses_another_rule_version_or_sha():
    rule = {"rule_version": freeze.FREEZE_RULE_VERSION, "rule_sha256": freeze.FREEZE_RULE_SHA256}
    entries = [{"model": "m", "role": "A", "label": "m/Q4_K_M", "artefact_sha256": "s", **rule}]
    block = {"version": freeze.FREEZE_RULE_VERSION, "sha256": freeze.FREEZE_RULE_SHA256}

    def doc(es, b):
        return {"frozen_entries": es, "frozen_sha256": run.frozen_sha256(es), "split_id": te.SPLIT_ID,
                "freeze_rule": b}  # fmt: skip

    old = [{k: v for k, v in entries[0].items() if not k.startswith("rule_")}]  # a v1-schema entry
    other = [{**entries[0], "rule_sha256": "0" * 64}]
    for bad in (
        doc(entries, {"version": 1, "sha256": block["sha256"]}),  # rule v1 report
        doc(entries, {**block, "sha256": "0" * 64}),
        doc(entries, {}),  # no rule block at all
        doc(old, block),
        doc(other, block),
    ):
        with pytest.raises(side.TestSideError, match="rule"):
            side.read_frozen(bad)


def test_only_the_test_side_module_calls_test_jobs():
    for rel in ("src/edge_llm/compress/task_eval_run.py", "tools/task_eval.py"):
        assert not re.search(r"(?<!\w)test_jobs\(", (ROOT / rel).read_text(encoding="utf-8")), rel
    side_src = (ROOT / "src/edge_llm/compress/task_eval_test_side.py").read_text(encoding="utf-8")
    assert side_src.count("te.test_jobs(") == 1 and "TestLedger(path, root=root)" in side_src
