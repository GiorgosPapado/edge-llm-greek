"""Freeze rule v2 (compress/task_eval_freeze.py), CI-verdict suppression, stop types, report text and disclosures.

Pure: scores come from fake answers run through the real scorer; the CLI tests use the fake llama.cpp backend of
task_eval_cli_helpers. Greek, English and Greeklish answers appear in the quality cases. No GPU, model or network.
Run: python -m pytest tests/unit/test_task_eval_freeze.py
"""

import hashlib
import json
from pathlib import Path

import pytest
from task_eval_cli_helpers import (
    ENGLISH,
    GREEK,
    GREEKLISH,
    V1,
    FakeBackend,
    FakeWorld,
    common_args,
    cpu_dir,
    load_tool,
    make_env,
    make_manifests,
    run_dev,
)

from edge_llm.compress import llama_server as ls
from edge_llm.compress import task_eval as te
from edge_llm.compress import task_eval_freeze as fz
from edge_llm.compress import task_eval_render as render
from edge_llm.compress import task_eval_run as run
from edge_llm.compress.task_eval import ConfigKey
from edge_llm.rag.prompt import NOT_FOUND_SENTENCE

ROOT = Path(__file__).resolve().parents[2]
ECHO = "Αν τα αποσπάσματα δεν στηρίζουν την απάντηση, γράψε ακριβώς αυτή την πρόταση"


@pytest.fixture(scope="module")
def jobs():
    ev = te.load_eval_set(V1)
    return te.dev_jobs(ev, te.greeklish_query_fn(ev))


def _clusters(jobs, n):
    return sorted({j.cluster for j in jobs if j.answerable})[:n]


def _table(jobs, refuse=(), empty=(), echo=(), ooc_answer=NOT_FOUND_SENTENCE, ooc_wrong=0):
    """Scores of fake answers: key facts (valid), a refusal / empty / echo answer for the named clusters. The first
    `ooc_wrong` out-of-corpus topic groups get an answer instead of the refusal."""
    wrong = set(sorted({j.cluster for j in jobs if not j.answerable})[:ooc_wrong])
    answers = {}
    for j in jobs:
        if not j.answerable:
            answers[j.job_id] = GREEK if j.cluster in wrong else ooc_answer
        elif j.cluster in refuse:
            answers[j.job_id] = NOT_FOUND_SENTENCE
        elif j.cluster in empty:
            answers[j.job_id] = ""
        elif j.cluster in echo:
            answers[j.job_id] = " ".join(j.context) if j.context else ECHO
        else:
            answers[j.job_id] = "Σύμφωνα με την πηγή: " + " ".join(j.key_facts) + " [1]."
    return te.score_all(jobs, answers)


def _key(quant, imat="none", model="qwen3-0.6b"):
    return ConfigKey(model, quant, imat)


def _freeze(jobs, tables, **kw):
    return fz.freeze_configs(tables, jobs, n_boot=200, **kw)["qwen3-0.6b"]


# ------------------------------------------------------------ rule text and code agree


def test_rule_text_and_code_agree_and_the_sha_is_pinned():
    assert fz.FREEZE_RULE_VERSION == 2 and "AFTER the dev results" in fz.FREEZE_RULE
    for key in ("baseline_false_refusal_max", "empty_share_max_increase", "echo_share_max_increase",
                "ooc_correct_refusal_max_drop", "tolerance_min"):  # fmt: skip
        assert f"{fz.FREEZE_THRESHOLDS[key]:.2f}" in fz.FREEZE_RULE, key
    assert str(fz.FREEZE_THRESHOLDS["ci_min_clusters"]) in fz.FREEZE_RULE
    expected = hashlib.sha256((fz.FREEZE_RULE + "\n" + fz.thresholds_json()).encode("utf-8")).hexdigest()
    assert fz.FREEZE_RULE_SHA256 == expected
    assert json.loads(fz.thresholds_json()) == fz.FREEZE_THRESHOLDS and " " not in fz.thresholds_json()
    changed = {**fz.FREEZE_THRESHOLDS, "ooc_correct_refusal_max_drop": 0.2}  # a threshold edit changes the sha
    other = json.dumps(changed, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    assert hashlib.sha256((fz.FREEZE_RULE + "\n" + other).encode()).hexdigest() != fz.FREEZE_RULE_SHA256


# ------------------------------------------------------------ the rule on score tables


def test_picks_lowest_bit_passing_rung_and_b_is_the_imatrix_rung(jobs):
    tables = {
        _key("Q8_0"): _table(jobs),
        _key("Q4_K_M"): _table(jobs),
        _key("Q4_K_M", "greek"): _table(jobs),
        _key("Q3_K_M"): _table(jobs, empty=_clusters(jobs, 11)),  # every answerable answer empty: floor and empty fail
        _key("Q2_K"): _table(jobs, refuse=_clusters(jobs, 11)),
    }
    r = _freeze(jobs, tables)
    assert r["baseline"]["usable"] and r["rule_version"] == 2 and r["rule_sha256"] == fz.FREEZE_RULE_SHA256
    assert r["config_a"] == "qwen3-0.6b/Q4_K_M" and r["config_b"] == "qwen3-0.6b/Q4_K_M+imat-greek"
    rows = {x["config"].split("/")[1]: x for x in r["rows"]}
    assert not rows["Q3_K_M"]["checks"]["empty_share_within_tolerance"] and not rows["Q3_K_M"]["passes"]
    assert not rows["Q2_K"]["checks"]["false_refusal_valid_within_tolerance"]
    assert (
        r["tolerances"]["false_refusal_valid"]["value"] == 0.10
        and "no parity" in r["tolerances"]["key_fact_coverage"]["source"]
    )


def test_config_b_is_not_exempt_and_falls_back_to_q8(jobs):
    bad_b = _table(jobs, echo=_clusters(jobs, 11))
    r = _freeze(jobs, {_key("Q8_0"): _table(jobs), _key("Q4_K_M"): _table(jobs), _key("Q4_K_M", "greek"): bad_b})
    assert r["config_a"] == "qwen3-0.6b/Q4_K_M" and r["config_b"] == "qwen3-0.6b/Q8_0"
    row = next(x for x in r["rows"] if x["config"].endswith("+imat-greek"))
    assert not row["checks"]["echo_share_within_tolerance"]  # echo (copied passage / prompt echo) is caught
    only_q8 = _freeze(jobs, {_key("Q8_0"): _table(jobs), _key("Q4_K_M", "greek"): bad_b})
    assert only_q8["config_a"] == "qwen3-0.6b/Q8_0" and only_q8["config_b"] is None
    assert only_q8["config_b_status"].startswith("not frozen")


def test_imatrix_rung_as_a_gives_q8_as_b(jobs):
    tables = {
        _key("Q8_0"): _table(jobs),
        _key("Q4_K_M", "greek"): _table(jobs),
        _key("Q4_K_M"): _table(jobs, refuse=_clusters(jobs, 11)),
    }
    r = _freeze(jobs, tables)
    assert r["config_a"] == "qwen3-0.6b/Q4_K_M+imat-greek" and r["config_b"] == "qwen3-0.6b/Q8_0"


@pytest.mark.parametrize(
    ("answer", "why"),
    [
        (NOT_FOUND_SENTENCE, "false refusal"),
        ("", "valid answer"),
        (ENGLISH, "ladder floor"),
        (GREEKLISH, "ladder floor"),
    ],
)
def test_an_unusable_baseline_freezes_nothing_for_that_model(jobs, answer, why):
    base = te.score_all(jobs, {j.job_id: (answer if j.answerable else NOT_FOUND_SENTENCE) for j in jobs})
    r = _freeze(jobs, {_key("Q8_0"): base, _key("Q4_K_M"): _table(jobs)})
    assert r["config_a"] is None and r["config_b"] is None and r["rows"] == []
    assert "not frozen: unusable baseline" in r["config_a_status"] == r["config_b_status"] or why
    assert why in r["config_a_status"] and r["config_a_status"] == r["config_b_status"]
    assert not r["baseline"]["usable"]


def test_a_baseline_refusing_exactly_30_percent_is_still_usable(jobs):
    ok = _freeze(jobs, {_key("Q8_0"): _table(jobs, refuse=_clusters(jobs, 3))})  # 3 of 11 clusters = 0.27
    assert ok["baseline"]["usable"]
    bad = _freeze(jobs, {_key("Q8_0"): _table(jobs, refuse=_clusters(jobs, 4))})  # 0.36
    assert not bad["baseline"]["usable"] and "0.36" in bad["config_a_status"]


def test_ooc_correct_refusal_drop_is_checked_with_its_granularity(jobs):
    one = _freeze(jobs, {_key("Q8_0"): _table(jobs), _key("Q4_K_M"): _table(jobs)})
    two = _freeze(jobs, {_key("Q8_0"): _table(jobs), _key("Q4_K_M"): _table(jobs, ooc_wrong=1)})

    def c(r):
        row = next(x for x in r["rows"] if x["config"].endswith("Q4_K_M"))
        return row["checks"]["ooc_correct_refusal_not_lower"]

    assert c(one) is True and c(two) is False  # a topic group is 4 of 12 questions: 0.33 fails
    assert "0.083" in fz.FREEZE_RULE


def test_fewer_than_8_clusters_is_not_testable_and_never_frozen(jobs):
    few = set(_clusters(jobs, 5))
    sub = [j for j in jobs if not j.answerable or j.cluster in few]
    tables = {_key("Q8_0"): _table(sub), _key("Q4_K_M"): _table(sub)}
    r = fz.freeze_configs(tables, sub, n_boot=100)["qwen3-0.6b"]
    assert r["config_a"] is None and r["config_b"] is None  # a verdict from 5 clusters is never frozen
    row = r["rows"][-1]
    assert row["checks"]["ci_testable"] is False and row["checks"]["no_ci_deterioration"] is None
    assert row["ci"]["false_refusal_valid"]["n_clusters"] == 5 and "no_ci_deterioration" in row["checks"]
    assert not row["passes"]


def test_parity_delta_widens_the_tolerance_and_is_reported(jobs):
    rung = _table(jobs, refuse=_clusters(jobs, 2))  # 2 of 11 clusters refuse: FR valid +0.18
    tables = {_key("Q8_0"): _table(jobs), _key("Q4_K_M"): rung}
    plain = _freeze(jobs, tables)
    wide = _freeze(jobs, tables, parity={"qwen3-0.6b": {"false_refusal_valid": 0.25, "key_fact_coverage": 0.02}})
    pick = lambda r: next(x for x in r["rows"] if x["config"].endswith("Q4_K_M"))["checks"]  # noqa: E731
    assert pick(plain)["false_refusal_valid_within_tolerance"] is False
    assert pick(wide)["false_refusal_valid_within_tolerance"] is True
    assert wide["tolerances"]["false_refusal_valid"]["value"] == 0.25
    assert wide["tolerances"]["key_fact_coverage"]["value"] == 0.10  # a small parity delta never narrows tol


def test_parity_max_abs_takes_the_largest_delta_per_model_and_metric():
    rows = [
        {"model": "m", "metric_deltas_b_minus_a": {"false_refusal_valid": -0.2, "echo": None}},
        {"model": "m", "metric_deltas_b_minus_a": {"false_refusal_valid": 0.1, "echo": 0.0}},
    ]
    assert fz.parity_max_abs(rows) == {"m": {"false_refusal_valid": 0.2, "echo": 0.0}}


def test_missing_baseline_is_an_error_and_foreign_rows_never_compete(jobs):
    with pytest.raises(te.TaskEvalError, match="no Q8_0"):
        fz.freeze_configs({_key("Q4_K_M"): _table(jobs)}, jobs, n_boot=50)
    tables = {
        _key("Q8_0"): _table(jobs),
        ConfigKey("qwen3-0.6b", "Q4_K_M", "none", "app-upstream"): _table(jobs),
        _key("BF16"): _table(jobs),
    }
    assert _freeze(jobs, tables)["config_a"] == "qwen3-0.6b/Q8_0"


# ------------------------------------------------------------ verdict suppression and contrast counts


def test_verdicts_are_suppressed_below_8_clusters(jobs):
    base = _table(jobs)
    rung = _table(jobs, ooc_wrong=3)  # all three OOC topic groups answered instead of refused: a big difference
    c = te.contrasts_vs_baseline(
        rung, base, jobs, ("correct_refusal", "false_refusal"), ("ooc_top4", "answerable"), 100
    )
    ooc = c["ooc_top4"]["correct_refusal"]
    assert ooc["n_clusters"] == 3 and ooc["testable"] is False and ooc["excludes_zero"] is None
    assert ooc["verdict"].startswith("not testable") and ooc["mean_diff"] < 0
    assert render._ci(ooc) == "n/t"
    ans = c["answerable"]["false_refusal"]
    assert ans["testable"] is True and ans["n_clusters"] == 11 and render._ci(ans) != "n/t"


def test_contrast_counts_are_stated(jobs):
    rows = [
        {"contrasts_vs_q8_0": te.contrasts_vs_baseline(_table(jobs), _table(jobs), jobs, ("greek_ratio",), n_boot=50)}
    ]
    n = run.contrast_counts(rows)
    assert n["attempted"] == len(te.SLICES) and n["not_testable"] == 1 and n["corrected_for_multiplicity"] is False


# ------------------------------------------------------------ stop types and run metadata


def test_parse_completion_records_the_stop_type():
    assert ls.parse_completion({"content": "x", "stopped_limit": True}).stop_type == "limit"
    assert ls.parse_completion({"content": "x", "stop_type": "eos"}).stop_type == "eos"
    assert ls.parse_completion({"content": "x", "stopped_eos": True}).stop_type == "eos"
    assert ls.parse_completion({"content": "x", "stop_type": "word"}).stop_type == "other"
    assert ls.parse_completion({"content": "x"}).stop_type == "unknown"


class _LimitBackend(FakeBackend):
    """Every third answer stops at the limit; `unknown` mimics the llama-completion fallback."""

    stop = "eos"

    def generate(self, prompt):
        r = super().generate(prompt)
        hit = self.calls % 3 == 0
        return ls.GenerationResult(r.text, r.tokens_predicted, r.tokens_evaluated, hit, "limit" if hit else self.stop)


@pytest.mark.parametrize(
    ("stop", "share"), [("eos", 33 / 100), ("unknown", 1.0)]
)  # unknown: share = limit / answers with a known stop type
def test_run_rung_stores_stop_types_and_the_report_shows_the_limit_share(jobs, tmp_path, stop, share):
    ev = te.load_eval_set(V1)
    plan = te.plan_summary(ev, jobs)
    rung = run.Rung(ConfigKey("qwen3-0.6b", "Q8_0"), "q.gguf", Path("q.gguf"), "a" * 64, 1, "c", "b", "r", "v")
    cache = run.RunCache(tmp_path / "c.json")
    prov = {"code_version": "x", "binary_sha256": "b", "ggml_dll_sha256": {}, "machine": "m", "device": "d", "ngl": 99,
            "threads": 8, "build_dir": "b13024-cuda"}  # fmt: skip

    def opener():
        b = _LimitBackend(rung, lambda r: GREEK)
        b.stop = stop
        return b, b.metadata()

    entry = run.run_rung(
        rung, jobs, cache, "gpu:x|q", run.cache_key(rung, prov, plan, {"n_predict": 384}), prov, plan, opener
    )
    counts, got = run.stop_counts(entry, jobs)
    assert counts["limit"] == 33 and counts[stop] == 67 and entry["hit_limit"] == 33 and got == share
    assert entry["prompt_tokens"]["n"] == 100 and entry["prompt_tokens"]["sum"] > 0
    assert run.RunCache(tmp_path / "c.json").entries["gpu:x|q"]["stop_types"] == entry["stop_types"]


def test_unknown_stop_types_give_no_share_and_the_cache_key_carries_n_predict(jobs):
    assert run.stop_counts({"stop_types": {}}, jobs) == (dict(limit=0, eos=0, other=0, unknown=100), None)
    plan = {"prompt_set_sha256": "p", "split_id": "s", "data_snapshot_hash": "d"}
    rung = run.Rung(ConfigKey("m", "Q8_0"), "q.gguf", Path("q.gguf"), "a" * 64, 1, "c", "b", "r", "v")
    k = lambda n: run.cache_key(rung, {}, plan, {"n_predict": n})  # noqa: E731
    assert k(160) != k(384) and run.CACHE_VERSION == 2


def test_a_version_1_cache_is_read_as_empty(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"version": 1, "entries": {"gpu:x|q": {"key": "k", "answers": {}}}}), encoding="utf-8")
    assert run.RunCache(p).entries == {}


# ------------------------------------------------------------ the CLI report


@pytest.fixture(scope="module")
def tool():
    return load_tool()


def _report(tool, tmp_path, manifests, world=None):
    argv = ["report", *common_args(tmp_path, manifests), "--n-boot", "40"]
    assert tool.main(argv, make_env(tool, tmp_path, world or FakeWorld())) == 0
    base = tmp_path / "results" / "compression" / "task_eval_dev"
    return json.loads(base.with_suffix(".json").read_text(encoding="utf-8")), base.with_suffix(".md").read_text(
        encoding="utf-8"
    )


def test_report_has_quality_columns_disclosures_and_rule_v2(tool, tmp_path):
    manifests = make_manifests(tmp_path / "runs")
    assert run_dev(tool, tmp_path, FakeWorld(), manifests) == 0
    doc, md = _report(tool, tmp_path, manifests)
    res, meta = doc["results"], doc["metadata"]
    for col in ("FR valid-only", "key-fact (norm.)", "key-fact (lexical)", "hit n_predict limit", "strict refusal ans.",
                "empty", "disclaimer-only", "prompt-echo", "passage copy/list", "failed", "valid answers"):  # fmt: skip
        assert col in md, col
    n = res["retrieval"]["dev_prompts_with_test_passage_distractor"]
    assert n > 0 and f"{n} of {res['n_jobs']} dev prompts" in md
    for text in ("all 40 passages", "not a label leak", "one scratch script", "test_jobs()", "UNCORRECTED",
                 "TRUNCATION", "PARITY", "single run cannot rank rungs of the 0.6B model",
                 "WRITTEN AFTER THE DEV RESULTS"):  # fmt: skip
        assert text in md, text
    assert (
        "calibrated on Greek Wikipedia: in-distribution upper bound for perplexity; "
        "the task effect is unmeasured and noisy" in md
    )
    assert (
        res["n_predict"] == 384 and meta["n_predict"] == 384 and res["freeze_rule"]["sha256"] == fz.FREEZE_RULE_SHA256
    )
    assert res["freeze_rule"]["written_after_dev_results"] is True and "text" in res["freeze_rule"]
    assert res["contrast_counts"]["attempted"] > 0 and f"{res['contrast_counts']['attempted']} contrasts" in md
    assert all(e["rule_version"] == 2 and e["rule_sha256"] == fz.FREEZE_RULE_SHA256 for e in res["frozen_entries"])
    row = next(r for r in res["configs"] if r["config"] == "qwen3-0.6b/Q4_K_M")
    assert row["stop_counts"]["eos"] == 100 and row["hit_limit_share"] == 0.0 and row["flags"] == []
    assert meta["threads"] == 8 and isinstance(meta["build_provenance"]["primary"]["ggml_dll_sha256"], dict)
    assert meta["build_provenance"]["primary"]["ggml_dll_sha256"]["ggml-base.dll"] == "d" * 64
    assert "mean " in meta["prompt_length"] and "prompt tokens" in meta["prompt_length"]


def test_empty_rung_is_flagged_not_clean(tool, tmp_path):
    manifests = make_manifests(tmp_path / "runs")
    world = FakeWorld(lambda r: "" if r.key.quant == "Q2_K" else GREEK)
    assert run_dev(tool, tmp_path, world, manifests) == 0
    doc, md = _report(tool, tmp_path, manifests)
    row = next(r for r in doc["results"]["configs"] if r["config"] == "qwen3-0.6b/Q2_K")
    assert row["summary"]["all"]["empty"] == 1.0 and row["summary"]["answerable"]["false_refusal_valid"] is None
    assert any("EMPTY" in f for f in row["flags"]) and any("NO VALID ANSWERS" in f for f in row["flags"])
    assert "NO VALID ANSWERS" in md and "100/100 answers EMPTY" in md


def test_unusable_baseline_is_stated_in_the_report(tool, tmp_path):
    manifests = make_manifests(tmp_path / "runs")
    world = FakeWorld(lambda r: NOT_FOUND_SENTENCE if r.key.model == "qwen3-0.6b" else GREEK)
    assert run_dev(tool, tmp_path, world, manifests) == 0
    doc, md = _report(tool, tmp_path, manifests)
    f = doc["results"]["frozen"]
    assert f["qwen3-0.6b"]["config_a"] is None and f["qwen3-0.6b"]["config_a_status"].startswith(
        "not frozen: unusable baseline"
    )
    assert f["qwen3-1.7b"]["config_a"] == "qwen3-1.7b/Q2_K"
    assert [e["model"] for e in doc["results"]["frozen_entries"]] == ["qwen3-1.7b", "qwen3-1.7b"]
    assert "not frozen: unusable baseline" in md


def test_both_code_versions_are_listed_when_gpu_and_cpu_entries_differ(tool, tmp_path):
    manifests = make_manifests(tmp_path / "runs")
    assert run_dev(tool, tmp_path, FakeWorld(), manifests) == 0
    argv = ["parity", *common_args(tmp_path, manifests), "--llama-dir", cpu_dir(tmp_path), "--device", "cpu"]
    assert tool.main([*argv, "--n-boot", "40"], make_env(tool, tmp_path, FakeWorld(), code_version="def5678")) == 0
    doc, md = _report(tool, tmp_path, manifests)
    meta = doc["metadata"]
    assert meta["code_versions"] == {"primary": "abc1234", "parity": "def5678"}
    assert "abc1234" in meta["git_sha"] and "def5678" in meta["git_sha"]
    assert meta["threads_by_build"] == {"primary": 8, "parity": 8}
    assert doc["results"]["parity"][0]["model"] and "dFR valid" in md
