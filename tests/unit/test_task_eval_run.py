"""C4c supporting module (compress/task_eval_run.py): cache key, resume inside a rung, timeouts, upstream rows, LF.

Pure: fake backends and a fake clock; files only under tmp_path. Greek, English and Greeklish answers and questions.
Run: python -m pytest tests/unit/test_task_eval_run.py
"""

import hashlib
import json
from pathlib import Path

import pytest
from task_eval_cli_helpers import ENGLISH, GREEK, GREEKLISH, V1, FakeBackend

from edge_llm.compress import task_eval as te
from edge_llm.compress import task_eval_run as run
from edge_llm.compress.llama_server import ServerError


@pytest.fixture(scope="module")
def ev():
    return te.load_eval_set(V1)


@pytest.fixture(scope="module")
def jobs(ev):
    return te.dev_jobs(ev, te.greeklish_query_fn(ev))


@pytest.fixture(scope="module")
def plan(ev, jobs):
    return te.plan_summary(ev, jobs)


def _rung(name="qwen3-0.6b-Q4_K_M.gguf", sha="a" * 64):
    return run.Rung(te.ConfigKey("qwen3-0.6b", "Q4_K_M"), name, Path(name), sha, 10, "commit", "b13024", "repo", "rev")


PROV = {"code_version": "abc", "binary_sha256": "b" * 64, "machine": "m", "device": "d", "ngl": 99, "threads": None,
        "build_dir": "b13024-cuda"}  # fmt: skip
SETTINGS = {"device": "CUDA0", "ngl": 99, "threads": None, "ctx": 4096}


def _go(jobs, plan, cache, answer, fail_after=None, clock=None, timeout=1e9, save_every=20, rung=None):
    rung = rung or _rung()
    backends = []

    def opener():
        b = FakeBackend(rung, answer, fail_after)
        backends.append(b)
        return b, b.metadata()

    key = run.cache_key(rung, PROV, plan, SETTINGS)
    kw = {"clock": clock} if clock else {}
    entry = run.run_rung(rung, jobs, cache, "gpu:x|" + rung.name, key, PROV, plan, opener, save_every=save_every,
                         timeout_s=timeout, **kw)  # fmt: skip
    return entry, backends


@pytest.mark.parametrize("text", [GREEK, ENGLISH, GREEKLISH])
def test_run_rung_records_complete_entry_and_counts(jobs, plan, tmp_path, text):
    cache = run.RunCache(tmp_path / "c.json")
    entry, backends = _go(jobs, plan, cache, lambda r: text)
    assert entry["complete"] and len(entry["answers"]) == 100 and set(entry["answers"].values()) == {text}
    assert backends[0].closed and backends[0].calls == 100
    assert (
        entry["hit_limit"] == 0 and entry["tokens_predicted"] == 1200 and entry["backend"]["backend"] == "fake-server"
    )
    assert run.RunCache(tmp_path / "c.json").entries == cache.entries  # on disk, readable again
    assert not list(tmp_path.glob("*.tmp"))


def test_a_complete_entry_opens_no_backend(jobs, plan, tmp_path):
    cache = run.RunCache(tmp_path / "c.json")
    _go(jobs, plan, cache, lambda r: GREEK)
    _, backends = _go(jobs, plan, cache, lambda r: GREEK)
    assert backends == []


def test_partial_answers_are_saved_on_failure_and_resumed(jobs, plan, tmp_path):
    cache = run.RunCache(tmp_path / "c.json")
    with pytest.raises(ServerError):
        _go(jobs, plan, cache, lambda r: GREEK, fail_after=45, save_every=20)
    saved = run.RunCache(tmp_path / "c.json").entries["gpu:x|qwen3-0.6b-Q4_K_M.gguf"]
    assert not saved["complete"] and len(saved["answers"]) == 45  # the failing job added nothing
    entry, backends = _go(jobs, plan, run.RunCache(tmp_path / "c.json"), lambda r: ENGLISH)
    assert backends[0].calls == 55 and entry["complete"]
    assert sorted(set(entry["answers"].values())) == sorted({GREEK, ENGLISH})  # first 45 kept, the rest regenerated
    assert entry["tokens_predicted"] == 100 * 12


def test_the_wall_clock_cap_stops_a_rung_and_keeps_what_it_has(jobs, plan, tmp_path):
    ticks = iter(range(10_000))
    cache = run.RunCache(tmp_path / "c.json")
    with pytest.raises(run.TaskEvalRunError, match="wall-clock cap"):
        _go(jobs, plan, cache, lambda r: GREEK, clock=lambda: float(next(ticks)), timeout=5.5)
    saved = cache.entries["gpu:x|qwen3-0.6b-Q4_K_M.gguf"]
    assert not saved["complete"] and 0 < len(saved["answers"]) < 100


def test_cache_key_depends_on_every_provenance_and_prompt_input(plan):
    base = run.cache_key(_rung(), PROV, plan, SETTINGS)
    assert base == run.cache_key(_rung(), dict(PROV), plan, dict(SETTINGS))
    changed = [
        run.cache_key(_rung(sha="c" * 64), PROV, plan, SETTINGS),
        run.cache_key(_rung(), {**PROV, "code_version": "abc-dirty"}, plan, SETTINGS),
        run.cache_key(_rung(), {**PROV, "binary_sha256": "d" * 64}, plan, SETTINGS),
        run.cache_key(_rung(), {**PROV, "device": "other gpu"}, plan, SETTINGS),
        run.cache_key(_rung(), PROV, {**plan, "prompt_set_sha256": "e" * 64}, SETTINGS),
        run.cache_key(_rung(), PROV, {**plan, "data_snapshot_hash": "f" * 64}, SETTINGS),
        run.cache_key(_rung(), PROV, plan, {**SETTINGS, "ngl": 0}),
        run.cache_key(_rung(), PROV, plan, {**SETTINGS, "threads": 8}),
    ]
    assert len({base, *changed}) == 9


def test_a_stale_key_discards_the_entry(jobs, plan, tmp_path):
    cache = run.RunCache(tmp_path / "c.json")
    entry, _ = _go(jobs, plan, cache, lambda r: GREEK)
    assert cache.get("gpu:x|qwen3-0.6b-Q4_K_M.gguf", entry["key"]) is not None
    assert cache.get("gpu:x|qwen3-0.6b-Q4_K_M.gguf", "other") is None


@pytest.mark.parametrize(
    "content", ["", "not json", '{"version": 99, "entries": {}}', '{"version": 1, "entries": 3}', "[]"]
)
def test_an_unreadable_or_foreign_cache_is_empty(tmp_path, content):
    p = tmp_path / "c.json"
    p.write_text(content, encoding="utf-8")
    assert run.RunCache(p).entries == {}
    assert run.RunCache(tmp_path / "missing.json").entries == {}


def test_atomic_write_is_lf_utf8_and_leaves_no_temp_file(tmp_path):
    p = tmp_path / "sub" / "x.json"
    run.atomic_write_json(p, {"q": "Πόσο νερό; Poso nero?"})
    raw = p.read_bytes()
    assert b"\r" not in raw and "Πόσο" in raw.decode("utf-8") and not list(p.parent.glob("*.tmp"))


def test_backend_label_names_the_build_and_the_compute():
    assert run.backend_label(Path("runs/llama.cpp/b13024-cuda/bin"), 99) == "gpu:b13024-cuda"
    assert run.backend_label(Path("runs/llama.cpp/b13024-cpu/bin"), 0) == "cpu:b13024-cpu"


def test_load_scored_names_why_a_rung_is_missing(jobs, plan, tmp_path):
    cache = run.RunCache(tmp_path / "c.json")
    r, other = _rung(), _rung("qwen3-0.6b-Q8_0.gguf", "9" * 64)
    _go(jobs, plan, cache, lambda r: GREEK, rung=r)
    found, missing = run.load_scored(cache, [r, other], jobs, plan, "gpu:x")
    assert list(found) == [r.key] and missing == {other.key.label: "not run"}
    assert run.load_scored(cache, [_rung(sha="1" * 64)], jobs, plan, "gpu:x")[1] == {
        r.key.label: "artefact changed since the run"
    }
    assert run.load_scored(cache, [r], jobs, {**plan, "prompt_set_sha256": "0" * 64}, "gpu:x")[1]


def test_check_provenance_flags_mixed_entries():
    a = {"provenance": dict(PROV)}
    b = {"provenance": {**PROV, "code_version": "old"}}
    k1, k2 = te.ConfigKey("m", "Q8_0"), te.ConfigKey("m", "Q4_K_M")
    assert run.check_provenance({k1: a, k2: a})["mixed"] is False
    with pytest.raises(run.TaskEvalRunError, match="different code"):
        run.check_provenance({k1: a, k2: b})
    assert run.check_provenance({k1: a, k2: b}, allow_mixed=True)["mixed"] is True


def _pin(tmp_path, data: bytes, **kw):
    f = tmp_path / "Qwen3-0.6B-Q4_K_M.gguf"
    f.write_bytes(data)
    pin = {"model": "Qwen3-0.6B", "quant": "Q4_K_M", "repo": "r/x", "revision": "rev", "file": f.name,
           "sha256": hashlib.sha256(data).hexdigest(), "size": len(data), **kw}  # fmt: skip
    return pin


def test_upstream_rows_need_the_pinned_size_and_sha(tmp_path):
    pin = _pin(tmp_path, b"pinned bytes")
    four_b = {**pin, "model": "Qwen3-4B", "file": "Qwen3-4B-Q4_K_M.gguf"}
    rungs, why = run.rungs_from_app_models(
        [pin, four_b], tmp_path, lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    )
    assert [r.key.label for r in rungs] == ["qwen3-0.6b/Q4_K_M@app-upstream"] and why == []
    assert rungs[0].base_hf_repo == "r/x" and rungs[0].llamacpp_commit == ""
    bad, why = run.rungs_from_app_models([{**pin, "size": 3}], tmp_path, lambda p: "x")
    assert bad == [] and "differs from the app_models.yaml pin" in why[0]
    none, why = run.rungs_from_app_models([pin], None, lambda p: "x")
    assert none == [] and "--upstream-dir" in why[0]


def test_write_report_writes_lf_and_redacts_the_repo_root(tmp_path):
    meta = {k: "x" for k in ("device", "soc", "os", "runtime", "runtime_version", "model", "model_revision", "quant",
                             "ctx", "threads", "prompt_length", "run_count", "date", "git_sha")}  # fmt: skip
    meta["measurement_kind"] = "desktop_proxy"
    results = {"path": str(tmp_path / "runs" / "x"), "q": ["Πόσο νερό;", "Poso nero?", "How much water?"]}
    js, md = run.write_report(tmp_path / "r" / "out", results, meta, ["caveat"], "| table |\n", tmp_path)
    assert b"\r\n" not in js.read_bytes() and b"\r\n" not in md.read_bytes()
    assert str(tmp_path) not in js.read_text(encoding="utf-8") and "<repo>" in js.read_text(encoding="utf-8")
    assert md.read_text(encoding="utf-8").index("## Tables") < md.read_text(encoding="utf-8").index("## Results")
    assert json.loads(js.read_text(encoding="utf-8"))["results"]["q"][0] == "Πόσο νερό;"


def test_build_results_needs_scores_for_every_job(jobs):
    with pytest.raises(te.TaskEvalError, match="no answer"):
        te.score_all(jobs, {})
