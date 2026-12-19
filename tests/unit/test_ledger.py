"""Offline tests for the guarded test-split ledger."""

from __future__ import annotations

import json

import pytest

from edge_llm.eval.ledger import LedgerError, TestLedger, config_hash

CFG = {
    "model": "synthetic-model",
    "prompt": "Απάντησε στα ελληνικά",
    "retriever": "bm25",
    "k": 5,
    "code_commit": "abc123",
    "data_snapshot_hash": "d" * 8,
    "prompt_hash": "p" * 8,
    "split_id": "sample-seed0",
}


def test_hash_is_order_independent_and_sensitive():
    assert config_hash({"a": 1, "b": "Καλημέρα"}) == config_hash({"b": "Καλημέρα", "a": 1})
    assert config_hash(CFG) != config_hash({**CFG, "k": 3})


def test_record_once_then_refuse(tmp_path):
    led = TestLedger(tmp_path / "runs" / "ledger.jsonl")
    assert not led.is_spent(CFG)
    entry = led.record(CFG, {"coverage": 0.9})
    assert entry["config_hash"] == config_hash(CFG)
    assert led.is_spent(CFG)
    with pytest.raises(LedgerError, match="already evaluated"):
        led.record(CFG, {"coverage": 0.1})
    assert len(led.entries()) == 1  # refusal wrote nothing


def test_new_config_allowed_and_append_only(tmp_path):
    p = tmp_path / "l.jsonl"
    led = TestLedger(p)
    led.record(CFG, {"x": 1})
    first = p.read_text(encoding="utf-8")
    led.record({**CFG, "prompt": "Answer in English"}, {"x": 2})
    assert p.read_text(encoding="utf-8").startswith(first)
    assert [e["results"]["x"] for e in TestLedger(p).entries()] == [1, 2]


def test_greek_greeklish_configs_distinct_and_persisted(tmp_path):
    led = TestLedger(tmp_path / "l.jsonl")
    led.record({**CFG, "q": "σπορά"}, {})
    led.record({**CFG, "q": "spora"}, {})
    assert "σπορά" in (tmp_path / "l.jsonl").read_text(encoding="utf-8")  # not ASCII-escaped


def test_corrupt_line_raises(tmp_path):
    p = tmp_path / "l.jsonl"
    p.write_text(json.dumps({"config_hash": "x"}) + "\n{broken\n", encoding="utf-8")
    with pytest.raises(LedgerError, match="corrupt"):
        TestLedger(p).is_spent(CFG)


@pytest.mark.parametrize("key", ["code_commit", "data_snapshot_hash", "prompt_hash", "split_id"])
def test_unfrozen_config_refused(tmp_path, key):
    led = TestLedger(tmp_path / "l.jsonl")
    cfg = {k: v for k, v in CFG.items() if k != key}
    with pytest.raises(LedgerError, match="not frozen"):
        led.record(cfg, {})
    assert not (tmp_path / "l.jsonl").exists()


def test_split_id_is_part_of_hash(tmp_path):
    led = TestLedger(tmp_path / "l.jsonl")
    led.record(CFG, {})
    other = {**CFG, "split_id": "other-split"}
    led.record(other, {})  # same config on a different split is a new evaluation
    with pytest.raises(LedgerError, match="already evaluated"):
        led.record(other, {}, split_id="other-split")
    assert config_hash(CFG) != config_hash({**CFG, "split_id": "other-split"})


def test_split_id_argument_must_match_config(tmp_path):
    with pytest.raises(LedgerError, match="disagrees"):
        TestLedger(tmp_path / "l.jsonl").record(CFG, {}, split_id="x")


def test_non_serialisable_config_raises(tmp_path):
    with pytest.raises(TypeError):
        config_hash({"a": object()})
    with pytest.raises(TypeError):
        TestLedger(tmp_path / "l.jsonl").record({**CFG, "p": tmp_path}, {})


def test_leftover_lock_file_does_not_block(tmp_path):
    """A lock file left by a crashed process holds no OS lock, so the ledger still works (old: it blocked)."""
    p = tmp_path / "l.jsonl"
    (tmp_path / "l.jsonl.lock").write_text("pid 99999 crashed", encoding="utf-8")
    TestLedger(p).record(CFG, {"score": 1})
    assert p.exists(), "record() must write despite a leftover .lock file"


def test_lock_held_by_live_handle_times_out_and_writes_nothing(tmp_path, monkeypatch):
    """While another open handle holds the OS lock, record() waits, then refuses without writing."""
    import os

    import edge_llm.eval.ledger as m

    p = tmp_path / "l.jsonl"
    fd = os.open(tmp_path / "l.jsonl.lock", os.O_CREAT | os.O_RDWR)
    assert m._try_lock(fd), "test setup could not take the lock"
    try:
        monkeypatch.setattr(m, "LOCK_TIMEOUT_S", 0.1)
        with pytest.raises(LedgerError, match="lock"):
            TestLedger(p).record(CFG, {})
        assert not p.exists(), "nothing may be written while the lock is held elsewhere"
    finally:
        m._unlock(fd)
        os.close(fd)


def test_concurrent_records_only_one_wins(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    led = TestLedger(tmp_path / "l.jsonl")

    def go(_):
        try:
            led.record(CFG, {})
            return True
        except LedgerError:
            return False

    with ThreadPoolExecutor(8) as ex:
        wins = list(ex.map(go, range(8)))
    assert sum(wins) == 1
    assert len(led.entries()) == 1


def _note(root, name="synthetic_retrieval_v1"):
    d = root / "data" / "eval" / name
    d.mkdir(parents=True)
    (d / "LEDGER.json").write_text(json.dumps({"split_id": "σπορά-spora"}), encoding="utf-8")


def test_continuity_missing_ledger_with_note_refuses(tmp_path):
    from edge_llm.eval.ledger import require_ledger_continuity

    _note(tmp_path)
    with pytest.raises(LedgerError, match="missing but registration note"):
        require_ledger_continuity(tmp_path / "runs" / "test_ledger.jsonl", tmp_path)


def test_continuity_both_absent_is_fresh_start(tmp_path):
    from edge_llm.eval.ledger import require_ledger_continuity

    require_ledger_continuity(tmp_path / "runs" / "test_ledger.jsonl", tmp_path)


def test_continuity_both_present_is_normal(tmp_path):
    from edge_llm.eval.ledger import require_ledger_continuity

    led = TestLedger(tmp_path / "runs" / "test_ledger.jsonl")
    led.record(CFG, {"x": 1})  # registered first (no note yet), as on the original machine
    _note(tmp_path)
    require_ledger_continuity(led.path, tmp_path)
    assert led.is_spent(CFG)


# --- guard enforced inside TestLedger, hash check, text variety, tool wiring ---------------------------------------

import argparse  # noqa: E402
import ast  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
from pathlib import Path  # noqa: E402

from edge_llm.eval.ledger import require_ledger_continuity  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
NAMES = ["synthetic_retrieval_v1", "σύνολο_ελέγχου", "sunolo_elegxou", "eval set english"]  # el, greeklish, en


def _line_sha(led: TestLedger) -> str:
    return hashlib.sha256(led.path.read_text(encoding="utf-8").splitlines()[0].encode("utf-8")).hexdigest()


def _note_with_hash(root, name, sha):
    d = root / "data" / "eval" / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "LEDGER.json").write_text(json.dumps({"split_id": name, "ledger_line_sha256": sha}), encoding="utf-8")


@pytest.mark.parametrize("rootname", ["repo", "αποθετήριο", "apothetirio", "repo with spaces"])
def test_ledger_object_refuses_without_the_function(tmp_path, rootname):
    root = tmp_path / rootname
    _note(root)
    led = TestLedger(root / "runs" / "test_ledger.jsonl")  # root derived from the runs/ parent
    for call in (led.entries, lambda: led.is_spent(CFG), lambda: led.record(CFG, {})):
        with pytest.raises(LedgerError, match="missing but registration note"):
            call()
    assert not led.path.exists()  # a refused record must not create the file


def test_explicit_root_and_no_root_for_temp_paths(tmp_path):
    _note(tmp_path)
    with pytest.raises(LedgerError):
        TestLedger(tmp_path / "elsewhere.jsonl", root=tmp_path).entries()
    assert TestLedger(tmp_path / "elsewhere.jsonl").entries() == []  # not under runs/, no root: no check


def test_two_notes_greek_english_greeklish_names_listed(tmp_path):
    for n in NAMES:
        _note(tmp_path, n)
    with pytest.raises(LedgerError) as ei:
        require_ledger_continuity(tmp_path / "runs" / "test_ledger.jsonl", tmp_path)
    assert all(n in str(ei.value) for n in NAMES)


def test_eval_dir_without_notes_is_fresh_start(tmp_path):
    (tmp_path / "data" / "eval" / "synthetic_retrieval").mkdir(parents=True)
    (tmp_path / "data" / "eval" / "stray.jsonl").write_text("{}", encoding="utf-8")
    require_ledger_continuity(tmp_path / "runs" / "test_ledger.jsonl", tmp_path)
    assert TestLedger(tmp_path / "runs" / "test_ledger.jsonl").record(CFG, {})["split_id"] == CFG["split_id"]


@pytest.mark.parametrize("content", ["", "\n\n", "  \n"])
def test_empty_ledger_with_note_refused(tmp_path, content):
    _note(tmp_path)
    p = tmp_path / "runs" / "test_ledger.jsonl"
    p.parent.mkdir(parents=True)
    p.write_text(content, encoding="utf-8")
    with pytest.raises(LedgerError, match="zero entries"):
        require_ledger_continuity(p, tmp_path)
    with pytest.raises(LedgerError, match="zero entries"):
        TestLedger(p).record(CFG, {})


def test_empty_ledger_without_note_is_fine(tmp_path):
    p = tmp_path / "runs" / "test_ledger.jsonl"
    p.parent.mkdir(parents=True)
    p.write_text("", encoding="utf-8")
    require_ledger_continuity(p, tmp_path)


def test_hash_check_accepts_registered_line_and_rejects_replaced(tmp_path):
    led = TestLedger(tmp_path / "runs" / "test_ledger.jsonl")
    led.record({**CFG, "prompt": "Καλημέρα kalimera hello"}, {"x": 1})
    _note_with_hash(tmp_path, NAMES[0], _line_sha(led))
    _note_with_hash(tmp_path, NAMES[1], _line_sha(led))
    require_ledger_continuity(led.path, tmp_path)  # two notes, both satisfied
    other = TestLedger(tmp_path / "runs2" / "test_ledger.jsonl")
    other.record({**CFG, "split_id": "άλλο-allo-other"}, {})  # a different, non-empty ledger
    with pytest.raises(LedgerError, match="lacks the line registered"):
        require_ledger_continuity(other.path, tmp_path)


def test_unreadable_note_is_refused(tmp_path):
    d = tmp_path / "data" / "eval" / "x"
    d.mkdir(parents=True)
    (d / "LEDGER.json").write_text("{not json", encoding="utf-8")
    p = tmp_path / "runs" / "test_ledger.jsonl"
    p.parent.mkdir()
    p.write_text('{"a": 1}\n', encoding="utf-8")
    with pytest.raises(LedgerError, match="not JSON"):
        require_ledger_continuity(p, tmp_path)


def test_every_tool_ledger_goes_through_the_guard():
    """A tool that builds TestLedger without `root=` would rely on path conventions; require it explicit."""
    offenders = []
    for f in sorted((REPO / "tools").glob("*.py")):
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", "")) == "TestLedger":
                if not any(k.arg == "root" for k in node.keywords):
                    offenders.append(f"{f.name}:{node.lineno}")
    assert not offenders, f"TestLedger(...) without root= (continuity guard): {offenders}"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "tools" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_register_ledger_returns_1_on_refusal(tmp_path, monkeypatch, capsys):
    mod = _load("make_eval_set_v1")
    root = tmp_path / "ρίζα-riza"
    _note(root)
    monkeypatch.setattr(mod, "ROOT", root)
    monkeypatch.setattr(mod, "snapshot_hash", lambda: "h" * 8)
    monkeypatch.setattr("edge_llm.common.env.git_sha", lambda: "abc123")
    assert mod.register_ledger() == 1
    assert "ledger refused" in capsys.readouterr().out
    assert not (root / "runs" / "test_ledger.jsonl").exists()


def _gate_tool(monkeypatch, root):
    mod = _load("gate_calibration")
    monkeypatch.setattr(mod, "ROOT", root)
    monkeypatch.setattr(mod, "RUNS", root / "runs" / "gate_calibration")
    for b in mod.BACKENDS:
        (mod.RUNS / f"features_{b}.json").parent.mkdir(parents=True, exist_ok=True)
        (mod.RUNS / f"features_{b}.json").write_text("[]", encoding="utf-8")
    monkeypatch.setattr(mod, "load_records", lambda _p: [])
    monkeypatch.setattr(mod.gr, "split_records", lambda *a, **k: ([], []))
    monkeypatch.setattr(mod.gr, "add_s4", lambda *a, **k: None)
    monkeypatch.setattr(mod, "pre_test_report", lambda *a, **k: {"chosen_score": "S1"})
    monkeypatch.setattr(mod, "reference_report", lambda *a, **k: {})
    monkeypatch.setattr(mod, "near_domain_review", lambda *a, **k: [])
    monkeypatch.setattr(mod, "recommendation", lambda *a, **k: {})
    monkeypatch.setattr(mod, "ledger_config", lambda a: CFG)
    return mod


def _args(root, dev_only):
    return argparse.Namespace(reuse_features=True, dev_only=dev_only, n_boot=1, out_dir=root / "out")


def test_gate_calibration_orchestrate_returns_2_on_refusal(tmp_path, monkeypatch, capsys):
    root = tmp_path / "apothetirio-αποθετήριο"
    _note(root)
    mod = _gate_tool(monkeypatch, root)
    monkeypatch.setattr(mod, "evaluate_test_split", lambda *a, **k: pytest.fail("test split touched"))
    assert mod.orchestrate(_args(root, dev_only=False)) == 2
    assert "ledger refused" in capsys.readouterr().out


def test_gate_calibration_dev_only_not_refused(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    _note(root)  # note present, ledger absent: a test-side run would be refused
    mod = _gate_tool(monkeypatch, root)
    assert mod.orchestrate(_args(root, dev_only=True)) == 0
    assert (mod.RUNS / "dev_only.json").exists()
    assert not (root / "runs" / "test_ledger.jsonl").exists()
