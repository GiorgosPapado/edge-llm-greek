"""Phase C2 pure tests: ladder plan, manifest, llama.cpp command construction, timeouts, no data/private access.

Pure: no weights, no network, no llama.cpp binary, no GPU (the runner is a fake or a tiny python child process).
Greek, English and Greeklish appear as prompts and paths passed through the command builders unchanged.
Run: pytest tests/unit/test_compress_ladder.py
"""

import hashlib
import importlib.util
import subprocess
import sys
import time
from pathlib import Path

import psutil
import pytest
from pydantic import ValidationError

from edge_llm.bench.protocol import BackendError
from edge_llm.compress import ladder as L
from edge_llm.compress import llamacpp_tools as lt
from edge_llm.compress.registry import QUANT_ORDER, load_compression_registry

ROOT = Path(__file__).resolve().parents[2]
REG = load_compression_registry(ROOT / "data/registry/compression.yaml")
SHA = "a" * 64


def names(plan: L.LadderPlan) -> list[str]:
    """Output file names of a plan, in order."""
    return [a.filename for a in plan.artefacts]


def test_full_ladder_plan_is_bf16_then_every_quant():
    """qwen3-0.6b is a `full` ladder: BF16 reference first, then the registry's quants, no imatrix by default."""
    plan = L.plan_ladder(REG, "qwen3-0.6b")
    assert names(plan) == ["qwen3-0.6b-BF16.gguf"] + [f"qwen3-0.6b-{q}.gguf" for q in REG.ladders["full"].quants]
    assert plan.base.revision == "c1899de289a04d12100db370d81485cdf75e47ca"


@pytest.mark.parametrize(
    ("model", "expected"),
    [("qwen3-4b", 4), ("gemma-4-e2b-it", 4), ("qwen3-8b", 1), ("llama-krikri-8b-instruct", 1)],
)
def test_ladder_class_decides_quant_count(model, expected):
    """lite ladders have 4 quants, the reference ladder has only Q4_K_M."""
    assert len(L.plan_ladder(REG, model).artefacts) == expected + 1


def test_requested_quants_keep_ladder_order_and_reject_foreign_ones():
    """A subset is accepted in ladder order; a quant outside the ladder (Q2_K for a lite model) is refused."""
    assert names(L.plan_ladder(REG, "qwen3-0.6b", ["Q4_K_M", "Q8_0"]))[1:] == [
        "qwen3-0.6b-Q8_0.gguf",
        "qwen3-0.6b-Q4_K_M.gguf",
    ]
    with pytest.raises(L.LadderError, match="Q2_K"):
        L.plan_ladder(REG, "qwen3-4b", ["Q2_K"])


def test_unknown_model_is_refused():
    """An id that is not in the registry cannot be planned."""
    with pytest.raises(L.LadderError, match="unknown model"):
        L.plan_ladder(REG, "no-such-model")


def test_imatrix_variants_only_at_or_below_imatrix_from():
    """greek imatrix variants exist for Q4_K_M, Q3_K_M and Q2_K only (imatrix_from = Q4_K_M)."""
    plan = L.plan_ladder(REG, "qwen3-0.6b", imatrix_ids=["greek"])
    imat = {a.quant for a in plan.artefacts if a.imatrix_id == "greek"}
    assert imat == {q for q in REG.ladders["full"].quants if QUANT_ORDER.index(q) >= QUANT_ORDER.index("Q4_K_M")}
    assert "qwen3-0.6b-Q4_K_M-imat-greek.gguf" in names(plan)


def test_imatrix_refused_for_reference_ladder_and_unknown_id():
    """The reference ladder has no imatrix_from; an undefined or baseline-only variant id is refused."""
    with pytest.raises(L.LadderError, match="imatrix_from"):
        L.plan_ladder(REG, "qwen3-8b", imatrix_ids=["greek"])
    with pytest.raises(L.LadderError, match="unknown imatrix"):
        L.plan_ladder(REG, "qwen3-0.6b", imatrix_ids=["none"])


def test_sha256_file_and_shorten_cmd(tmp_path):
    """Known-answer SHA-256 of 'abc' and host paths replaced by labels (both slash styles)."""
    f = tmp_path / "x.bin"
    f.write_bytes(b"abc")
    assert L.sha256_file(f) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    cmd = [str(tmp_path / "bin" / "tool.exe"), str(tmp_path).replace("\\", "/") + "/m.gguf", "Q4_K_M"]
    short = L.shorten_cmd(cmd, {"out": tmp_path})
    assert short[0].startswith("<out>") and short[0].endswith("tool.exe")
    assert short[1:] == ["<out>/m.gguf", "Q4_K_M"]
    assert str(tmp_path) not in " ".join(short)


def record(**kw) -> L.ArtefactRecord:
    """A valid artefact record with overrides."""
    base = dict(name="m-Q8_0.gguf", quant="Q8_0", sha256=SHA, size_bytes=10, commands=[["llama-quantize", "a", "b"]])
    return L.ArtefactRecord(**{**base, **kw})


def manifest(*arts: L.ArtefactRecord, **kw) -> L.Manifest:
    """A manifest around `arts`."""
    base = dict(
        model_id="m", base_hf_repo="o/m", base_revision="c" * 40, licence_register_id="x", llamacpp_tag="b13024",
        llamacpp_commit="2ed8d0971", llamacpp_commit_source="s", convert_script_source="s", tool_builds={},
        created="2026-12-06T00:00:00+00:00", artefacts=list(arts),
        model_files=[L.FileHash(name="model.safetensors", sha256=SHA, size_bytes=5),
                     L.FileHash(name="config.json", sha256=SHA, size_bytes=1)],
        convert_script_sha256=SHA, revision_check="no metadata", llamacpp_source_check="SOURCE.txt note, not verified",
        tool_sha256={"llama-quantize": SHA}, converter_env={"python": "3.12", "sentencepiece_stub": False},
    )  # fmt: skip
    return L.Manifest(**{**base, **kw})


def test_manifest_complete_and_incomplete():
    """A complete manifest validates; missing hash, zero size or an imatrix row without hash/source is refused."""
    manifest(record()).validate_complete()
    for bad in (record(sha256="abc"), record(size_bytes=0), record(imatrix_id="greek")):
        with pytest.raises(ValueError):
            manifest(bad).validate_complete()
    manifest(record(imatrix_id="greek", imatrix_sha256=SHA, imatrix_source="corpus v1")).validate_complete()
    # provenance (new requirement): each of these is refused
    for bad_kw in (
        dict(model_files=[]),
        dict(convert_script_sha256=""),
        dict(revision_check=""),
        dict(tool_sha256={}),
        dict(converter_env={}),
        dict(llamacpp_source_check=""),
    ):
        with pytest.raises(ValueError):
            manifest(record(), **bad_kw).validate_complete()
    with pytest.raises(ValueError, match="command"):
        manifest(record(load_check="Hello")).validate_complete()  # load check without its command line


def test_manifest_forbids_unknown_fields_and_carries_label():
    """extra fields are rejected and the build-not-quality label is always present."""
    with pytest.raises(ValidationError):
        record(unexpected=1)
    assert "not a quality result" in manifest(record()).label


def test_command_construction_unicode_and_order(tmp_path):
    """Command lines are exact; Greek, English and Greeklish prompts pass through unchanged."""
    q = lt.quantize_cmd(Path("q"), Path("in.gguf"), Path("out.gguf"), "Q4_K_M", Path("i.gguf"), 4)
    assert q == ["q", "--imatrix", "i.gguf", "in.gguf", "out.gguf", "Q4_K_M", "4"]
    assert lt.quantize_cmd(Path("q"), Path("a"), Path("b"), "Q8_0") == ["q", "a", "b", "Q8_0"]
    c = lt.convert_cmd(Path("py"), Path("conv.py"), Path("m"), Path("o.gguf"))
    assert c == ["py", "conv.py", "m", "--outfile", "o.gguf", "--outtype", "bf16"]
    im = lt.imatrix_cmd(Path("im"), Path("m.gguf"), Path("t.txt"), Path("o.gguf"), ctx=512, ngl=0, chunks=10)
    assert im[-2:] == ["--chunks", "10"] and "-ngl" in im
    for prompt in ("Γεια σου, πώς είσαι;", "How are you?", "Geia sou, pos eisai?"):
        assert prompt in lt.load_check_cmd(Path("cli"), Path("m.gguf"), prompt)


def test_find_tool_only_in_explicit_dir(tmp_path):
    """A missing binary raises ToolError naming the directory; an existing one is found without PATH."""
    with pytest.raises(lt.ToolError, match="llama-quantize"):
        lt.find_tool(tmp_path, "llama-quantize")
    exe = tmp_path / ("llama-quantize.exe" if sys.platform == "win32" else "llama-quantize")
    exe.write_bytes(b"")
    exe.chmod(0o755)
    assert lt.find_tool(tmp_path, "llama-quantize").name.startswith("llama-quantize")
    with pytest.raises(lt.ToolError):
        lt.find_tool(tmp_path / "missing_dir", "llama-quantize")


def test_extract_warnings_dedups_and_caps():
    """Warning and error lines are kept once; info lines are dropped; the list is capped."""
    text = "INFO:x\nWARNING:hf-to-gguf:Unknown RoPE type: default\nWARNING:hf-to-gguf:Unknown RoPE type: default\n"
    assert lt.extract_warnings(text) == ["WARNING:hf-to-gguf:Unknown RoPE type: default"]
    assert len(lt.extract_warnings("\n".join(f"warning {i}" for i in range(100)))) == lt.MAX_WARNINGS


def test_run_tool_requires_positive_timeout_and_passes_it_on():
    """Every call carries a timeout: zero is refused and the given value reaches the runner."""
    seen = []

    def fake(cmd, timeout_s):
        seen.append(timeout_s)
        return "out", 7

    with pytest.raises(lt.ToolError):
        lt.run_tool(["x"], 0, fake)
    run = lt.run_tool(["x"], 12.5, fake)
    assert seen == [12.5] and run.peak_rss_bytes == 7
    assert min(lt.CONVERT_TIMEOUT_S, lt.IMATRIX_TIMEOUT_S, lt.QUANTIZE_TIMEOUT_S, lt.LOAD_CHECK_TIMEOUT_S) > 0


def test_logged_runner_large_stderr_failure_and_timeout(tmp_path):
    """A child writing 300 kB to stderr does not deadlock (the stock runner does); failure and timeout raise."""
    r = lt.LoggedRunner(tmp_path / "logs")
    big = [sys.executable, "-c", "import sys; sys.stderr.write('warning: x\\n' + 'y' * 300000); print('ok')"]
    run = lt.run_tool(big, 60, r)
    assert run.stdout.strip() == "ok" and run.warnings[0] == "warning: x"
    with pytest.raises(BackendError, match="exited 3"):
        r([sys.executable, "-c", "import sys; sys.exit(3)"], 60)
    with pytest.raises(BackendError, match="timeout"):
        r([sys.executable, "-c", "import time; time.sleep(30)"], 0.5)


def test_logged_runner_log_names_keep_dots_in_the_command_name(tmp_path, monkeypatch):
    """A command stem with dots (`llama-b1.2`) still gets `<n>-<stem>.out.log` / `.err.log` (no child is started)."""
    r = lt.LoggedRunner(tmp_path / "logs.0.6b")
    monkeypatch.setattr(r, "_wait", lambda cmd, timeout_s, fo, fe, env=None: 0)
    r(["llama-b1.2.exe"], 5.0)
    assert sorted(p.name for p in (tmp_path / "logs.0.6b").iterdir()) == [
        "01-llama-b1.2.err.log",
        "01-llama-b1.2.out.log",
    ]


def test_new_modules_never_touch_private_data():
    """No C2 module or tool mentions data/private."""
    files = [
        ROOT / "src/edge_llm/compress/ladder.py",
        ROOT / "src/edge_llm/compress/llamacpp_tools.py",
        ROOT / "tools/quant_ladder.py",
    ]
    for f in files:
        assert "data/private" not in f.read_text(encoding="utf-8"), f"{f.name} references data/private"


def _gone(pid: int, wait_s: float = 10.0) -> bool:
    """True when no process with `pid` exists (polls up to wait_s)."""
    end = time.monotonic() + wait_s
    while psutil.pid_exists(pid) and time.monotonic() < end:
        time.sleep(0.1)
    return not psutil.pid_exists(pid)


def _spy_popen(monkeypatch) -> list:
    created = []
    real = subprocess.Popen

    def spy(*a, **k):
        proc = real(*a, **k)
        created.append(proc)
        return proc

    monkeypatch.setattr(lt.subprocess, "Popen", spy)
    return created


def test_timed_out_child_and_grandchild_are_killed(tmp_path, monkeypatch):
    """On timeout the whole tree is gone: the child and the grandchild it spawned."""
    pidfile = tmp_path / "grandchild.pid"
    code = (
        "import subprocess, sys, time\n"
        "g = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"open({str(pidfile)!r}, 'w').write(str(g.pid))\n"
        "time.sleep(60)\n"
    )
    created = _spy_popen(monkeypatch)
    with pytest.raises(BackendError, match="timeout"):
        lt.LoggedRunner(tmp_path / "logs")([sys.executable, "-c", code], 5.0)
    assert created[0].poll() is not None, "child still running after timeout"
    assert pidfile.exists(), "grandchild was not started within the timeout (slow machine?)"
    assert _gone(int(pidfile.read_text())), "grandchild survived the timeout kill"


def test_keyboard_interrupt_kills_the_child(tmp_path, monkeypatch):
    """Any exception in the poll loop (KeyboardInterrupt included) still kills the child."""
    created = _spy_popen(monkeypatch)

    def interrupt(_s):
        raise KeyboardInterrupt

    monkeypatch.setattr(
        lt, "time", type("T", (), {"monotonic": staticmethod(time.monotonic), "sleep": staticmethod(interrupt)})
    )
    with pytest.raises(KeyboardInterrupt):
        lt.LoggedRunner(tmp_path / "logs")([sys.executable, "-c", "import time; time.sleep(60)"], 60)
    assert created[0].poll() is not None, "child survived KeyboardInterrupt"


def test_instantly_exiting_child_does_not_raise(tmp_path, monkeypatch):
    """A child that exits before psutil looks at it is a normal exit (NoSuchProcess is not an error)."""
    r = lt.LoggedRunner(tmp_path / "logs")
    for _ in range(5):
        assert r([sys.executable, "-c", "pass"], 60)[0] == ""

    def no_such(_pid):
        raise psutil.NoSuchProcess(_pid)

    monkeypatch.setattr(lt.psutil, "Process", no_such)
    assert r([sys.executable, "-c", "print('ok')"], 60)[0].strip() == "ok"


def test_find_tool_ignores_the_current_directory_and_path(tmp_path, monkeypatch):
    """A same-named file in the cwd (searched first by shutil.which on Windows) must not win."""
    name = "llama-quantize.exe" if sys.platform == "win32" else "llama-quantize"
    cwd, empty = tmp_path / "cwd", tmp_path / "empty"
    cwd.mkdir()
    empty.mkdir()
    (cwd / name).write_bytes(b"")
    (cwd / name).chmod(0o755)
    monkeypatch.chdir(cwd)
    monkeypatch.setenv("PATH", str(cwd))
    with pytest.raises(lt.ToolError):
        lt.find_tool(empty, "llama-quantize")
    (empty / name).write_bytes(b"")
    assert lt.find_tool(empty, "llama-quantize") == empty / name


def test_convert_runs_with_pythonutf8_and_plain_runners_still_work():
    """convert_to_gguf hands PYTHONUTF8=1 to the runner; run_tool without env keeps the (cmd, timeout) call."""
    seen = {}

    def fake(cmd, timeout_s, env=None):
        seen["env"] = env
        return "", 1

    lt.convert_to_gguf(Path("py"), Path("c.py"), Path("m"), Path("o.gguf"), fake)
    assert seen["env"]["PYTHONUTF8"] == "1" and "PATH" in seen["env"] or sys.platform == "win32"
    assert seen["env"]["PYTHONUTF8"] == "1"
    assert lt.run_tool(["x"], 1, lambda c, t: ("o", 1)).stdout == "o"


def _quant_tool():
    spec = importlib.util.spec_from_file_location("quant_ladder_under_test", ROOT / "tools" / "quant_ladder.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_preflight_both_branches_with_a_stubbed_runner():
    """Import failure and timeout stop the build with an actionable message; success is silent."""
    ql = _quant_tool()
    seen = []

    def ok(cmd, timeout):
        seen.append((cmd, timeout))
        return 0, "", ""

    ql.preflight("py", ok)
    assert seen[0][0] == ["py", "-I", "-c", "import torch, transformers, sentencepiece"] and seen[0][1] == 120.0
    with pytest.raises(SystemExit, match="sentencepiece"):
        ql.preflight("py", lambda c, t: (1, "", "Traceback\nModuleNotFoundError: No module named 'sentencepiece'"))
    with pytest.raises(SystemExit, match="120"):
        ql.preflight("py", lambda c, t: (_ for _ in ()).throw(subprocess.TimeoutExpired(c, t)))


def test_detect_script_greek_english_greeklish_chinese():
    """Descriptive script label of a load-check output (never a gate)."""
    assert L.detect_script("Η Ελλάδα είναι χώρα") == "greek"
    assert L.detect_script("Greece is a country") == "latin"
    assert L.detect_script("I Ellada einai chora") == "latin"  # Greeklish is Latin script
    assert L.detect_script("了吗？我需要你帮我写一个") == "cjk"
    assert L.detect_script("Answer Απάντηση") == "mixed"
    assert L.detect_script("123 ...") == "none"


def test_merge_manifests_by_artefact_name_and_refuses_other_model():
    """A rebuilt artefact replaces its record, others are kept; another model/revision/commit is refused."""
    old = manifest(record(name="a.gguf"), record(name="b.gguf", size_bytes=1))
    new = manifest(record(name="b.gguf", size_bytes=2))
    merged = L.merge_manifests(old, new)
    assert [(a.name, a.size_bytes) for a in merged.artefacts] == [("a.gguf", 10), ("b.gguf", 2)]
    assert L.merge_manifests(None, new) is new
    for kw in (dict(model_id="other"), dict(base_revision="d" * 40), dict(llamacpp_commit="x")):
        with pytest.raises(ValueError, match="refusing"):
            L.merge_manifests(old, manifest(record(), **kw))


def _snapshot(tmp_path, commit: str, etag_ok: bool = True) -> Path:
    d = tmp_path / "snap"
    meta = d / ".cache" / "huggingface" / "download"
    meta.mkdir(parents=True)
    for name, body in (("model.safetensors", b"weights"), ("config.json", b"{}"), ("tokenizer.json", b"{}")):
        (d / name).write_bytes(body)
        etag = hashlib.sha256(body).hexdigest() if (etag_ok or name != "model.safetensors") else "f" * 64
        (meta / f"{name}.metadata").write_bytes(f"{commit}\r\n{etag}\r\n1.0\r\n".encode())
    return d


def test_model_provenance_hashes_files_and_checks_the_revision(tmp_path):
    """Matching commit: verified. Another commit or a changed LFS file: refused. No metadata: hashed, not verified."""
    rev = "c" * 40
    prov = L.collect_model_provenance(_snapshot(tmp_path, rev), rev)
    assert prov.revision_verified and {f.name for f in prov.files} == {
        "model.safetensors",
        "config.json",
        "tokenizer.json",
    }
    assert next(f for f in prov.files if f.name == "config.json").sha256 == hashlib.sha256(b"{}").hexdigest()
    with pytest.raises(L.LadderError, match="differs from the registry"):
        L.collect_model_provenance(tmp_path / "snap", "d" * 40)
    bad = tmp_path / "bad"
    bad.mkdir()
    bad_snap = _snapshot(bad, rev, etag_ok=False)
    with pytest.raises(L.LadderError, match="etag"):
        L.collect_model_provenance(bad_snap, rev)
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "model.safetensors").write_bytes(b"w")
    (plain / "config.json").write_bytes(b"{}")
    unverified = L.collect_model_provenance(plain, rev)
    assert unverified.revision_verified is False and "not verifiable" in unverified.revision_check
    with pytest.raises(L.LadderError):
        L.collect_model_provenance(tmp_path / "empty_nowhere", rev)


def test_source_archive_verification(tmp_path):
    """Verified only when the archive hash equals the note AND the script equals its archive member."""
    import zipfile

    script = tmp_path / "convert_hf_to_gguf.py"
    script.write_bytes(b"print(1)")
    arc = tmp_path / "src.zip"
    with zipfile.ZipFile(arc, "w") as z:
        z.writestr("llama.cpp-b1/convert_hf_to_gguf.py", b"print(1)")
    sha = L.sha256_file(arc)
    got, text = L.verify_source_archive(arc, sha, "llama.cpp-b1/convert_hf_to_gguf.py", script)
    assert got == sha and text.startswith("verified")
    assert "not verified" in L.verify_source_archive(arc, "0" * 64, "llama.cpp-b1/convert_hf_to_gguf.py", script)[1]
    script.write_bytes(b"print(2)")
    assert "not verified" in L.verify_source_archive(arc, sha, "llama.cpp-b1/convert_hf_to_gguf.py", script)[1]
    assert "not verified" in L.verify_source_archive(tmp_path / "none.zip", sha, "m", script)[1]


def test_imatrix_and_quantize_with_imatrix_use_the_runner(tmp_path):
    """make_imatrix and quantize(imatrix=...) build exact commands (Greek, English, Greeklish). Not in the driver."""
    exe_suffix = ".exe" if sys.platform == "win32" else ""
    for n in ("llama-imatrix", "llama-quantize", "llama-completion"):
        (tmp_path / f"{n}{exe_suffix}").write_bytes(b"")
    calls = []

    def fake(cmd, timeout_s):
        calls.append((cmd, timeout_s))
        return "", 1

    for text in ("κείμενο.txt", "calibration.txt", "keimeno.txt"):
        lt.make_imatrix(tmp_path, Path("m.gguf"), Path(text), Path("o.imat"), fake, chunks=5)
        assert calls[-1][0][calls[-1][0].index("-f") + 1] == text and calls[-1][0][-2:] == ["--chunks", "5"]
        assert calls[-1][1] == lt.IMATRIX_TIMEOUT_S
    lt.quantize(tmp_path, Path("a.gguf"), Path("b.gguf"), "Q4_K_M", fake, imatrix=Path("o.imat"))
    cmd = calls[-1][0]
    assert cmd[1:3] == ["--imatrix", "o.imat"] and cmd[-3:] == ["a.gguf", "b.gguf", "Q4_K_M"][-3:]
    for prompt in ("Γεια σου", "Hello there", "Geia sou"):
        lt.load_check(tmp_path, Path("m.gguf"), fake, prompt=prompt)
        assert prompt in calls[-1][0] and "-no-cnv" in calls[-1][0]


def _fake_llama_dir(tmp_path):
    exe_suffix = ".exe" if sys.platform == "win32" else ""
    d = tmp_path / "bin"
    d.mkdir()
    for n in ("llama-imatrix", "llama-quantize", "llama-completion"):
        (d / f"{n}{exe_suffix}").write_bytes(b"")
    return d


class _WritingRunner:
    """Fake runner: records commands and creates the output file named by -o / the second-last quantize argument."""

    last_stderr = ""

    def __init__(self):
        self.cmds = []

    def __call__(self, cmd, timeout_s, env=None):
        assert timeout_s > 0
        self.cmds.append(cmd)
        name = Path(cmd[0]).stem
        target = cmd[cmd.index("-o") + 1] if name == "llama-imatrix" else cmd[-2] if name == "llama-quantize" else None
        if name == "python" or cmd[0].endswith("python"):
            target = cmd[cmd.index("--outfile") + 1]
        if target:
            Path(target).write_bytes(name.encode())
        return "", 1


def test_driver_wires_imatrix_only_below_imatrix_from(tmp_path, monkeypatch):
    """build_artefacts runs llama-imatrix once on the BF16 GGUF, quantises variants with --imatrix, fills the manifest
    fields, refuses a calibration text whose hash is not the committed one, and reuses artefacts already built."""
    import argparse
    import json

    qt = _quant_tool()
    runner = _WritingRunner()
    monkeypatch.setattr(lt, "LoggedRunner", lambda log_dir: runner)
    llama = _fake_llama_dir(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    text = tmp_path / "calibration.txt"
    text.write_text("Καλημέρα κόσμε. Hello world. Kalimera kosme.\n", encoding="utf-8")
    sha = hashlib.sha256(text.read_bytes()).hexdigest()
    man = tmp_path / "splits.json"
    man.write_text(json.dumps({"split_text_sha256": {"calibration.txt": sha}}), encoding="utf-8")
    args = argparse.Namespace(
        python="python", llama_src=tmp_path / "src", model_dir=tmp_path / "m", llama_dir=llama, imatrix_text=text,
        imatrix_manifest=man, imatrix_ngl=99, imatrix_ctx=512, imatrix_chunks=None,
        imatrix_timeout_s=60.0, min_free_gb=0.0,
    )  # fmt: skip
    plan = L.plan_ladder(REG, "qwen3-0.6b", ["Q8_0", "Q4_K_M", "Q2_K"], ["greek"])
    labels = {"out": out}
    records = qt.build_artefacts(args, plan, out, labels)
    by = {r.name: r for r in records}
    assert set(by) == {a.filename for a in plan.artefacts}
    imat_cmds = [c for c in runner.cmds if Path(c[0]).stem == "llama-imatrix"]
    assert len(imat_cmds) == 1 and imat_cmds[0][imat_cmds[0].index("-ngl") + 1] == "99"
    assert imat_cmds[0][imat_cmds[0].index("-m") + 1].endswith("qwen3-0.6b-BF16.gguf")
    for name, rec in by.items():
        variant = rec.imatrix_id == "greek"
        assert variant == ("-imat-greek" in name), name
        assert not variant or rec.quant in {"Q4_K_M", "Q2_K"}, f"imatrix on {name}: only Q4_K_M and lower"
        assert (rec.imatrix_sha256 is not None) == variant and (rec.imatrix_source is not None) == variant
        assert ("--imatrix" in " ".join(rec.commands[-1])) == variant
    src = by["qwen3-0.6b-Q4_K_M-imat-greek.gguf"].imatrix_source
    assert sha in src and "corpus-greek-wikipedia-elwiki-20231101" in src and "-c 512" in src
    shas = {r.imatrix_sha256 for r in records if r.imatrix_id == "greek"}
    assert len(shas) == 1, "one imatrix file shared by all variants"

    man.write_text(json.dumps({"split_text_sha256": {"calibration.txt": "0" * 64}}), encoding="utf-8")
    with pytest.raises(SystemExit, match="split_text_sha256"):
        qt.calibration_sha256(text, man)
    with pytest.raises(SystemExit, match="min-free-gb"):
        qt.check_free_space(tmp_path, 1e9)


def _driver_setup(tmp_path, monkeypatch):
    """Fake llama dir, writing runner, calibration text + committed-hash manifest, args, plan (3 quants + imatrix)."""
    import argparse
    import json

    qt = _quant_tool()
    runner = _WritingRunner()
    monkeypatch.setattr(lt, "LoggedRunner", lambda log_dir: runner)
    out = tmp_path / "out"
    out.mkdir()
    text = tmp_path / "calibration.txt"
    text.write_bytes("Καλημέρα κόσμε. Hello world. Kalimera kosme.\n".encode())
    man = tmp_path / "splits.json"
    man.write_text(json.dumps({"split_text_sha256": {"calibration.txt": L.sha256_file(text)}}), encoding="utf-8")
    args = argparse.Namespace(
        python="python", llama_src=tmp_path / "src", model_dir=tmp_path / "m", llama_dir=_fake_llama_dir(tmp_path),
        imatrix_text=text, imatrix_manifest=man, imatrix_ngl=99, imatrix_ctx=512, imatrix_chunks=None,
        imatrix_timeout_s=60.0, min_free_gb=0.0,
    )  # fmt: skip
    plan = L.plan_ladder(REG, "qwen3-0.6b", ["Q8_0", "Q4_K_M", "Q2_K"], ["greek"])
    return qt, runner, out, args, plan


def _pass(qt, args, plan, out):
    """One build_artefacts + write_manifest round, like build() minus provenance and load checks."""
    records = qt.build_artefacts(args, plan, out, {"out": out})
    qt.write_manifest(out, manifest(*records, model_id="m"), order=names(plan))
    return records


def _recorded(out):
    return L.Manifest.model_validate_json((out / "manifest.json").read_text(encoding="utf-8"))


def test_resume_reuses_keeps_records_in_plan_order_and_rebuilds_tampered(tmp_path, monkeypatch):
    """Second pass issues no command; reused records stay in manifest.json (merge keeps them) in plan order; a file
    whose hash differs from its record is rebuilt (only it) and its record is replaced."""
    qt, runner, out, args, plan = _driver_setup(tmp_path, monkeypatch)
    first = _pass(qt, args, plan, out)
    assert {r.name for r in first} == set(names(plan))
    runner.cmds.clear()
    assert _pass(qt, args, plan, out) == [] and runner.cmds == [], "an unchanged ladder must issue no commands"
    assert [a.name for a in _recorded(out).artefacts] == names(plan)

    q8 = out / "qwen3-0.6b-Q8_0.gguf"
    q8.write_bytes(b"tampered")
    redo = _pass(qt, args, plan, out)
    assert [r.name for r in redo] == [q8.name]
    assert [Path(c[0]).stem for c in runner.cmds] == ["llama-quantize"], "only the tampered file is quantised again"
    got = _recorded(out)
    assert [a.name for a in got.artefacts] == names(plan), "reused and new records, in plan order"
    assert next(a for a in got.artefacts if a.name == q8.name).sha256 == L.sha256_file(q8)


def test_imatrix_reused_when_hash_matches_and_recomputed_otherwise(tmp_path, monkeypatch):
    """A variant that has to be rebuilt reuses the .dat whose hash is recorded; a changed .dat is recomputed; no
    .dat.tmp is left behind."""
    qt, runner, out, args, plan = _driver_setup(tmp_path, monkeypatch)
    first = {r.name: r for r in _pass(qt, args, plan, out)}
    variant = out / "qwen3-0.6b-Q4_K_M-imat-greek.gguf"
    dat = out / "qwen3-0.6b-imatrix-greek.dat"
    assert dat.is_file() and not list(out.glob("*.tmp"))
    assert "-imatrix-greek.dat.tmp" not in " ".join(first[variant.name].commands[0]), "record names the final file"
    runner.cmds.clear()
    variant.unlink()
    redo = _pass(qt, args, plan, out)
    assert [Path(c[0]).stem for c in runner.cmds] == ["llama-quantize"], "imatrix must not be recomputed"
    assert redo[0].imatrix_sha256 == first[variant.name].imatrix_sha256
    assert redo[0].imatrix_source == first[variant.name].imatrix_source
    runner.cmds.clear()
    variant.unlink()
    dat.write_bytes(b"edited")
    _pass(qt, args, plan, out)
    assert [Path(c[0]).stem for c in runner.cmds] == ["llama-imatrix", "llama-quantize"]


def test_failed_imatrix_removes_tmp_and_hints_ngl_0(tmp_path, monkeypatch):
    """A failing llama-imatrix leaves no .dat and no .dat.tmp and the error suggests --imatrix-ngl 0."""
    from edge_llm.bench.protocol import BackendError

    qt, _, out, args, _ = _driver_setup(tmp_path, monkeypatch)

    def boom(cmd, timeout_s, env=None):
        Path(cmd[cmd.index("-o") + 1]).write_bytes(b"partial")
        raise BackendError("llama-imatrix exited 1: out of memory")

    with pytest.raises(BackendError, match="--imatrix-ngl 0"):
        qt.run_imatrix(args, out, out / "bf16.gguf", "qwen3-0.6b", boom)
    assert list(out.iterdir()) == []


def test_missing_imatrix_text_stops_before_any_conversion(tmp_path, monkeypatch):
    """build() refuses a missing or wrong-hash calibration text up front, with an actionable SystemExit."""
    qt, runner, _, args, plan = _driver_setup(tmp_path, monkeypatch)
    runs = tmp_path / "runs"
    monkeypatch.setattr(qt, "ROOT", tmp_path)
    args.out_dir = runs / "q"
    args.imatrix_text = tmp_path / "nope.txt"
    with pytest.raises(SystemExit, match="does not exist"):
        qt.build(args, REG, plan)
    args.imatrix_text = tmp_path / "calibration.txt"
    args.imatrix_text.write_bytes(b"changed")
    with pytest.raises(SystemExit, match="split_text_sha256"):
        qt.build(args, REG, plan)
    assert runner.cmds == []
