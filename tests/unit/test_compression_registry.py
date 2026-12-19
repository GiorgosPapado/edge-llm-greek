"""compression.yaml schema (pinned revisions, ladders, kv grid) and the X0 toolchain probes.

Pure: needs no GPU, no weights, no network, no WSL and no llama.cpp; every probe is exercised with monkeypatched
subprocess / torch stand-ins. Run: pytest tests/unit/test_compression_registry.py
"""

import builtins
import copy
import importlib.util
import json
import platform
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from pydantic import ValidationError

from edge_llm.compress import toolchain
from edge_llm.compress.registry import load_compression_registry
from edge_llm.licences.register import load_register

ROOT = Path(__file__).resolve().parents[2]
REG = ROOT / "data/registry/compression.yaml"
GOOD_SHA = "c1899de289a04d12100db370d81485cdf75e47ca"


def mutated(tmp_path: Path, fn) -> Path:
    """Copy the committed registry, apply `fn` to the dict, write it out."""
    data = yaml.safe_load(REG.read_text(encoding="utf-8"))
    data = copy.deepcopy(data)
    fn(data)
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(data), encoding="utf-8")
    return p


def rejected(tmp_path: Path, fn) -> None:
    """Assert the mutated registry does not load."""
    with pytest.raises(ValidationError):
        load_compression_registry(mutated(tmp_path, fn))


# ---------------------------------------------------------------- registry schema


def test_committed_registry_loads_and_links_to_licence_rows():
    """Every base model is pinned and points at a real licence register row."""
    reg = load_compression_registry(REG)
    ids = {r.id for r in load_register(ROOT / "data/registry/licences.yaml")}
    assert len(reg.base_models) >= 6
    assert all(m.licence_register_id in ids for m in reg.base_models)
    assert reg.llamacpp.tag.startswith("b")


def test_licence_register_ids_in_yaml_exist_in_licences_yaml():
    """The raw licence_register_id values in compression.yaml all exist in licences.yaml (both files loaded)."""
    raw = yaml.safe_load(REG.read_text(encoding="utf-8"))
    wanted = {m["licence_register_id"] for m in raw["base_models"]}
    have = {r.id for r in load_register(ROOT / "data/registry/licences.yaml")}
    assert wanted and wanted <= have, f"missing licence rows: {sorted(wanted - have)}"


def test_gemma_effective_and_total_params_are_both_recorded():
    """gemma-4-E2B: params_b 2.0 is the effective count; the total comes from safetensors metadata."""
    gemma = next(m for m in load_compression_registry(REG).base_models if m.id == "gemma-4-e2b-it")
    assert gemma.params_b == 2.0 and gemma.params_total_b is not None and gemma.params_total_b > gemma.params_b
    assert gemma.params_note and "effective" in gemma.params_note


def test_committed_registry_carries_the_unverified_labels():
    """Unverified items stay labelled: Gemma conversion, asset sha256, tag commit, WSL source build, imatrix source."""
    reg = load_compression_registry(REG)
    assert reg.llamacpp.gemma4_conversion == "unverified"
    # Changed on purpose (was: both fields still said "record at C2 download"): the b13024 zips were downloaded and
    # checked on 2026-12-06, so the checksums and the tag commit are now recorded.
    assert re.search(r"cpu=[0-9a-f]{64}", reg.llamacpp.asset_sha256 or ""), "cpu asset sha256 not recorded"
    assert re.search(r"cuda=[0-9a-f]{64}", reg.llamacpp.asset_sha256 or ""), "cuda asset sha256 not recorded"
    assert re.fullmatch(r"[0-9a-f]{40}", reg.llamacpp.tag_commit or ""), "tag commit must be a full 40-hex SHA"
    assert "source build" in (reg.llamacpp.linux_build or "")
    assert any(v.source and v.source.startswith("PLACEHOLDER") for v in reg.imatrix_variants)


@pytest.mark.parametrize("bad", ["TODO-unpinned", "main", "", "abc123", "G" * 40, "A" * 40, GOOD_SHA + "\n"])
def test_unpinned_or_malformed_revision_is_rejected(tmp_path, bad):
    """Branch names, placeholders, short or non-hex SHAs and a trailing newline are refused."""
    rejected(tmp_path, lambda d: d["base_models"][0].__setitem__("revision", bad))


def test_missing_revision_is_rejected(tmp_path):
    """A model with no revision key does not load."""
    rejected(tmp_path, lambda d: d["base_models"][0].pop("revision"))


def test_undefined_ladder_and_duplicate_ids_rejected(tmp_path):
    """Cross-field checks."""
    rejected(tmp_path, lambda d: d["ladders"].pop("lite"))
    rejected(tmp_path, lambda d: d["base_models"][1].__setitem__("id", "qwen3-0.6b"))


@pytest.mark.parametrize("bad", ["latest", "b13024\n", "13024", "b", "B13024"])
def test_bad_llamacpp_tag_rejected(tmp_path, bad):
    """The tag must be a pinned build tag, not 'latest' or a tag with a trailing newline."""
    rejected(tmp_path, lambda d: d["llamacpp"].__setitem__("tag", bad))


@pytest.mark.parametrize("bad", ["Q5_K_M", "Q8_0", "Q6_K"])
def test_imatrix_from_above_q4_k_m_rejected(tmp_path, bad):
    """imatrix_from must be Q4_K_M or lower, by explicit quant rank."""
    rejected(tmp_path, lambda d: d["ladders"]["full"].__setitem__("imatrix_from", bad))


def test_imatrix_from_lower_than_q4_is_accepted_and_unknown_rejected(tmp_path):
    """Q3_K_M is allowed; a quant name outside the ordered list is not."""
    ok = mutated(tmp_path, lambda d: d["ladders"]["full"].__setitem__("imatrix_from", "Q3_K_M"))
    assert load_compression_registry(ok).ladders["full"].imatrix_from == "Q3_K_M"

    def unknown(d):
        d["ladders"]["full"]["quants"].append("IQ4_XS")
        d["ladders"]["full"]["imatrix_from"] = "IQ4_XS"

    rejected(tmp_path, unknown)


def test_imatrix_variants_cross_checked_against_ladders(tmp_path):
    """A baseline is required; imatrix variants and ladder imatrix_from must exist together; ids are unique."""
    rejected(tmp_path, lambda d: d.__setitem__("imatrix_variants", [{"id": "greek", "source": "x"}]))
    rejected(tmp_path, lambda d: d.__setitem__("imatrix_variants", [{"id": "none", "source": None}]))

    def no_ladder_uses_it(d):
        for lad in d["ladders"].values():
            lad["imatrix_from"] = None

    rejected(tmp_path, no_ladder_uses_it)
    rejected(tmp_path, lambda d: d["imatrix_variants"].append({"id": "none", "source": None}))


def test_kv_grid_quantised_types_must_be_flagged_for_flash_attn(tmp_path):
    """Quantised V cache needs flash attention: every non-f16 type must be listed (q4_0 rows are not silently valid)."""
    kv = load_compression_registry(REG).kv_grid
    assert "q4_0" in kv.quantised_v_needs_flash_attn and "flash" in kv.note
    rejected(tmp_path, lambda d: d["kv_grid"].__setitem__("quantised_v_needs_flash_attn", []))


# ---------------------------------------------------------------- llama.cpp tools


def test_missing_binary_is_reported_not_raised(tmp_path):
    """A tool that does not exist yields ok=False, 'not found', and never matches the pin."""
    r = toolchain.probe_llama_tool("llama-definitely-not-installed-xyz", tmp_path)
    assert r == {"ok": False, "matches_pin": False, "reason": "not found"}


def test_timeout_is_reported(monkeypatch):
    """A hanging binary is reported as a timeout."""
    monkeypatch.setattr(toolchain, "find_binary", lambda n, d=None: "x")

    def boom(cmd, timeout):
        raise subprocess.TimeoutExpired(cmd, timeout)

    monkeypatch.setattr(toolchain, "_run", boom)
    r = toolchain.probe_llama_tool("llama-completion", None, timeout=1)
    assert r["ok"] is False and "timeout" in r["reason"] and r["matches_pin"] is False


def test_cannot_start_is_reported(monkeypatch):
    """OSError on start is a record, not a crash."""
    monkeypatch.setattr(toolchain, "find_binary", lambda n, d=None: "x")
    monkeypatch.setattr(toolchain, "_run", lambda cmd, timeout: (_ for _ in ()).throw(OSError("bad exe")))
    r = toolchain.probe_llama_tool("llama-completion")
    assert r["ok"] is False and "cannot start" in r["reason"]


@pytest.mark.parametrize(
    ("version_text", "matches"),
    [("version: 13024 (abc1234)", True), ("version: 13023 (abc1234)", False), ("no version here", False)],
)
def test_matches_pin_true_and_false(monkeypatch, version_text, matches):
    """matches_pin compares the parsed build with the pinned tag minus the leading 'b'."""
    monkeypatch.setattr(toolchain, "find_binary", lambda n, d=None: "C:/x/llama-completion.exe")
    monkeypatch.setattr(toolchain, "_run", lambda cmd, timeout: (0, version_text.encode(), b""))
    r = toolchain.probe_llama_tool("llama-completion", pinned_tag="b13024")
    assert r["matches_pin"] is matches
    assert r["binary"] == "llama-completion.exe", "only the file name may be recorded, not the directory"


def test_all_tools_match_pin_false_when_any_missing_or_mismatched(monkeypatch, tmp_path):
    """all_tools_match_pin is true only when every tool is present at the pinned build."""
    _hermetic(monkeypatch)
    monkeypatch.setattr(toolchain, "find_binary", lambda n, d=None: "llama.exe")
    monkeypatch.setattr(toolchain, "_run", lambda cmd, timeout: (0, b"version: 13024 (abc)", b""))
    assert toolchain.collect(tmp_path, None, "b13024")["llama_cpp"]["all_tools_match_pin"] is True
    monkeypatch.setattr(toolchain, "find_binary", lambda n, d=None: None if n == "llama-imatrix" else "llama.exe")
    assert toolchain.collect(tmp_path, None, "b13024")["llama_cpp"]["all_tools_match_pin"] is False
    monkeypatch.setattr(toolchain, "find_binary", lambda n, d=None: "llama.exe")
    assert toolchain.collect(tmp_path, None, "b13025")["llama_cpp"]["all_tools_match_pin"] is False


def test_parse_llama_version():
    """Version line parsing."""
    assert toolchain.parse_llama_version("version: 13024 (abc1234)\nbuilt with x") == {
        "build": "13024",
        "commit": "abc1234",
    }
    assert toolchain.parse_llama_version("no version here") is None


def test_parse_llama_version_real_b13024_format():
    """Output captured from llama-completion.exe b13024 on 2026-12-06 (the first parser assumed a different format)."""
    out = "version: 1.1.1-dev (build 13024, commit 2ed8d0971)\nbuilt with Clang 22.1.8 for Windows x86_64"
    assert toolchain.parse_llama_version(out) == {"build": "13024", "commit": "2ed8d0971"}


def test_quantize_without_version_flag_is_unverifiable_not_matching(monkeypatch):
    """llama-quantize prints usage and exits 1 on --version: reported as unverifiable, never as matching the pin."""
    monkeypatch.setattr(toolchain, "find_binary", lambda n, d=None: "llama-quantize.exe")
    monkeypatch.setattr(toolchain, "_run", lambda cmd, timeout: (1, b"usage: llama-quantize.EXE [--help]", b""))
    r = toolchain.probe_llama_tool("llama-quantize", pinned_tag="b13024")
    assert r["version_unverifiable"] is True, "usage output must be flagged as unverifiable"
    assert r["matches_pin"] is False, "an unreadable build must not count as a match"
    assert r["ok"] is False


def test_collect_lists_unverifiable_tools_and_still_flags_mismatch(monkeypatch, tmp_path):
    """Real-world b13024 shape: three tools report 13024, llama-quantize cannot. A wrong build still fails."""
    _hermetic(monkeypatch)
    monkeypatch.setattr(toolchain, "find_binary", lambda n, d=None: f"{n}.exe")

    def run(build: str):
        def _fake(cmd, timeout):
            if "llama-quantize" in cmd[0]:
                return 1, b"usage: llama-quantize.EXE [--help]", b""
            return 0, f"version: 1.1.1-dev (build {build}, commit 2ed8d0971)".encode(), b""

        return _fake

    monkeypatch.setattr(toolchain, "_run", run("13024"))
    rec = toolchain.collect(tmp_path, None, "b13024")["llama_cpp"]
    assert rec["all_tools_match_pin"] is True
    assert rec["version_unverifiable_tools"] == ["llama-quantize"]
    monkeypatch.setattr(toolchain, "_run", run("13000"))
    assert toolchain.collect(tmp_path, None, "b13024")["llama_cpp"]["all_tools_match_pin"] is False


# ---------------------------------------------------------------- nvidia-smi


def _smi(monkeypatch, code=0, out="", err="", exc=None):
    """Stub nvidia-smi."""
    monkeypatch.setattr(toolchain.shutil, "which", lambda n, path=None: "nvidia-smi")

    def run(cmd, timeout):
        if exc:
            raise exc
        return code, out.encode(), err.encode()

    monkeypatch.setattr(toolchain, "_run", run)


def test_nvidia_smi_success_records_name(monkeypatch):
    """A normal row yields the GPU name, memory and driver."""
    _smi(monkeypatch, out="NVIDIA GeForce RTX 4060 Laptop GPU, 8188, 7000, 560.94\n")
    r = toolchain.probe_nvidia_smi()
    assert r["ok"] is True and r["name"] == "NVIDIA GeForce RTX 4060 Laptop GPU"
    assert (r["total_mib"], r["free_mib"], r["driver"]) == (8188, 7000, "560.94")


def test_nvidia_smi_comma_in_name_and_multi_gpu(monkeypatch):
    """Commas in a GPU name stay in the name; several GPUs are all listed, the first is the headline."""
    _smi(monkeypatch, out="Foo, Bar Ti, 8000, 7000, 1.0\nSecond GPU, 4000, 3000, 1.0\n")
    r = toolchain.probe_nvidia_smi()
    assert r["ok"] and r["gpu_count"] == 2 and r["name"] == "Foo, Bar Ti" and r["gpus"][1]["name"] == "Second GPU"


@pytest.mark.parametrize("out", ["", "\n  \n", "X, [N/A], [N/A], 1.0\n", "X, [Not Supported], 5, 1.0\n", "garbage\n"])
def test_nvidia_smi_empty_or_unparseable_is_not_ok(monkeypatch, out):
    """Empty output and N/A fields give ok=False; a bad row carries the raw line."""
    _smi(monkeypatch, out=out)
    r = toolchain.probe_nvidia_smi()
    assert r["ok"] is False and r["reason"]
    if out.strip():
        assert r["raw_line"] == out.strip().splitlines()[0]


def test_nvidia_smi_failure_modes(monkeypatch):
    """Non-zero exit, timeout, missing binary: ok=False, no exception."""
    _smi(monkeypatch, code=9, err="driver not loaded")
    assert toolchain.probe_nvidia_smi() == {"ok": False, "reason": "driver not loaded"}
    _smi(monkeypatch, exc=subprocess.TimeoutExpired("nvidia-smi", 1))
    assert toolchain.probe_nvidia_smi()["ok"] is False
    monkeypatch.setattr(toolchain.shutil, "which", lambda n, path=None: None)
    assert toolchain.probe_nvidia_smi() == {"ok": False, "reason": "nvidia-smi not found"}


# ---------------------------------------------------------------- torch and bitsandbytes


def fake_torch(cuda="12.4", available=True, mem=None, name="Fake GPU"):
    """A torch stand-in; `mem` may be an exception instance to raise from mem_get_info."""

    def mem_get_info():
        if isinstance(mem, Exception):
            raise mem
        return (4 * 1024**3, 8 * 1024**3)

    return SimpleNamespace(
        __version__="2.x",
        version=SimpleNamespace(cuda=cuda),
        cuda=SimpleNamespace(
            is_available=lambda: available,
            mem_get_info=mem_get_info,
            get_device_name=lambda i: name,
            synchronize=lambda: None,
        ),
    )


def test_torch_import_oserror_is_reported_not_raised(monkeypatch):
    """A Windows DLL failure (OSError) on `import torch` gives a record with import_failed, for torch and bnb."""
    real_import = builtins.__import__

    def fake_import(name, *a, **k):
        if name == "torch":
            raise OSError("[WinError 126] DLL load failed")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    t = toolchain.probe_torch()
    assert t["ok"] is False and t["installed"] is False and t["import_failed"] is True and "WinError" in t["reason"]
    b = toolchain.probe_bitsandbytes()
    assert b["status"] == "failed" and b["ok"] is False


def test_torch_not_installed_is_not_run_for_bnb(monkeypatch):
    """A missing torch (ModuleNotFoundError) is not_run, not failed."""
    monkeypatch.setattr(
        toolchain, "_import_torch", lambda: (None, {"installed": False, "import_failed": False, "reason": "x"})
    )
    assert toolchain.probe_torch()["installed"] is False
    assert toolchain.probe_bitsandbytes()["status"] == "not_run"


def test_torch_cpu_build_and_cuda_unavailable(monkeypatch):
    """CPU-only torch: cuda_build_present False, ok False. CUDA build without device: reason says no usable device."""
    monkeypatch.setattr(toolchain, "_import_torch", lambda: (fake_torch(cuda=None, available=False), None))
    t = toolchain.probe_torch()
    assert t["cuda_build_present"] is False and t["ok"] is False and "CPU-only" in t["reason"]
    b = toolchain.probe_bitsandbytes()
    assert b["status"] == "not_run" and b["torch_cuda_version"] is None
    monkeypatch.setattr(toolchain, "_import_torch", lambda: (fake_torch(available=False), None))
    t = toolchain.probe_torch()
    assert t["cuda_build_present"] is True and t["ok"] is False and t["reason"] == "no usable device"


def test_torch_cuda_ok_and_mem_query_failure(monkeypatch):
    """A working device yields free VRAM; a failing torch.cuda call yields ok=False instead of raising."""
    monkeypatch.setattr(toolchain, "_import_torch", lambda: (fake_torch(), None))
    t = toolchain.probe_torch()
    assert t["ok"] is True and t["free_vram_gb"] == 4.0 and t["device"] == "Fake GPU"
    monkeypatch.setattr(toolchain, "_import_torch", lambda: (fake_torch(mem=RuntimeError("CUDA error")), None))
    t = toolchain.probe_torch()
    assert t["ok"] is False and "CUDA error" in t["reason"] and t["cuda_available"] is True


def test_bitsandbytes_not_installed_is_not_run(monkeypatch):
    """CUDA torch but no bitsandbytes: not_run with bitsandbytes_installed False."""
    monkeypatch.setattr(toolchain, "_import_torch", lambda: (fake_torch(), None))
    monkeypatch.setattr(toolchain, "_bnb_installed", lambda: False)
    b = toolchain.probe_bitsandbytes()
    assert (b["status"], b["ok"], b["bitsandbytes_installed"], b["torch_cuda_version"]) == (
        "not_run",
        False,
        False,
        "12.4",
    )


def test_bitsandbytes_matmul_ok_and_failed(monkeypatch):
    """The matmul result is passed through as ok / failed."""
    monkeypatch.setattr(toolchain, "_import_torch", lambda: (fake_torch(), None))
    monkeypatch.setattr(toolchain, "_bnb_installed", lambda: True)
    monkeypatch.setattr(toolchain, "_bnb_matmul", lambda t: {"status": "ok", "ok": True})
    assert toolchain.probe_bitsandbytes()["status"] == "ok"
    monkeypatch.setattr(toolchain, "_bnb_matmul", lambda t: {"status": "failed", "ok": False, "reason": "boom"})
    assert toolchain.probe_bitsandbytes()["status"] == "failed"


# ---------------------------------------------------------------- WSL


def _wsl(monkeypatch, text, code=0, encoding="utf-16"):
    """Stub `wsl -l -v`; utf-16 includes the BOM like the real tool."""
    monkeypatch.setattr(toolchain.shutil, "which", lambda n, path=None: "wsl.exe")
    raw = text.encode(encoding) if encoding else text.encode("utf-8")
    monkeypatch.setattr(toolchain, "_run", lambda cmd, timeout: (code, raw, b""))


HEADER = "  NAME      STATE           VERSION\n"


def test_wsl_wsl2_distro_is_usable(monkeypatch):
    """A WSL2 Ubuntu is usable; docker-desktop and WSL1 rows are not."""
    _wsl(monkeypatch, HEADER + "* Ubuntu    Running         2\n  docker-desktop  Stopped  2\n  Old  Stopped  1\n")
    r = toolchain.probe_wsl()
    assert r["usable_distros"] == ["Ubuntu"] and r["wsl1_distros"] == ["Old"]
    assert [d["name"] for d in r["distros"]] == ["Ubuntu", "docker-desktop", "Old"]


def test_wsl1_only_and_docker_only_are_not_usable(monkeypatch):
    """WSL1 rows do not count as usable; neither does docker-desktop."""
    _wsl(monkeypatch, HEADER + "* Debian    Running         1\n")
    assert toolchain.probe_wsl()["usable_distros"] == []
    _wsl(monkeypatch, HEADER + "  docker-desktop  Running  2\n")
    assert toolchain.probe_wsl()["usable_distros"] == []


@pytest.mark.parametrize(
    "text", ["", "no distributions installed, use wsl --install\n", "ΟΝΟΜΑ ΚΑΤΑΣΤΑΣΗ ΕΚΔΟΣΗ\n  X  Running  2\n"]
)
def test_wsl_no_distro_or_unknown_header_returns_no_distros(monkeypatch, text):
    """Exit 0 with no recognisable NAME STATE VERSION header parses nothing."""
    _wsl(monkeypatch, text)
    r = toolchain.probe_wsl()
    assert r["usable_distros"] == [] and r["distros"] == []


def test_wsl_nonzero_exit_returns_no_distros(monkeypatch):
    """A non-zero exit never parses the output, even if it looks like a table."""
    _wsl(monkeypatch, HEADER + "* Ubuntu  Running  2\n", code=1)
    r = toolchain.probe_wsl()
    assert r["available"] is False and r["usable_distros"] == [] and "exit code 1" in r["reason"]


def test_wsl_missing_and_timeout(monkeypatch):
    """No wsl.exe and a hanging wsl are reported."""
    monkeypatch.setattr(toolchain.shutil, "which", lambda n, path=None: None)
    assert toolchain.probe_wsl()["available"] is False
    monkeypatch.setattr(toolchain.shutil, "which", lambda n, path=None: "wsl.exe")
    monkeypatch.setattr(toolchain, "_run", lambda c, t: (_ for _ in ()).throw(subprocess.TimeoutExpired("wsl", 1)))
    assert toolchain.probe_wsl()["usable_distros"] == []


@pytest.mark.parametrize("name", ["Ubuntu", "Ελλάδα", "Ellada", "Ubuntu-22.04"])
@pytest.mark.parametrize("encoding", ["utf-16", None])
def test_wsl_distro_names_english_greek_greeklish_both_encodings(monkeypatch, name, encoding):
    """English, Greek and Greeklish distro names survive UTF-16 (with BOM) and the UTF-8 no-NUL fallback."""
    _wsl(monkeypatch, HEADER + f"* {name}  Running  2\n", encoding=encoding)
    assert toolchain.probe_wsl()["usable_distros"] == [name]


def test_decode_wsl_output_bom_utf16_and_utf8_fallback():
    """BOM is stripped from UTF-16; plain UTF-8 without NULs decodes unchanged."""
    utf16 = "NAME  STATE  VERSION\n  Ελλάδα  Stopped  2\n".encode("utf-16")
    assert utf16[:2] in (b"\xff\xfe", b"\xfe\xff")
    out = toolchain.decode_wsl_output(utf16)
    assert out.startswith("NAME") and "Ελλάδα" in out and "\x00" not in out
    assert toolchain.decode_wsl_output("Ellada Στόχος".encode()) == "Ellada Στόχος"


def test_wsl_decision_branches():
    """Decision text follows the plan's fallback order and never claims what was not probed."""
    assert "not needed" in toolchain.wsl_decision("ok", {})
    nr = toolchain.wsl_decision("not_run", {"usable_distros": ["Ubuntu"]})
    assert toolchain.NOT_RUN_TEXT in nr and "fallback available" not in nr and "feasible" not in nr
    with_distro = toolchain.wsl_decision("failed", {"usable_distros": ["Ubuntu"]})
    assert "Ubuntu" in with_distro and "GPU passthrough" in with_distro and "not probed" in with_distro
    none = toolchain.wsl_decision("failed", {"usable_distros": []})
    assert "fallback available" not in none and "no usable WSL2 distro" in none and "not probed" in none


# ---------------------------------------------------------------- disk, redaction, collect, main


def test_probe_disk_reports_repo_and_hf_cache_drives_without_paths(monkeypatch, tmp_path):
    """Both drives are reported by drive/anchor name; the paths themselves are not in the record."""
    cache = tmp_path / "hfcache" / "hub"
    monkeypatch.setattr(toolchain, "hf_cache_dir", lambda: cache)  # does not exist: nearest parent is used
    d = toolchain.probe_disk(tmp_path)
    assert d["repo"]["free_gb"] >= 0 and d["hf_cache"]["free_gb"] >= 0
    assert d["hf_cache"]["exists"] is False and d["hf_cache"]["same_drive_as_repo"] is True
    assert str(tmp_path) not in json.dumps(d)


def test_probe_disk_failure_is_a_record(monkeypatch, tmp_path):
    """disk_usage errors do not raise."""
    monkeypatch.setattr(toolchain.shutil, "disk_usage", lambda p: (_ for _ in ()).throw(OSError("denied")))
    assert toolchain.probe_disk(tmp_path)["repo"]["ok"] is False


def test_redact_record_removes_root_home_and_hostname(tmp_path):
    """Root, home and hostname are replaced in nested strings, with either slash style."""
    host = platform.node()
    rec = {
        "a": f"{tmp_path}\\x",
        "b": [f"{str(tmp_path).replace(chr(92), '/')}/y"],
        "c": {"d": f"{Path.home()} {host}"},
    }
    out = json.dumps(toolchain.redact_record(rec, tmp_path))
    assert str(tmp_path) not in out and "<repo>" in out
    assert str(Path.home()) not in out or str(Path.home()) in str(tmp_path)
    if len(host) >= 3:
        assert host not in out


def _hermetic(monkeypatch):
    """No subprocess, no torch, no WSL: every probe takes its 'missing' branch."""
    monkeypatch.setattr(toolchain.shutil, "which", lambda n, path=None: None)
    monkeypatch.setattr(
        toolchain, "_import_torch", lambda: (None, {"installed": False, "import_failed": False, "reason": "absent"})
    )


def test_collect_with_nothing_installed(monkeypatch, tmp_path):
    """Everything missing: a full record with tri-state not_run and the install-the-CUDA-wheel decision."""
    _hermetic(monkeypatch)
    rec = toolchain.collect(tmp_path, None, "b13024")
    assert rec["llama_cpp"]["all_tools_match_pin"] is False
    assert rec["bitsandbytes_4bit"]["status"] == "not_run"
    assert toolchain.NOT_RUN_TEXT in rec["wsl2"]["decision"]
    assert rec["gpu_nvidia_smi"]["ok"] is False and rec["torch"]["installed"] is False
    assert rec["contains_host_paths"] is False and "repo" in rec["disk"]


def test_toolchain_check_main_writes_redacted_json(monkeypatch, tmp_path):
    """Smoke run of tools/toolchain_check.py main() with every probe stubbed; the file is JSON with no host name."""
    _hermetic(monkeypatch)
    spec = importlib.util.spec_from_file_location("toolchain_check_under_test", ROOT / "tools/toolchain_check.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = tmp_path / "sub" / "toolchain.json"
    assert mod.main(["--out", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    data = json.loads(text)
    assert data["metadata"]["label"] == "desktop proxy, not a phone measurement"
    assert data["llama_cpp"]["pinned_tag"].startswith("b")
    host = platform.node()
    assert len(host) < 3 or host not in text
    assert str(Path.home()) not in text


def test_new_modules_never_reference_data_private():
    """No new X0 code may open or name data/private."""
    files = [
        ROOT / "src/edge_llm/compress/registry.py",
        ROOT / "src/edge_llm/compress/toolchain.py",
        ROOT / "tools/toolchain_check.py",
    ]
    for f in files:
        text = f.read_text(encoding="utf-8").replace("\\", "/")
        assert "data/private" not in text, f
