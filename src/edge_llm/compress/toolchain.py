"""Toolchain capture for the compression / adaptation experiments (phase X0).

Every probe degrades to a `{"ok": False, "reason": ...}` record instead of raising. Importing this module loads
nothing: torch and bitsandbytes are imported inside the probe functions only, every subprocess has a timeout.
The output is an environment capture, not a measurement result. Absolute host paths and the hostname are
redacted (`redact_record`): drive letters, file names and relative names only.
"""

from __future__ import annotations

import importlib.util
import platform
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

LLAMA_TOOLS = ("llama-quantize", "llama-imatrix", "llama-perplexity", "llama-completion")
SUBPROCESS_TIMEOUT_S = 20.0
VERSION_RE = re.compile(r"version:\s*(\d+)\s*\(([0-9a-f]+)\)")
# b13024 prints `version: 1.1.1-dev (build 13024, commit 2ed8d0971)` (seen 2026-12-06).
BUILD_RE = re.compile(r"\(build\s+(\d+),\s*commit\s+([0-9a-f]+)\)")
NOT_RUN_TEXT = "CUDA torch not installed, native 4-bit untested: install the CUDA wheel and rerun"


def _run(cmd: list[str], timeout: float = SUBPROCESS_TIMEOUT_S) -> tuple[int, bytes, bytes]:
    """Run `cmd` with a timeout; return (returncode, stdout, stderr) as bytes. Raises OSError / TimeoutExpired."""
    p = subprocess.run(cmd, capture_output=True, timeout=timeout, check=False)
    return p.returncode, p.stdout, p.stderr


def find_binary(name: str, extra_dir: Path | None = None) -> str | None:
    """Locate `name` (with .exe on Windows) in `extra_dir` first, then on PATH."""
    if extra_dir is not None:
        found = shutil.which(name, path=str(extra_dir))
        if found:
            return found
    return shutil.which(name)


def parse_llama_version(text: str) -> dict[str, str] | None:
    """Parse `version: 13024 (abcdef1)` from llama.cpp tool output; None when absent."""
    m = VERSION_RE.search(text) or BUILD_RE.search(text)
    return {"build": m.group(1), "commit": m.group(2)} if m else None


def probe_llama_tool(
    name: str, extra_dir: Path | None = None, timeout: float = SUBPROCESS_TIMEOUT_S, pinned_tag: str | None = None
) -> dict[str, Any]:
    """Run `<name> --version`. Missing binary, timeout and non-zero exit are reported, not raised.

    `matches_pin` is True only when the parsed build equals the pinned tag minus its leading 'b'.
    """
    path = find_binary(name, extra_dir)
    if path is None:
        return {"ok": False, "matches_pin": False, "reason": "not found"}
    shown = Path(path).name  # file name only: no host paths in the record
    try:
        code, out, err = _run([path, "--version"], timeout)
    except subprocess.TimeoutExpired:
        return {"ok": False, "matches_pin": False, "binary": shown, "reason": f"timeout after {timeout}s"}
    except OSError as e:
        return {"ok": False, "matches_pin": False, "binary": shown, "reason": f"cannot start: {e}"}
    text = (out + err).decode("utf-8", errors="replace")
    parsed = parse_llama_version(text)
    pinned_build = pinned_tag[1:] if pinned_tag and pinned_tag.startswith("b") else pinned_tag
    matches = parsed is not None and pinned_build is not None and parsed["build"] == pinned_build
    # llama-quantize has no --version: it prints its usage and exits 1. Its build cannot be read from its output.
    no_version_flag = parsed is None and "usage:" in text.lower()
    return {
        "ok": code == 0,
        "binary": shown,
        "returncode": code,
        "parsed": parsed,
        "matches_pin": matches,
        "version_unverifiable": no_version_flag,
        "output_head": text.strip().splitlines()[:3],
    }


def parse_nvidia_smi_csv(text: str) -> dict[str, Any]:
    """Parse `name,memory.total,memory.free,driver_version` rows (csv, noheader, nounits).

    GPU names may contain commas, so the last three fields are taken from the right. A row with `[N/A]`,
    `[Not Supported]` or any non-integer memory field makes the result ok=False and carries the raw line.
    """
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return {"ok": False, "reason": "nvidia-smi printed no GPU rows"}
    gpus: list[dict[str, Any]] = []
    for ln in lines:
        parts = [p.strip() for p in ln.rsplit(",", 3)]
        try:
            if len(parts) != 4 or not parts[0]:
                raise ValueError("expected name,total,free,driver")
            gpus.append({"name": parts[0], "total_mib": int(parts[1]), "free_mib": int(parts[2]), "driver": parts[3]})
        except ValueError as e:
            return {"ok": False, "reason": f"unparseable nvidia-smi row: {e}", "raw_line": ln[:200]}
    return {"ok": True, **gpus[0], "gpu_count": len(gpus), "gpus": gpus}


def probe_nvidia_smi(timeout: float = SUBPROCESS_TIMEOUT_S) -> dict[str, Any]:
    """GPU name, total and free VRAM (MiB) and driver version from nvidia-smi (no torch needed). Never raises."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return {"ok": False, "reason": "nvidia-smi not found"}
    q = "name,memory.total,memory.free,driver_version"
    try:
        code, out, err = _run([exe, f"--query-gpu={q}", "--format=csv,noheader,nounits"], timeout)
        if code != 0:
            return {"ok": False, "reason": err.decode("utf-8", errors="replace").strip()[:200]}
        return parse_nvidia_smi_csv(out.decode("utf-8", errors="replace"))
    except Exception as e:  # noqa: BLE001  timeout, OSError, decode or parse surprises: report, never crash
        return {"ok": False, "reason": f"{type(e).__name__}: {e}"[:200]}


def _import_torch() -> tuple[Any, dict[str, Any] | None]:
    """Import torch lazily. Returns (module, None) or (None, failure record). Never raises: a broken Windows DLL
    install raises OSError, not ImportError."""
    try:
        import torch
    except Exception as e:  # noqa: BLE001  ImportError, OSError (DLL load), RuntimeError on broken installs
        missing = isinstance(e, ModuleNotFoundError)
        return None, {"installed": False, "import_failed": not missing, "reason": f"{type(e).__name__}: {e}"[:300]}
    return torch, None


def _torch_cuda_details(torch: Any) -> dict[str, Any]:
    """CUDA device name and free/total VRAM; any torch.cuda failure becomes ok=False."""
    try:
        free, total = torch.cuda.mem_get_info()
        return {
            "ok": True,
            "device": torch.cuda.get_device_name(0),
            "free_vram_gb": round(free / 1024**3, 2),
            "total_vram_gb": round(total / 1024**3, 2),
        }
    except Exception as e:  # noqa: BLE001  driver / device errors surface as RuntimeError, AssertionError, OSError
        return {"ok": False, "reason": f"torch.cuda query failed: {type(e).__name__}: {e}"[:300]}


def probe_torch() -> dict[str, Any]:
    """torch version, CUDA build and availability, free VRAM. Imports torch lazily and never raises."""
    torch, failure = _import_torch()
    if torch is None:
        return {"ok": False, **(failure or {})}
    try:
        cuda_build = torch.version.cuda
        info: dict[str, Any] = {
            "installed": True,
            "version": torch.__version__,
            "cuda_build": cuda_build,
            "cuda_build_present": cuda_build is not None,
            "cuda_available": bool(torch.cuda.is_available()),
        }
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "installed": True, "reason": f"torch query failed: {type(e).__name__}: {e}"[:300]}
    if not info["cuda_available"]:
        reason = "CUDA unavailable: CPU-only torch build" if cuda_build is None else "no usable device"
        return {**info, "ok": False, "reason": reason}
    return {**info, **_torch_cuda_details(torch)}


def _bnb_installed() -> bool | None:
    """True/False from find_spec (imports nothing); None when even that fails."""
    try:
        return importlib.util.find_spec("bitsandbytes") is not None
    except Exception:  # noqa: BLE001
        return None


def _bnb_matmul(torch: Any) -> dict[str, Any]:
    """Import bitsandbytes and run one NF4 matmul; status failed on any error."""
    try:
        import bitsandbytes as bnb
        import bitsandbytes.functional as bnb_f
    except Exception as e:  # noqa: BLE001  import can fail with many error types on broken installs
        return {"status": "failed", "ok": False, "reason": f"bitsandbytes import failed: {type(e).__name__}: {e}"[:300]}
    try:
        w = torch.randn(64, 64, dtype=torch.float16, device="cuda")
        x = torch.randn(1, 64, dtype=torch.float16, device="cuda")
        qw, state = bnb_f.quantize_4bit(w, quant_type="nf4")
        y = bnb.matmul_4bit(x, qw.t(), state)
        torch.cuda.synchronize()
        return {"status": "ok", "ok": True, "version": bnb.__version__, "output_shape": list(y.shape)}
    except Exception as e:  # noqa: BLE001  report the reason, never crash the capture
        return {"status": "failed", "ok": False, "reason": f"4-bit matmul failed: {type(e).__name__}: {e}"[:300]}


def probe_bitsandbytes() -> dict[str, Any]:
    """Run one NF4 4-bit matmul on the GPU. `status` is 'ok', 'failed' or 'not_run' (a prerequisite is missing).

    `ok` mirrors `status == "ok"`. not_run means "untested", never "works" and never "broken".
    """
    torch, failure = _import_torch()
    rec: dict[str, Any] = {"bitsandbytes_installed": _bnb_installed(), "torch_cuda_version": None}
    if torch is None:
        broken = bool((failure or {}).get("import_failed"))
        reason = f"torch import: {(failure or {}).get('reason')}"
        return {**rec, "status": "failed" if broken else "not_run", "ok": False, "reason": reason}
    try:
        rec["torch_cuda_version"] = torch.version.cuda
        cuda_ok = rec["torch_cuda_version"] is not None and bool(torch.cuda.is_available())
    except Exception as e:  # noqa: BLE001
        return {**rec, "status": "failed", "ok": False, "reason": f"torch query failed: {type(e).__name__}: {e}"[:300]}
    if not cuda_ok:
        return {**rec, "status": "not_run", "ok": False, "reason": "CUDA torch not installed or no usable device"}
    if rec["bitsandbytes_installed"] is False:
        return {**rec, "status": "not_run", "ok": False, "reason": "bitsandbytes not installed"}
    return {**rec, **_bnb_matmul(torch)}


def _drive_usage(path: Path) -> dict[str, Any]:
    """Free/total GB of the drive holding `path` (nearest existing parent). Drive letter only, never the path."""
    p = Path(path).expanduser()
    try:
        probe = p
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        u = shutil.disk_usage(probe)
        resolved = probe.resolve()
        return {
            "drive": resolved.drive or resolved.anchor,
            "free_gb": round(u.free / 1024**3, 1),
            "total_gb": round(u.total / 1024**3, 1),
            "exists": p.exists(),
        }
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "reason": f"{type(e).__name__}: {e}"[:200]}


def hf_cache_dir() -> Path:
    """The Hugging Face hub cache directory as huggingface_hub resolves it (HF_HUB_CACHE / HF_HOME / default)."""
    try:
        from huggingface_hub import constants

        return Path(constants.HF_HUB_CACHE)
    except Exception:  # noqa: BLE001  huggingface_hub missing or broken: use the documented default
        return Path.home() / ".cache" / "huggingface" / "hub"


def probe_disk(path: Path) -> dict[str, Any]:
    """Free and total disk space (GB) of the repo drive and of the Hugging Face cache drive. No absolute paths."""
    repo = _drive_usage(path)
    cache = _drive_usage(hf_cache_dir())
    cache["same_drive_as_repo"] = bool(repo.get("drive")) and repo.get("drive") == cache.get("drive")
    return {"repo": repo, "hf_cache": cache}


def decode_wsl_output(raw: bytes) -> str:
    """`wsl -l -v` prints UTF-16-LE on Windows (usually with a BOM); fall back to UTF-8 when there are no NULs."""
    text = raw.decode("utf-16-le", errors="replace") if b"\x00" in raw else raw.decode("utf-8", errors="replace")
    return text.replace("\x00", "").lstrip("﻿")


def parse_wsl_list(text: str) -> list[dict[str, Any]] | None:
    """Parse `wsl -l -v` rows `[*] NAME STATE VERSION`; None when the header is not NAME STATE VERSION.

    Rows whose last column is not 1 or 2 are ignored.
    """
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines or [t.upper() for t in lines[0].replace("*", " ").split()] != ["NAME", "STATE", "VERSION"]:
        return None
    rows: list[dict[str, Any]] = []
    for ln in lines[1:]:
        tok = ln.replace("*", " ").split()
        if len(tok) >= 3 and tok[-1] in ("1", "2"):
            rows.append({"name": tok[0], "state": " ".join(tok[1:-1]), "version": int(tok[-1])})
    return rows


def probe_wsl(timeout: float = SUBPROCESS_TIMEOUT_S) -> dict[str, Any]:
    """List WSL distributions. Only WSL2 distros count as usable (WSL1 and docker-desktop do not)."""
    empty: dict[str, Any] = {"distros": [], "usable_distros": [], "wsl1_distros": []}
    exe = shutil.which("wsl")
    if exe is None:
        return {"available": False, "reason": "wsl not found", **empty}
    try:
        code, out, _ = _run([exe, "-l", "-v"], timeout)
    except (subprocess.TimeoutExpired, OSError) as e:
        return {"available": False, "reason": f"{type(e).__name__}: {e}", **empty}
    if code != 0:
        return {"available": False, "reason": f"wsl -l -v exit code {code}", **empty}
    rows = parse_wsl_list(decode_wsl_output(out))
    if rows is None:
        return {"available": True, "reason": "wsl -l -v header is not NAME STATE VERSION; not parsed", **empty}
    real = [r for r in rows if not r["name"].startswith("docker-desktop")]
    return {
        "available": True,
        "distros": rows,
        "usable_distros": [r["name"] for r in real if r["version"] == 2],
        "wsl1_distros": [r["name"] for r in real if r["version"] == 1],
    }


def wsl_decision(bnb_status: str, wsl: dict[str, Any]) -> str:
    """Plan fallback order: native Windows first, WSL2 next. Text only; nothing here proves a GPU path.

    `bnb_status` is 'ok', 'failed' or 'not_run'. 'not_run' is never turned into a feasibility claim.
    """
    if bnb_status == "ok":
        return "native Windows works for 4-bit; WSL2 not needed"
    if bnb_status == "not_run":
        return f"{NOT_RUN_TEXT}. WSL2 is not evaluated until native 4-bit has been tried."
    usable = wsl.get("usable_distros")
    if usable:
        return (
            f"native 4-bit failed; a WSL2 distro exists ({', '.join(usable)}); GPU passthrough inside the "
            "distro is not probed, and llama.cpp would need a source build there"
        )
    return (
        "native 4-bit failed; no usable WSL2 distro (WSL1 and docker-desktop do not count; GPU passthrough "
        "inside a distro is not probed); 0.6B bf16 LoRA still needs a working CUDA torch (see torch.ok)"
    )


def _scrub(value: Any, pairs: list[tuple[str, str]]) -> Any:
    """Recursively replace each (needle, label) in every string."""
    if isinstance(value, str):
        for needle, label in pairs:
            value = value.replace(needle, label)
        return value
    if isinstance(value, dict):
        return {k: _scrub(v, pairs) for k, v in value.items()}
    if isinstance(value, list):
        return [_scrub(v, pairs) for v in value]
    return value


def redact_record(record: dict[str, Any], root: Path) -> dict[str, Any]:
    """Replace the repo root, the home directory and the hostname in every string of `record`."""
    pairs: list[tuple[str, str]] = []
    for needle, label in ((str(root), "<repo>"), (str(Path.home()), "<home>"), (platform.node(), "<host>")):
        if len(needle) >= 3:
            pairs += [(needle, label), (needle.replace("\\", "/"), label)]
    pairs.sort(key=lambda p: -len(p[0]))
    return _scrub(record, pairs)


def collect(root: Path, llama_dir: Path | None, pinned_tag: str) -> dict[str, Any]:
    """Run every probe and return the redacted toolchain record."""
    tools = {n: probe_llama_tool(n, llama_dir, pinned_tag=pinned_tag) for n in LLAMA_TOOLS}
    bnb = probe_bitsandbytes()
    wsl = probe_wsl()
    record = {
        "kind": "environment capture, not a measurement result",
        "llama_cpp": {
            "pinned_tag": pinned_tag,
            "tools": tools,
            # True only when no tool is missing and every tool that reports a version is at the pinned build.
            # Tools that cannot report one are listed, not counted as matching.
            "all_tools_match_pin": all(t["matches_pin"] or t.get("version_unverifiable") for t in tools.values()),
            "version_unverifiable_tools": sorted(n for n, t in tools.items() if t.get("version_unverifiable")),
        },
        "gpu_nvidia_smi": probe_nvidia_smi(),
        "torch": probe_torch(),
        "bitsandbytes_4bit": bnb,
        "disk": probe_disk(root),
        "wsl2": dict(wsl, decision=wsl_decision(bnb["status"], wsl)),
        "contains_host_paths": False,
    }
    return redact_record(record, root)
