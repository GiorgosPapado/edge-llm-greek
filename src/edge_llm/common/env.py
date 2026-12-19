"""Hardware / runtime capture for the report metadata block."""
from __future__ import annotations

import os
import platform
import subprocess
import sys
from datetime import date
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[3]


def git_sha(repo: Path = ROOT, timeout: float = 10.0) -> str:
    """Short git sha of `repo`, with '-dirty' appended if the tree has changes; 'unknown' if git is unavailable."""
    def run(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=repo, capture_output=True, text=True, timeout=timeout, check=True
        ).stdout.strip()

    try:
        sha = run("rev-parse", "--short", "HEAD")
        dirty = run("status", "--porcelain")
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return sha + ("-dirty" if dirty else "")


def hardware_info() -> dict[str, str | int | float]:
    """Describe the machine that ran the measurement (CPU string, cores, RAM, OS). Never claims to be a phone."""
    return {
        "device": f"{platform.system()} {platform.machine()} computer",  # never the host name: results are published
        "soc": platform.processor() or platform.machine() or "unknown",
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "cpu_count_logical": os.cpu_count() or 0,
        "cpu_count_physical": psutil.cpu_count(logical=False) or 0,
        "ram_gb": round(psutil.virtual_memory().total / 1024**3, 2),
        "python": sys.version.split()[0],
    }


def today_iso() -> str:
    """Today's date, ISO format."""
    return date.today().isoformat()
