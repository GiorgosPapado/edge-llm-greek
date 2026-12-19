"""Test-split ledger: process control, not a security boundary. One logged evaluation per frozen config.

The test split is meant to be touched only through `TestLedger.record`. A second evaluation of the same frozen
config (same code commit, data snapshot, prompt and split) is refused. Anyone with filesystem access can delete or
edit the file, so this guards against accidents and habit, and the JSONL file is the audit trail. Appends are
serialised with an OS-level file lock (released automatically if the process dies) and written in one fsynced write.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DEFAULT_PATH = Path("runs/test_ledger.jsonl")
REQUIRED_KEYS = ("code_commit", "data_snapshot_hash", "prompt_hash", "split_id")
LOCK_TIMEOUT_S = 10.0


class LedgerError(RuntimeError):
    """Raised when a test-split evaluation is refused or the ledger is unreadable."""


def config_hash(config: dict[str, Any]) -> str:
    """SHA-256 of the canonical JSON of a frozen config (sorted keys, UTF-8).

    Raises TypeError for non-JSON-serialisable values: silently stringifying them would let different objects
    collide on the same hash. Include `split_id` in the config so it is part of the hash.
    """
    canon = json.dumps(config, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def _line_hashes(ledger_path: Path) -> set[str]:
    text = ledger_path.read_text(encoding="utf-8")
    return {hashlib.sha256(x.encode("utf-8")).hexdigest() for x in text.splitlines() if x.strip()}


def _note_hashes(note: Path) -> list[str]:
    """Ledger-line hashes a registration note commits to (`ledger_line_sha256`, `old_entry_untouched.line_sha256`)."""
    try:
        data = json.loads(note.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise LedgerError(f"registration note {note} is unreadable or not JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise LedgerError(f"registration note {note} is not a JSON object")
    old = data.get("old_entry_untouched")
    cands = [data.get("ledger_line_sha256"), old.get("line_sha256") if isinstance(old, dict) else None]
    return [c for c in cands if isinstance(c, str) and c]


def require_ledger_continuity(ledger_path: Path, root: Path) -> None:
    """Refuse a test-side run if the ledger does not match the committed registration notes under `root`.

    The ledger file is gitignored (it does not travel with a clone or a PC move); the committed
    `root/data/eval/*/LEDGER.json` notes prove it once existed. With at least one note present, raise LedgerError if
    the ledger file is missing, has zero entries (empty/truncated), or lacks a line whose SHA-256 a note records in
    `ledger_line_sha256` or `old_entry_untouched.line_sha256`. No notes (including no `data/eval` dir) is a
    legitimate fresh start, whether or not the file exists.

    NOT caught: a ledger with the registered lines intact but other entries deleted or added, a note that was deleted
    or never committed, or any deliberate edit by someone with filesystem access (process control, not security).
    """
    ledger_path = Path(ledger_path)
    notes = sorted((Path(root) / "data" / "eval").glob("*/LEDGER.json"))
    if not notes:
        return
    names = ", ".join(str(n) for n in notes)
    fix = (
        "Restore runs/test_ledger.jsonl from the previous machine (an empty or recreated file would reset "
        "'test scored once'). If you really mean to start over, delete the LEDGER.json note(s) in a reviewed commit "
        "first."
    )
    if not ledger_path.exists():
        raise LedgerError(
            f"test ledger {ledger_path} is missing but registration note(s) exist ({names}): the ledger was "
            f"probably not copied from the previous machine. {fix}"
        )
    present = _line_hashes(ledger_path)
    if not present:
        raise LedgerError(f"test ledger {ledger_path} has zero entries but registration note(s) exist ({names}). {fix}")
    for note in notes:
        for want in _note_hashes(note):
            if want not in present:
                raise LedgerError(
                    f"test ledger {ledger_path} lacks the line registered in {note} (sha256 {want[:12]}): it is "
                    f"truncated, replaced or from another checkout. {fix}"
                )


def _check_config(config: dict[str, Any], split_id: str | None) -> dict[str, Any]:
    missing = [k for k in REQUIRED_KEYS if k != "split_id" and not config.get(k)]
    if split_id is not None:
        if config.get("split_id", split_id) != split_id:
            raise LedgerError("split_id argument disagrees with config['split_id']")
        config = {**config, "split_id": split_id}
    if not config.get("split_id"):
        missing.append("split_id")
    if missing:
        raise LedgerError(f"config is not frozen: missing {sorted(missing)}; required {list(REQUIRED_KEYS)}")
    return config


def _try_lock(fd: int) -> bool:
    """Try to take an exclusive OS lock on byte 0 of `fd`; False if another process holds it."""
    try:
        if os.name == "nt":
            import msvcrt  # noqa: PLC0415 (platform-specific)

            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl  # noqa: PLC0415 (platform-specific)

            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def _unlock(fd: int) -> None:
    if os.name == "nt":
        import msvcrt  # noqa: PLC0415

        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    else:
        import fcntl  # noqa: PLC0415

        fcntl.flock(fd, fcntl.LOCK_UN)


@contextmanager
def _locked(path: Path, timeout: float | None = None) -> Iterator[None]:
    """Exclusive OS-level lock on a sidecar file (bounded wait).

    The lock belongs to the open file handle, so the OS releases it when the process exits or crashes: no stale
    lock can be left behind. The sidecar file itself is never deleted (deleting it would race other waiters) and
    is harmless when present.
    """
    timeout = LOCK_TIMEOUT_S if timeout is None else timeout
    lock = path.with_name(path.name + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(lock, os.O_CREAT | os.O_RDWR)
    try:
        deadline = time.monotonic() + timeout
        while not _try_lock(fd):
            if time.monotonic() > deadline:
                raise LedgerError(f"ledger lock {lock} held by another running process for more than {timeout}s")
            time.sleep(0.05)
        try:
            yield
        finally:
            _unlock(fd)
    finally:
        os.close(fd)


class TestLedger:
    """Append-only ledger of test-split evaluations."""

    __test__ = False  # not a pytest class

    def __init__(self, path: Path = DEFAULT_PATH, root: Path | None = None) -> None:
        """`root` is the repo root holding `data/eval/*/LEDGER.json`; default: parent of a `runs/` directory.

        A path outside any `runs/` directory (for example a temp file) with no `root` has no continuity check.
        """
        self.path = Path(path)
        if root is None and self.path.parent.name == "runs":
            root = self.path.parent.parent
        self.root = None if root is None else Path(root)

    def _guard(self) -> None:
        if self.root is not None:
            require_ledger_continuity(self.path, self.root)

    def entries(self) -> list[dict[str, Any]]:
        """All entries in order; a corrupt line raises LedgerError (never silently ignored).

        Also raises LedgerError when the continuity guard fails (see `require_ledger_continuity`).
        """
        self._guard()
        if not self.path.exists():
            return []
        out = []
        for n, line in enumerate(self.path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise LedgerError(f"{self.path}:{n}: corrupt ledger line") from exc
        return out

    def is_spent(self, config: dict[str, Any]) -> bool:
        """True if this exact config already has a logged test evaluation."""
        h = config_hash(config)
        return any(e.get("config_hash") == h for e in self.entries())

    def record(
        self, config: dict[str, Any], results: dict[str, Any], split_id: str | None = None, note: str = ""
    ) -> dict[str, Any]:
        """Log one test evaluation.

        Refuses (LedgerError) if the config lacks code_commit, data_snapshot_hash, prompt_hash or split_id, or if
        the config hash is already present. Check and append happen under one lock.
        """
        config = _check_config(config, split_id)
        h = config_hash(config)
        entry = {
            "config_hash": h,
            "split_id": config["split_id"],
            "timestamp": datetime.now(UTC).isoformat(),
            "config": config,
            "results": results,
            "note": note,
        }
        line = (json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with _locked(self.path):
            if self.is_spent(config):
                raise LedgerError(f"test split already evaluated for config {h[:12]}; freeze a new config")
            fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT)
            try:
                os.write(fd, line)  # single write
                os.fsync(fd)
            finally:
                os.close(fd)
        return entry
