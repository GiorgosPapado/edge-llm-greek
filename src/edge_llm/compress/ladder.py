"""Quantisation ladder plan and artefact manifest (phase C2). Pure: no subprocess, no network, no weights.

The plan says WHICH files a ladder produces for one base model: one BF16 GGUF (the reference), one GGUF per quant
type, and imatrix variants only for quant types at or below the ladder's `imatrix_from`. The manifest records, for
every artefact, what is needed to reproduce and audit it: SHA-256, size, base repo + revision, llama.cpp tag and
commit, imatrix hash and source, and the command lines of the tools (host paths shortened to labels).
"""

from __future__ import annotations

import hashlib
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from edge_llm.compress.registry import QUANT_ORDER, BaseModelEntry, CompressionRegistry

BF16 = "BF16"
NO_IMATRIX = "none"
LABEL = "desktop build artefact, not a quality result and not a phone measurement"
CHUNK = 1 << 20
TOKENIZER_FILES = (
    "tokenizer.json", "tokenizer.model", "tokenizer_config.json", "vocab.json", "merges.txt",
    "special_tokens_map.json", "added_tokens.json",
)  # fmt: skip


class LadderError(ValueError):
    """The requested ladder is not defined by the registry."""


@dataclass(frozen=True)
class PlannedArtefact:
    """One GGUF the ladder will produce."""

    quant: str  # "BF16" or a llama.cpp quant name
    imatrix_id: str  # "none" or an imatrix variant id
    filename: str


@dataclass(frozen=True)
class LadderPlan:
    """The artefacts of one base model, BF16 first."""

    base: BaseModelEntry
    artefacts: tuple[PlannedArtefact, ...]


def artefact_name(model_id: str, quant: str, imatrix_id: str = NO_IMATRIX) -> str:
    """`qwen3-0.6b-Q4_K_M.gguf` or `qwen3-0.6b-Q4_K_M-imat-greek.gguf`."""
    suffix = "" if imatrix_id == NO_IMATRIX else f"-imat-{imatrix_id}"
    return f"{model_id}-{quant}{suffix}.gguf"


def _at_or_below(quant: str, floor: str) -> bool:
    """True when `quant` has the same or fewer bits than `floor` (QUANT_ORDER is high to low bits)."""
    return QUANT_ORDER.index(quant) >= QUANT_ORDER.index(floor)


def _select_quants(allowed: list[str], requested: list[str] | None) -> list[str]:
    """The requested quants (default: all of the ladder), each of which must be in the ladder, in ladder order."""
    if requested is None:
        return list(allowed)
    unknown = sorted(set(requested) - set(allowed))
    if unknown:
        raise LadderError(f"quants {unknown} are not in this model's ladder {allowed}")
    return [q for q in allowed if q in requested]


def plan_ladder(
    reg: CompressionRegistry, model_id: str, quants: list[str] | None = None, imatrix_ids: list[str] | None = None
) -> LadderPlan:
    """Plan the ladder of `model_id`. `imatrix_ids` names imatrix variants to build in addition to the baseline.

    A requested imatrix variant is only applied to quants at or below the ladder's `imatrix_from`; a ladder with no
    `imatrix_from` refuses imatrix variants. Unknown model, quant or variant ids raise LadderError.
    """
    base = next((m for m in reg.base_models if m.id == model_id), None)
    if base is None:
        raise LadderError(f"unknown model id {model_id!r}; known: {[m.id for m in reg.base_models]}")
    ladder = reg.ladders[base.ladder]
    chosen = _select_quants(ladder.quants, quants)
    variants = {v.id: v for v in reg.imatrix_variants if v.source is not None}
    wanted = list(imatrix_ids or [])
    bad = sorted(set(wanted) - set(variants))
    if bad:
        raise LadderError(f"unknown imatrix variants {bad}; defined: {sorted(variants)}")
    if wanted and ladder.imatrix_from is None:
        raise LadderError(f"ladder {base.ladder!r} has no imatrix_from: imatrix variants are not defined for it")
    arts = [PlannedArtefact(BF16, NO_IMATRIX, artefact_name(base.id, BF16))]
    for q in chosen:
        arts.append(PlannedArtefact(q, NO_IMATRIX, artefact_name(base.id, q)))
        for vid in wanted:
            if ladder.imatrix_from is not None and _at_or_below(q, ladder.imatrix_from):
                arts.append(PlannedArtefact(q, vid, artefact_name(base.id, q, vid)))
    return LadderPlan(base=base, artefacts=tuple(arts))


def sha256_file(path: Path) -> str:
    """Hex SHA-256 of a file, read in 1 MiB chunks."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def shorten_cmd(cmd: list[str], labels: dict[str, Path]) -> list[str]:
    """Replace each root directory prefix in `cmd` by `<label>`, so no absolute host path is recorded."""
    pairs = sorted(((str(p), f"<{k}>") for k, p in labels.items()), key=lambda kv: -len(kv[0]))
    out = []
    for arg in cmd:
        for needle, label in pairs:
            arg = arg.replace(needle, label).replace(needle.replace("\\", "/"), label)
        out.append(arg)
    return out


class FileHash(BaseModel):
    """SHA-256 and size of one input file (file name only, no host path)."""

    model_config = ConfigDict(extra="forbid")

    name: str
    sha256: str
    size_bytes: int
    hub_etag_matches: bool | None = None  # LFS etag from the HF download metadata equals the SHA-256; None = no etag


class ModelProvenance(BaseModel):
    """What the model directory really contains, and whether it is the pinned revision."""

    model_config = ConfigDict(extra="forbid")

    files: list[FileHash]
    revision_verified: bool
    revision_check: str  # why verified, or why it could not be verified


def _hf_metadata(model_dir: Path, name: str) -> list[str] | None:
    """Lines of `<model_dir>/.cache/huggingface/download/<name>.metadata` (commit, etag, timestamp); None if absent."""
    meta = Path(model_dir) / ".cache" / "huggingface" / "download" / f"{name}.metadata"
    if not meta.is_file():
        return None
    return [ln.strip() for ln in meta.read_text(encoding="utf-8", errors="replace").splitlines()]


def _input_files(model_dir: Path) -> list[Path]:
    """Safetensors, config.json and tokenizer files present in `model_dir`; safetensors and config.json are required."""
    d = Path(model_dir)
    weights = sorted(d.glob("*.safetensors"))
    if not weights or not (d / "config.json").is_file():
        raise LadderError(f"{d.name}: needs *.safetensors and config.json (a Hugging Face snapshot)")
    others = [d / n for n in ("config.json", *TOKENIZER_FILES) if (d / n).is_file()]
    return weights + others


def _check_revision(model_dir: Path, names: list[str], expected: str) -> tuple[bool, str]:
    """Compare the commit in the HF download metadata with `expected`; raise LadderError on a mismatch."""
    commits: dict[str, list[str]] = {}
    missing = []
    for n in names:
        lines = _hf_metadata(model_dir, n)
        if lines is None or not lines or not lines[0]:
            missing.append(n)
        else:
            commits.setdefault(lines[0], []).append(n)
    wrong = {c: ns for c, ns in commits.items() if c != expected}
    if wrong:
        raise LadderError(f"model dir revision {sorted(wrong)} differs from the registry revision {expected}")
    if not commits:
        return False, "no Hugging Face download metadata in the model dir: revision not verifiable, files hashed only"
    if missing:
        return False, f"download metadata missing for {missing}: revision not verified for all files"
    return True, f"all {len(names)} hashed files have download metadata commit == registry revision"


def collect_model_provenance(model_dir: Path, expected_revision: str) -> ModelProvenance:
    """Hash the model inputs and check the snapshot revision. LadderError on a revision or LFS-etag mismatch."""
    paths = _input_files(model_dir)
    verified, reason = _check_revision(model_dir, [p.name for p in paths], expected_revision)
    files = []
    for p in paths:
        digest = sha256_file(p)
        lines = _hf_metadata(model_dir, p.name) or []
        etag = lines[1].strip('"') if len(lines) > 1 and len(lines[1].strip('"')) == 64 else None
        if etag is not None and etag != digest:
            raise LadderError(f"{p.name}: SHA-256 differs from the Hugging Face LFS etag (file modified or corrupt)")
        files.append(FileHash(name=p.name, sha256=digest, size_bytes=p.stat().st_size,
                              hub_etag_matches=None if etag is None else True))  # fmt: skip
    return ModelProvenance(files=files, revision_verified=verified, revision_check=reason)


class ArtefactRecord(BaseModel):
    """One produced file. `commands` are the tool command lines that made it, host paths shortened."""

    model_config = ConfigDict(extra="forbid")

    name: str
    quant: str
    imatrix_id: str = NO_IMATRIX
    imatrix_sha256: str | None = None
    imatrix_source: str | None = None
    sha256: str
    size_bytes: int
    commands: list[list[str]]
    tool_seconds: float | None = None
    warnings: list[str] = []
    load_check: str | None = None  # first output of a tiny llama-completion run: proves it loads, not quality
    load_check_command: list[str] | None = None  # command line of that run, host paths shortened
    load_check_prompt: str | None = None
    load_check_script: str | None = None  # script of the output (greek/latin/cjk/mixed/none): descriptive, never a gate
    load_check_build: str | None = None  # binary directory (CPU or CUDA build) and -ngl value of that run


class Manifest(BaseModel):
    """`runs/quant/manifest.json`: the artefacts of one base model and the toolchain that built them."""

    model_config = ConfigDict(extra="forbid")

    kind: str = "build manifest"
    label: str = LABEL
    model_id: str
    base_hf_repo: str
    base_revision: str
    licence_register_id: str
    llamacpp_tag: str
    llamacpp_commit: str
    llamacpp_commit_source: str
    convert_script_source: str
    tool_builds: dict[str, str]  # tool -> "CUDA build dir label" / reported commit
    python_gguf: str | None = None
    model_files: list[FileHash] = []  # safetensors, config.json, tokenizer files of the model dir actually converted
    revision_verified: bool = False  # True only when the model dir's HF download metadata commit == base_revision
    revision_check: str = ""  # reason for revision_verified (also when False)
    convert_script_sha256: str = ""  # convert_hf_to_gguf.py actually run
    llamacpp_source_archive_sha256: str | None = None
    llamacpp_source_check: str = ""  # "verified ..." or "SOURCE.txt note, not verified"
    tool_sha256: dict[str, str] = {}  # llama-quantize / -imatrix / -completion executables actually used
    converter_env: dict[str, str | bool | None] = {}  # python, torch, transformers, gguf, numpy, sentencepiece versions
    provenance_note: str | None = None  # set when the provenance fields were recomputed after the build
    sft_source: dict[str, Any] | None = None  # SFT export facts (A4), else None
    created: str
    artefacts: list[ArtefactRecord]

    def validate_complete(self) -> None:
        """Raise ValueError when an artefact or the model/converter provenance is incomplete."""
        for a in self.artefacts:
            if len(a.sha256) != 64 or a.size_bytes <= 0:
                raise ValueError(f"{a.name}: missing sha256 or size")
            if a.imatrix_id != NO_IMATRIX and not (a.imatrix_sha256 and a.imatrix_source):
                raise ValueError(f"{a.name}: imatrix variant without imatrix hash and source")
            if a.load_check is not None and not a.load_check_command:
                raise ValueError(f"{a.name}: load check without its command line")
        if not self.llamacpp_commit or not self.base_revision:
            raise ValueError("manifest needs the llama.cpp commit and the base revision")
        self._validate_provenance()

    def _validate_provenance(self) -> None:
        names = {f.name for f in self.model_files}
        if "config.json" not in names or not any(n.endswith(".safetensors") for n in names):
            raise ValueError("manifest needs SHA-256 of the model's safetensors and config.json")
        if any(len(f.sha256) != 64 or f.size_bytes <= 0 for f in self.model_files):
            raise ValueError("a model file has no valid sha256 or size")
        if len(self.convert_script_sha256) != 64:
            raise ValueError("manifest needs the SHA-256 of convert_hf_to_gguf.py")
        if not self.llamacpp_source_check or not self.tool_sha256 or not self.converter_env:
            raise ValueError("manifest needs llamacpp_source_check, tool_sha256 and converter_env")
        if any(len(h) != 64 for h in self.tool_sha256.values()):
            raise ValueError("a tool_sha256 entry is not a 64-hex SHA-256")
        if not self.revision_check:
            raise ValueError("manifest needs revision_check (why the revision is or is not verified)")


SCRIPT_RANGES = {
    "greek": ((0x0370, 0x03FF), (0x1F00, 0x1FFF)),
    "cjk": ((0x3040, 0x30FF), (0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xAC00, 0xD7AF)),
}


def detect_script(text: str) -> str:
    """Dominant script of the letters in `text`: greek, latin, cjk, mixed (no script above 80 %) or none.

    Descriptive only (recorded next to a load check); it is never used to pass or fail anything.
    """
    counts = {"greek": 0, "latin": 0, "cjk": 0}
    for ch in text:
        cp = ord(ch)
        if ch.isascii() and ch.isalpha() or 0xC0 <= cp <= 0x24F and ch.isalpha():
            counts["latin"] += 1
            continue
        for name, ranges in SCRIPT_RANGES.items():
            if any(lo <= cp <= hi for lo, hi in ranges):
                counts[name] += 1
    total = sum(counts.values())
    if total == 0:
        return "none"
    top = max(counts, key=lambda k: counts[k])
    return top if counts[top] / total >= 0.8 else "mixed"


def verify_source_archive(archive: Path, expected_sha256: str, member: str, script: Path) -> tuple[str | None, str]:
    """(archive sha256 or None, check text). Verified only if the archive hash equals the SOURCE.txt note AND the
    extracted converter script is byte-identical to `member` of the archive."""
    note = "SOURCE.txt note, not verified"
    if not Path(archive).is_file():
        return None, f"{note}: archive file not found"
    digest = sha256_file(archive)
    if digest != expected_sha256:
        return digest, f"{note}: archive SHA-256 differs from the SOURCE.txt note"
    with zipfile.ZipFile(archive) as z, z.open(member) as f:
        h = hashlib.sha256()
        while chunk := f.read(CHUNK):
            h.update(chunk)
    if h.hexdigest() != sha256_file(script):
        return digest, f"{note}: extracted convert_hf_to_gguf.py differs from the archive member"
    return (
        digest,
        "verified: archive SHA-256 equals the SOURCE.txt note and the converter script equals its archive member",
    )


def merge_manifests(old: Manifest | None, new: Manifest) -> Manifest:
    """`new` with the artefacts of `old` kept (by name; a rebuilt artefact replaces its old record).

    Refuses to merge manifests of another model, base revision or llama.cpp commit.
    """
    if old is None:
        return new
    for field in ("model_id", "base_revision", "llamacpp_commit"):
        if getattr(old, field) != getattr(new, field):
            raise ValueError(f"existing manifest has a different {field}: refusing to merge")
    kept = [a for a in old.artefacts if a.name not in {n.name for n in new.artefacts}]
    return new.model_copy(update={"artefacts": kept + list(new.artefacts)})
