"""Schema and loader for data/eval/sources.yaml (public Greek text sources, licence status per row).

Nothing here marks a source `approved` or a licence verified: a human does that after reading the official text.
Hugging Face sources must pin a commit sha (`revision`) and carry the SHA-256 of the file used; plain URL sources
need a SHA-256 only once fetched. Wikipedia text is evaluation/calibration only (`training_use: forbidden`).
"""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, model_validator

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_COMMIT = re.compile(r"^[0-9a-f]{40}$")

Use = Literal["calibration", "heldout_ppl", "sft_candidate"]
Status = Literal["candidate", "approved", "rejected"]
FetchStatus = Literal["fetched", "not_fetched"]
TrainingUse = Literal["forbidden", "undecided"]


class SourceRow(BaseModel):
    """One text source. `use` lists what the text may be used for in this repo's experiments."""

    model_config = ConfigDict(extra="forbid")

    id: str
    title: str
    domain: Literal["agro", "hr", "general"]
    publisher: str
    kind: Literal["hf_parquet", "url"]
    url: str
    licence: str
    licence_checked_on: date | None = None
    status: Status = "candidate"
    use: list[Use]
    training_use: TrainingUse = "undecided"
    fetch_status: FetchStatus = "not_fetched"
    fetched_on: date | None = None
    hf_repo: str | None = None
    revision: str | None = None  # HF commit sha
    file: str | None = None  # file name inside the HF repo
    sha256: str | None = None
    text_committed: bool = False  # text may be committed only if the licence permits; none so far
    notes: str = ""

    @model_validator(mode="after")
    def _consistent(self) -> SourceRow:
        """Pinned HF sources, sha256 once fetched, UNVERIFIED licence until a human checks, no text commits."""
        if self.kind == "hf_parquet":
            if not (self.hf_repo and self.file and self.revision and _COMMIT.match(self.revision)):
                raise ValueError(f"{self.id}: HF source needs hf_repo, file and a 40-hex commit sha `revision`")
            if not (self.sha256 and _SHA256.match(self.sha256)):
                raise ValueError(f"{self.id}: HF source needs the sha256 of the pinned file")
        if self.sha256 is not None and not _SHA256.match(self.sha256):
            raise ValueError(f"{self.id}: sha256 must be 64 lowercase hex characters")
        if self.fetch_status == "fetched" and not (self.sha256 and self.fetched_on):
            raise ValueError(f"{self.id}: fetched source needs sha256 and fetched_on")
        if self.licence_checked_on is None and self.licence != "UNVERIFIED":
            raise ValueError(f"{self.id}: a licence is UNVERIFIED until licence_checked_on is filled by a human")
        if self.status == "approved" and self.licence_checked_on is None:
            raise ValueError(f"{self.id}: status=approved needs licence_checked_on")
        if self.text_committed and self.licence == "UNVERIFIED":
            raise ValueError(f"{self.id}: text of an UNVERIFIED-licence source must not be committed")
        if "sft_candidate" in self.use and self.training_use == "forbidden":
            raise ValueError(f"{self.id}: use contains sft_candidate but training_use is forbidden")
        return self


class SourcesFile(BaseModel):
    """Whole file: unique ids."""

    model_config = ConfigDict(extra="forbid")

    sources: list[SourceRow]

    @model_validator(mode="after")
    def _unique(self) -> SourcesFile:
        ids = [s.id for s in self.sources]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate source ids")
        return self


def load_sources(path: Path) -> SourcesFile:
    """Parse and validate sources.yaml."""
    return SourcesFile.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
