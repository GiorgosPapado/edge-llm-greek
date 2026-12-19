"""Licence register: schema, validation, staleness check and Markdown rendering.

Nothing is ever marked verified by code. A row is `verified` only if a human filled
`verified_on`, a real `source_url` and a `verifier` after reading the official text.
"""
from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, model_validator

PLACEHOLDER_PREFIX = "PLACEHOLDER"
MAX_AGE_DAYS = 90

Kind = Literal["llm", "embedder", "reranker", "judge", "runtime", "vendor_number", "corpus"]
Commercial = Literal["yes", "no", "conditional", "unknown"]
Status = Literal["unverified", "verified"]
Decision = Literal["candidate", "excluded", "deprioritised", "background"]


def is_placeholder(value: str | None) -> bool:
    """True when a URL/field is missing or still a PLACEHOLDER marker."""
    return value is None or not value.strip() or value.strip().upper().startswith(PLACEHOLDER_PREFIX)


class LicenceRow(BaseModel):
    """One register row. `*_reported` fields are leads, not facts."""

    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    kind: Kind
    params: str | None = None
    file_size_per_quant: dict[str, float] = {}  # quant -> GB, empty until measured
    licence_id: str  # as reported, free text until verified
    commercial_ok: Commercial = "unknown"
    obligations: list[str] = []  # attribution, notice, naming, AUP, MAU
    redistribution_ok: Commercial = "unknown"
    status: Status = "unverified"
    decision: Decision = "candidate"
    ship_candidate: bool = False
    verified_on: date | None = None
    source_url: str | None = None
    verifier: str | None = None
    notes: str = ""
    # Derived artefacts (own quants, merged SFT models): the register row id of the base model, and what trained it.
    derived_from: str | None = None
    training_data: str | None = None

    @model_validator(mode="after")
    def _status_consistency(self) -> LicenceRow:
        """`verified` needs date+URL+verifier; `unverified` must not carry a verified_on date."""
        if self.status == "verified":
            if self.verified_on is None or is_placeholder(self.source_url) or not self.verifier:
                raise ValueError(f"{self.id}: status=verified needs verified_on, a real source_url and verifier")
        elif self.verified_on is not None:
            raise ValueError(f"{self.id}: status=unverified must not set verified_on")
        if self.derived_from is not None and self.derived_from == self.id:
            raise ValueError(f"{self.id}: derived_from must not point at the row itself")
        return self


def load_register(path: Path) -> list[LicenceRow]:
    """Load and schema-validate the YAML register; duplicate ids are rejected."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    rows = [LicenceRow(**r) for r in data["rows"]]
    ids = [r.id for r in rows]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise ValueError(f"duplicate ids: {dupes}")
    unknown = sorted({f"{r.id}->{r.derived_from}" for r in rows if r.derived_from and r.derived_from not in ids})
    if unknown:
        raise ValueError(f"derived_from references an unknown row id: {unknown}")
    return rows


def check_ship_candidates(rows: list[LicenceRow], today: date, max_age_days: int = MAX_AGE_DAYS) -> list[str]:
    """Return error strings for ship candidates that are unverified, undated, without URL, stale or non-commercial."""
    errors: list[str] = []
    for r in rows:
        if not r.ship_candidate:
            continue
        if r.status != "verified":
            errors.append(f"{r.id}: ship_candidate but status={r.status}")
        if r.verified_on is None:
            errors.append(f"{r.id}: ship_candidate without verified_on")
        elif today - r.verified_on > timedelta(days=max_age_days):
            errors.append(f"{r.id}: verified_on {r.verified_on} is older than {max_age_days} days")
        elif r.verified_on > today:
            errors.append(f"{r.id}: verified_on {r.verified_on} is in the future")
        if is_placeholder(r.source_url):
            errors.append(f"{r.id}: ship_candidate without a real source_url")
        if r.commercial_ok in ("no", "unknown"):
            errors.append(f"{r.id}: ship_candidate but commercial_ok={r.commercial_ok}")
    return errors


def render_markdown(rows: list[LicenceRow]) -> str:
    """Render the register as Markdown (generated; do not edit by hand)."""
    n_unv = sum(r.status == "unverified" for r in rows)
    lines = [
        "# Licence register",
        "",
        "Generated from `data/registry/licences.yaml` by `make licences`. Do not edit by hand.",
        "",
        f"Rows: {len(rows)}; unverified: {n_unv}. Values below are REPORTED LEADS from the plan, "
        "not checked against official text. An AI agent's reading of a primary text is evidence in a row's notes, "
        "not verification.",
        "",
        "How the owner confirms a row: read the official text, then in `data/registry/licences.yaml` set `status: "
        "verified`, `verified_on` and `verifier` (your own name); a human confirms, code never does.",
        "",
        "| id | kind | params | licence (reported) | commercial_ok | decision | status | ship | verified_on | source |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r.id} | {r.kind} | {r.params or '?'} | {r.licence_id} | {r.commercial_ok} | {r.decision} "
            f"| {r.status.upper()} | {'yes' if r.ship_candidate else 'no'} | {r.verified_on or '-'} "
            f"| {r.source_url or 'PLACEHOLDER'} |"
        )
    lines += ["", "## Notes", ""]
    lines += [f"- **{r.id}**: {r.notes}" for r in rows if r.notes]
    return "\n".join(lines) + "\n"
