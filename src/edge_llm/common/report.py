"""Result writer (JSON + Markdown) that refuses to write without the full metadata block.

Rule: docs/REPORTING.md. A field may be the explicit string 'unknown' (honest gap) but never missing/empty/None.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REQUIRED_FIELDS = (
    "device", "soc", "os", "runtime", "runtime_version", "model", "model_revision", "quant", "ctx",
    "threads", "prompt_length", "run_count", "date", "git_sha", "measurement_kind",
)  # fmt: skip
MAX_INLINE_LINES = 100  # longer results are linked, not repeated, in the Markdown file
MEASUREMENT_KINDS = ("phone", "desktop_proxy", "stub_backend", "vendor_reported")
KIND_LABELS = {
    "desktop_proxy": "desktop proxy, not a phone measurement",
    "stub_backend": "STUB BACKEND, not a measurement",
    "vendor_reported": "vendor-reported, not measured by us",
    "phone": "phone measurement",
}


class MetadataError(ValueError):
    """Raised when a report would be written with incomplete or inconsistent metadata."""


def validate_metadata(meta: dict[str, Any]) -> None:
    """Raise MetadataError listing every missing/empty required field or invalid measurement_kind."""
    missing = [k for k in REQUIRED_FIELDS if k not in meta or meta[k] is None or str(meta[k]).strip() == ""]
    if missing:
        raise MetadataError(f"missing metadata fields: {missing}")
    if meta["measurement_kind"] not in MEASUREMENT_KINDS:
        raise MetadataError(f"measurement_kind must be one of {MEASUREMENT_KINDS}")


def report_paths(base: Path) -> tuple[Path, Path]:
    """Return `<base>.json` and `<base>.md`, appending to the name so dots in it (`qwen3-0.6b`) survive.

    One trailing `.json` or `.md` (any case) on `base` is stripped first; `with_suffix` is not used because it
    would replace a dotted part of the name as if it were an extension.
    """
    base = Path(base)
    name = base.name
    if name.lower().endswith((".json", ".md")):
        name = name.rsplit(".", 1)[0]
    return base.with_name(name + ".json"), base.with_name(name + ".md")


def write_results(
    base_path: Path, results: dict[str, Any], metadata: dict[str, Any], caveats: list[str] | None = None
) -> tuple[Path, Path]:
    """Write `<base>.json` and `<base>.md`; return both paths. Nothing is written if validation fails.

    `source_results_file` is filled automatically with the JSON path. The kind label and caveats go at the top of
    the Markdown, not in a footnote.
    """
    validate_metadata(metadata)
    base = Path(base_path)
    json_path, md_path = report_paths(base)
    meta = dict(metadata, source_results_file=json_path.name)
    label = KIND_LABELS[meta["measurement_kind"]]
    all_caveats = [label.upper()] + list(caveats or [])
    payload = {"label": label, "metadata": meta, "caveats": all_caveats, "results": results}
    json_text = json.dumps(payload, indent=2, ensure_ascii=False, default=str)
    md_text = _render_md(payload)
    base.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json_text, encoding="utf-8")
    md_path.write_text(md_text, encoding="utf-8")
    return json_path, md_path


def _render_md(payload: dict[str, Any]) -> str:
    """Render caveats first, then metadata, then results: inline if short, otherwise a link to the JSON file."""
    lines = [f"# Report ({payload['label']})", "", "## Caveats", ""]
    lines += [f"- {c}" for c in payload["caveats"]]
    lines += ["", "## Metadata", "", "| field | value |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in payload["metadata"].items()]
    body = json.dumps(payload["results"], indent=2, ensure_ascii=False, default=str)
    lines += ["", "## Results", ""]
    if body.count("\n") < MAX_INLINE_LINES:
        lines += ["```json", body, "```", ""]
    else:
        name = payload["metadata"]["source_results_file"]
        lines += [f"Full results: [`{name}`]({name}) (key `results`).", ""]
    return "\n".join(lines)
