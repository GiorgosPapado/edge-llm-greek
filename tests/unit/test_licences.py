"""Licence register: schema accept/reject, staleness, committed register stays honest."""
from datetime import date, timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from edge_llm.cli import main
from edge_llm.licences.register import LicenceRow, check_ship_candidates, load_register, render_markdown

ROOT = Path(__file__).resolve().parents[2]
TODAY = date(2026, 12, 3)


def row(**kw):
    """Build a row with defaults that are valid when unverified."""
    base = dict(id="m", name="M", kind="llm", licence_id="Apache-2.0 (reported)")
    base.update(kw)
    return LicenceRow(**base)


def verified(**kw):
    """Build a fully verified row (synthetic test data only)."""
    return row(status="verified", verified_on=TODAY, source_url="https://example.invalid/LICENSE",
               verifier="tester", commercial_ok="yes", **kw)


def test_accepts_unverified_with_placeholder():
    """Unverified rows with placeholder URLs are valid and not flagged unless shipping."""
    r = row(source_url="PLACEHOLDER: later")
    assert check_ship_candidates([r], TODAY) == []


def test_rejects_verified_without_url_or_verifier():
    """status=verified requires date, real URL and verifier."""
    with pytest.raises(ValidationError):
        row(status="verified", verified_on=TODAY, source_url="PLACEHOLDER", verifier="x")
    with pytest.raises(ValidationError):
        row(status="verified", verified_on=TODAY, source_url="https://e.invalid")


def test_rejects_unverified_with_date_and_unknown_fields():
    """An unverified row must not claim a verification date; unknown keys are errors."""
    with pytest.raises(ValidationError):
        row(verified_on=TODAY)
    with pytest.raises(ValidationError):
        row(surprise=1)


def test_ship_candidate_unverified_fails():
    """A shipped candidate that is only a lead fails the check."""
    errs = check_ship_candidates([row(ship_candidate=True)], TODAY)
    assert any("status=unverified" in e for e in errs) and any("verified_on" in e for e in errs)


def test_ship_candidate_staleness_boundary():
    """90 days old passes, 91 days fails."""
    ok = verified(ship_candidate=True)
    ok = ok.model_copy(update={"verified_on": TODAY - timedelta(days=90)})
    assert check_ship_candidates([ok], TODAY) == []
    old = ok.model_copy(update={"verified_on": TODAY - timedelta(days=91)})
    assert any("older than 90" in e for e in check_ship_candidates([old], TODAY))


def test_ship_candidate_non_commercial_fails():
    """commercial_ok=no cannot ship even when verified."""
    r = verified(ship_candidate=True).model_copy(update={"commercial_ok": "no"})
    assert any("commercial_ok" in e for e in check_ship_candidates([r], TODAY))


#: Rows a HUMAN has verified (register rule). Empty: the 2026-12-04 AI-agent reading of five primary texts is recorded
#: in those rows' notes but does not verify them. The owner extends this set in the same change that sets
#: status/verified_on/verifier with their own name.
VERIFIED_IDS: set[str] = set()


def test_committed_register_verified_rows_are_exactly_the_human_verified_ones_and_none_ships():
    """Guard: only human-verified rows are verified (none yet); nothing ships."""
    rows = load_register(ROOT / "data/registry/licences.yaml")
    assert len(rows) >= 27
    verified = {r.id for r in rows if r.status == "verified"}
    drift = f"extra={verified - VERIFIED_IDS}, missing={VERIFIED_IDS - verified}"
    assert verified == VERIFIED_IDS, f"verified rows drifted: {drift}"
    assert not [r.id for r in rows if r.ship_candidate], "no row may be a ship candidate yet"
    assert check_ship_candidates(rows, date.today()) == []
    assert {"tiny-aya", "gemma-4-e2b", "llama-krikri-8b"} <= {r.id for r in rows}


def test_render_markdown_flags_unverified():
    """Rendered table shows UNVERIFIED and the placeholder source."""
    md = render_markdown([row()])
    assert "UNVERIFIED" in md and "PLACEHOLDER" in md


def test_cli_licences_ok_and_fails(tmp_path):
    """make licences: exit 0 on the committed register, exit 1 when a ship candidate is unverified."""
    out = tmp_path / "out.md"
    assert main(["licences", "--out", str(out)]) == 0 and out.exists()
    bad = tmp_path / "bad.yaml"
    bad.write_text("rows:\n  - {id: x, name: X, kind: llm, licence_id: L, ship_candidate: true}\n", encoding="utf-8")
    assert main(["licences", "--register", str(bad), "--out", str(out)]) == 1


def test_devices_yaml_has_three_placeholder_tiers():
    """devices.yaml lists tiers A/B/C, all still placeholders (owner has not answered Q1)."""
    import yaml

    data = yaml.safe_load((ROOT / "data/registry/devices.yaml").read_text(encoding="utf-8"))
    assert [t["tier"] for t in data["tiers"]] == ["A", "B", "C"]
    assert all(t["soc"] == "TBD" and t["ownership"] == "tbd" for t in data["tiers"])


def test_eval_sources_template_has_no_approved_source():
    """sources.yaml is a template: nothing is approved and every licence is still UNVERIFIED."""
    import yaml

    data = yaml.safe_load((ROOT / "data/eval/sources.yaml").read_text(encoding="utf-8"))
    assert all(s["status"] == "candidate" and s["licence"] == "UNVERIFIED" for s in data["sources"])


def test_every_imatrix_row_names_its_calibration_corpus():
    """The calibration text is a second input of an imatrix build: its corpus row must be named in the row."""
    rows = [r for r in load_register(ROOT / "data/registry/licences.yaml") if "imatrix" in r.id]
    assert {"own-quants-qwen3-0.6b-imatrix-greek", "own-quants-qwen3-1.7b-imatrix-greek"} <= {r.id for r in rows}
    for r in rows:
        assert "corpus-greek-wikipedia-elwiki-20231101" in str(r.model_dump()), f"{r.id} does not name its corpus"
