"""Licence rows with and without derived_from / training_data; the committed register stays unverified."""

from pathlib import Path

import pytest
import yaml

from edge_llm.licences.register import LicenceRow, load_register

ROOT = Path(__file__).resolve().parents[2]


def row(**kw):
    """Valid unverified row with overrides."""
    base = dict(id="m", name="M", kind="llm", licence_id="Apache-2.0 (reported)")
    base.update(kw)
    return LicenceRow(**base)


def test_row_without_derived_fields_defaults_to_none():
    """Existing rows stay valid: both fields are optional."""
    r = row()
    assert r.derived_from is None and r.training_data is None


def test_row_with_derived_fields():
    """A derived artefact records its base row and training data; it stays unverified and not shippable."""
    r = row(id="q4", derived_from="base", training_data="invented corpus v0")
    assert (r.derived_from, r.training_data) == ("base", "invented corpus v0")
    assert r.status == "unverified" and r.ship_candidate is False


def write_register(tmp_path: Path, rows: list[dict]) -> Path:
    """Write a small register file."""
    p = tmp_path / "reg.yaml"
    p.write_text(yaml.safe_dump({"rows": rows}, allow_unicode=True), encoding="utf-8")
    return p


def base_row(rid: str, **kw) -> dict:
    """Plain YAML row."""
    return dict(id=rid, name=rid, kind="llm", licence_id="x (reported)", **kw)


def test_load_accepts_derived_pointing_at_existing_row(tmp_path):
    """Rows with and without derived_from load together."""
    p = write_register(tmp_path, [base_row("base"), base_row("own-q4", derived_from="base", training_data="none")])
    rows = {r.id: r for r in load_register(p)}
    assert rows["own-q4"].derived_from == "base" and rows["base"].derived_from is None


def test_load_rejects_derived_from_unknown_row(tmp_path):
    """A dangling derived_from is an error."""
    p = write_register(tmp_path, [base_row("own-q4", derived_from="missing")])
    with pytest.raises(ValueError, match="unknown row id"):
        load_register(p)


@pytest.mark.parametrize("text", ["Ελληνικό σώμα κειμένων v0", "invented corpus v0", "elliniko soma keimenon v0"])
def test_training_data_is_free_text_in_any_script(text):
    """Greek, English and Greeklish descriptions are stored verbatim."""
    assert row(training_data=text).training_data == text


def test_derived_from_own_id_is_rejected():
    """A row cannot be derived from itself."""
    with pytest.raises(ValueError, match="itself"):
        row(id="loop", derived_from="loop")


def test_committed_register_loads_and_no_row_is_verified():
    """The committed register loads with the extended schema and, as of this change, no row is `verified`.

    Pins the current state: a human verifying a row later must update this test on purpose.
    """
    rows = load_register(ROOT / "data/registry/licences.yaml")
    assert rows
    verified = [r.id for r in rows if r.status == "verified"]
    assert not verified, f"rows now verified (update this test deliberately): {verified}"
