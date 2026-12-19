"""Pins that tests/fixtures/conformance/greeklish.json (the vectors the Dart Greeklish port is tested against) is not
stale: it must equal what generate_greeklish.py produces from the current Python engine and fixtures. Pure: no weights,
network or phone. Run: pytest tests/unit/test_greeklish_conformance.py. Regenerate on purpose with
`python tests/fixtures/conformance/generate_greeklish.py`.
"""

import importlib.util
import json
from pathlib import Path

CONF = Path(__file__).resolve().parents[1] / "fixtures" / "conformance"


def _generator():
    spec = importlib.util.spec_from_file_location("conformance_generate_greeklish", CONF / "generate_greeklish.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_greeklish_conformance_file_is_not_stale():
    stored = json.loads((CONF / "greeklish.json").read_text(encoding="utf-8"))
    built = json.loads(json.dumps(_generator().build()))
    for section, expected in built.items():
        msg = f"greeklish.json section {section!r} drifted: rerun generate_greeklish.py on purpose"
        assert stored[section] == expected, msg
    assert set(stored) == set(built)


def test_greeklish_conformance_covers_every_language_and_enough_cases():
    stored = json.loads((CONF / "greeklish.json").read_text(encoding="utf-8"))
    cases = stored["process"]
    assert len(cases) >= 150, "need at least 150 process cases"
    assert {c["detection"]["language"] for c in cases} >= {"greek", "english", "greeklish"}
    assert any("\ud800" in c["in"] for c in cases), "malformed-Unicode (lone surrogate) case missing"
