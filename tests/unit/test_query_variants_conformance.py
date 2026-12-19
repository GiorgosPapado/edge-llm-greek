"""Pins that tests/fixtures/conformance/query_variants.json (what the Dart `retrievalVariants` must reproduce) is not
stale: it must equal what generate_query_variants.py builds from the Python port in tools/gate_calibration.py, and it
must cover Greek, informal Greek, English and Greeklish. Pure: no weights or network.
Run: pytest tests/unit/test_query_variants_conformance.py. Regenerate on purpose with
`python tests/fixtures/conformance/generate_query_variants.py`.
"""
import importlib.util
import json
from pathlib import Path

CONF = Path(__file__).resolve().parents[1] / "fixtures" / "conformance"


def _generator():
    spec = importlib.util.spec_from_file_location("conformance_generate_query_variants",
                                                  CONF / "generate_query_variants.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_query_variants_file_is_not_stale():
    stored = json.loads((CONF / "query_variants.json").read_text(encoding="utf-8"))
    built = json.loads(json.dumps(_generator().build()))
    assert stored == built, "query_variants.json drifted: rerun generate_query_variants.py on purpose"


def test_query_variants_cover_every_script_and_the_known_informal_greek_question():
    cases = {c["in"]: c["variants"] for c in json.loads((CONF / "query_variants.json").read_text("utf-8"))["cases"]}
    assert "ποια η πρωτευουσα τησ γαλλιασ" in cases  # informal Greek: retrieved as typed, one variant
    assert cases["ποια η πρωτευουσα τησ γαλλιασ"] == ["ποια η πρωτευουσα τησ γαλλιασ"]
    assert cases["How to control the olive fly?"] == ["How to control the olive fly?"]  # English unchanged
    assert cases["psekasmos elias"] == ["ψεκασμος ελιάς", "psekasmos elias"]  # Greeklish: converted, then original
    assert cases[""] == [] and cases["   "] == []
