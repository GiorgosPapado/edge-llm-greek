"""Pins eval/key_fact_extras.py: digit variants, alternatives, echoed_in_question and coverage with/without echoed
facts (Greek, English, Greeklish). Pure. Run: pytest tests/unit/test_key_fact_extras.py
"""

import pytest

from edge_llm.eval import key_fact_extras as K


@pytest.mark.parametrize(
    ("fact", "expected"),
    [("25,5 κιλά", "25.5 κιλά"), ("25.5 kg", "25,5 kg"), ("1.000 φυτά", "1000 φυτά"), ("1000 fyta", "1.000 fyta"),
     ("kiwi", None)],
)  # fmt: skip
def test_digit_variants(fact, expected):
    got = K.digit_variants(fact)
    assert fact not in got
    assert (expected in got) if expected else got == []


def test_alternatives_found_when_the_fact_is_not():
    assert not K.fact_present_with_alternatives("1000 φυτά", "περίπου 1.000 φυτά")
    assert K.fact_present_with_alternatives("1000 φυτά", "περίπου 1.000 φυτά", ["1.000 φυτά"])
    assert K.fact_present_with_alternatives("kiwi", "Kiwi grows", [])


@pytest.mark.parametrize(
    ("fact", "question", "echoed"),
    [("κιουί", "Πού φυτεύεται το ΚΙΟΥΊ;", True), ("kiwi", "Where is kiwi planted?", True),
     ("kivi", "Pou fytevetai to kivi?", True), ("φερομόνη", "Πώς καταπολεμείται το έντομο;", False)],
)  # fmt: skip
def test_echoed_in_question(fact, question, echoed):
    assert K.echoed_in_question(fact, question) is echoed
    with pytest.raises(ValueError):
        K.echoed_in_question(" ", question)


def test_coverage_reports_with_and_without_echoed_facts():
    r = K.coverage_with_and_without_echoed("kiwi and 25.5 kg", "How much kiwi?", ["kiwi", "25,5 kg"],
                                           {"25,5 kg": ["25.5 kg"]})  # fmt: skip
    assert r == {"coverage_all": 1.0, "coverage_not_echoed": 1.0, "echoed_facts": 1}
    r = K.coverage_with_and_without_echoed("kiwi", "How much kiwi?", ["kiwi", "25.5 kg"])
    assert r["coverage_all"] == 0.5 and r["coverage_not_echoed"] == 0.0
    assert K.coverage_with_and_without_echoed("x", "kiwi?", ["kiwi"])["coverage_not_echoed"] is None
