"""Greek / English / Greeklish normalisation tests."""
import unicodedata

import pytest

from edge_llm.text.normalize import (
    detect_script,
    fold_diacritics,
    greek_ratio,
    normalize,
    tokenize,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Ελαιόλαδο", "ελαιολαδο"),  # Greek: tonos folded
        ("ΛΌΓΟΣ", "λογοσ"),  # Greek: upper-case final position -> sigma
        ("λόγος", "λογοσ"),  # Greek: final sigma folded, equal to the upper-case form
        ("ϊ  ΰ\tά", "ι υ α"),  # dialytika + whitespace collapse
        ("Olive  Oil", "olive oil"),  # English
        ("Pote prepei na psekasw tis elies?", "pote prepei na psekasw tis elies?"),  # Greeklish untouched
    ],
)
def test_normalize(raw, expected):
    """normalize handles Greek, English and Greeklish as documented."""
    assert normalize(raw) == expected


def test_nfd_and_nfc_inputs_match():
    """Decomposed and composed spellings normalise identically."""
    comp = "ά"
    decomp = unicodedata.normalize("NFD", comp)
    assert comp != decomp and normalize(comp) == normalize(decomp) == "α"


def test_fold_keeps_base_letters_and_is_idempotent():
    """Folding is idempotent and leaves unaccented text alone."""
    s = "Καλημέρα κόσμε"
    assert fold_diacritics(fold_diacritics(s)) == fold_diacritics(s)
    assert fold_diacritics("abc") == "abc"


def test_tokenize_greek_english_greeklish():
    """Tokens are folded words; punctuation dropped."""
    assert tokenize("Το ελαιόλαδο, ΟΚ!") == ["το", "ελαιολαδο", "οκ"]
    assert tokenize("Olive-oil 2024") == ["olive", "oil", "2024"]
    assert tokenize("kalimera kosme") == ["kalimera", "kosme"]


def test_greek_ratio_and_script():
    """Script detection: Greek, English, Greeklish (latin), mixed, none."""
    assert detect_script("Ο ελαιώνας ποτίζεται") == "greek"
    assert detect_script("The olive grove is watered") == "latin"
    assert detect_script("o elaionas potizetai") == "latin"  # Greeklish is Latin script
    assert detect_script("ελαιώνας olive grove") == "mixed"
    assert detect_script("1234 !?") == "none"
    assert greek_ratio("") == 0.0
    assert greek_ratio("αβγ abc") == 0.5


def test_greeklish_is_not_transliterated():
    """Documented limitation (Q5): Greeklish and Greek spellings of the same word do not match."""
    assert normalize("elaiolado") != normalize("ελαιόλαδο")
