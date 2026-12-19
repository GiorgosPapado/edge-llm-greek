"""Greek text normalisation (clean-room): NFC, case fold, tonos/dialytika fold, final sigma, whitespace.

Greeklish (Greek written in Latin letters) is NOT transliterated: Latin text is passed through
(lower-cased and whitespace-collapsed). Whether Greeklish input is supported is open question Q5.
"""
from __future__ import annotations

import re
import unicodedata

_WS = re.compile(r"\s+")
_WORD = re.compile(r"\w+", re.UNICODE)
_GREEK_RANGES = ((0x0370, 0x03FF), (0x1F00, 0x1FFF))


def nfc(text: str) -> str:
    """Unicode NFC composition."""
    return unicodedata.normalize("NFC", text)


def fold_diacritics(text: str) -> str:
    """Remove all combining marks (tonos, dialytika, polytonic accents): 'άΐ' -> 'αι'."""
    decomposed = unicodedata.normalize("NFD", text)
    return unicodedata.normalize("NFC", "".join(c for c in decomposed if not unicodedata.combining(c)))


def fold_final_sigma(text: str) -> str:
    """Map final sigma to sigma so 'λόγος' and 'ΛΌΓΟΣ' (lower: 'λόγοσ') compare equal."""
    return text.replace("ς", "σ")


def normalize(text: str, fold_accents: bool = True) -> str:
    """Full normalisation: NFC, lower-case, optional accent fold, final sigma, whitespace collapse."""
    out = nfc(text).lower()
    if fold_accents:
        out = fold_diacritics(out)
    out = fold_final_sigma(out)
    return _WS.sub(" ", out).strip()


def tokenize(text: str) -> list[str]:
    """Normalise then split on \\w+ (the same tokeniser shape as the server BM25, but with accent folding)."""
    return _WORD.findall(normalize(text))


def is_greek_letter(ch: str) -> bool:
    """True for letters in the Greek and Greek Extended blocks."""
    cp = ord(ch)
    return ch.isalpha() and any(lo <= cp <= hi for lo, hi in _GREEK_RANGES)


def greek_ratio(text: str) -> float:
    """Share of Greek letters among all letters (0.0 when there are no letters). Used for the 0.9 output guard."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(is_greek_letter(c) for c in letters) / len(letters)


def detect_script(text: str) -> str:
    """Classify as 'greek', 'latin', 'mixed' or 'none' (>=0.9 one script). Greeklish counts as 'latin'."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return "none"
    g = greek_ratio(text)
    if g >= 0.9:
        return "greek"
    if g <= 0.1:
        return "latin"
    return "mixed"
