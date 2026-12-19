"""Greeklish detection, candidates, vocabulary resolution and fixtures. Offline; no weights."""
import importlib.util
import json
import unicodedata
from pathlib import Path

import pytest

from edge_llm.text.greeklish import (
    Vocabulary,
    detect,
    process,
    sanitize,
    to_greek_candidates,
)
from edge_llm.text.normalize import normalize

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "data" / "eval" / "greeklish_fixtures.jsonl"

VOCAB = Vocabulary.from_texts(
    [
        "Πότε πρέπει να ψεκάσω τις ελιές μου;",
        "Ποια φάρμακα επιτρέπονται για τον περονόσπορο της αμπέλου",
        "Πόσο νερό χρειάζονται οι ντομάτες στο θερμοκήπιο",
        "Ο δάκος της ελιάς το καλοκαίρι",
        "ο ΕΛΓΑ αποζημιώνει μετά από χαλάζι",
    ]
)


def _best(word, vocab=VOCAB):
    return to_greek_candidates(word, vocab)[0]


# ---- Greeklish: resolution, schemes, ambiguity -------------------------------------------------------------


@pytest.mark.parametrize(
    ("latin", "greek"),
    [
        ("elies", "ελιές"),  # phonetic, missing accent
        ("psekaso", "ψεκάσω"),  # o -> ω by vocabulary
        ("ELIES", "ελιές"),  # upper case
        ("domates", "ντομάτες"),  # d -> ντ
        ("ntomates", "ντομάτες"),  # nt digraph
        ("8ermokipio", "θερμοκήπιο"),  # visual 8 = θ, i -> η
        ("thermokhpio", "θερμοκήπιο"),  # h = η
        ("3lies", "ελιές"),  # visual 3 = ε
        ("kalokairi", "καλοκαίρι"),  # ai -> αι
        ("kalokeri", "καλοκαίρι"),  # e -> αι
        ("xalazi", "χαλάζι"),  # x = χ
        ("chalazi", "χαλάζι"),  # ch = χ
        ("ELGA", "ΕΛΓΑ".lower()),  # acronym
    ],
)
def test_vocabulary_resolution(latin, greek):
    """Vocabulary scoring picks the right reading; display form keeps accents from the corpus."""
    cand = _best(latin)
    assert cand.match == "exact"
    assert normalize(cand.text) == normalize(greek)


def test_accents_come_from_vocabulary_display_form():
    """Output carries the corpus accent form, never an accent-stripped one."""
    assert _best("elies").text == "ελιές"
    assert unicodedata.normalize("NFC", _best("psekaso").text) == "ψεκάσω"


def test_ambiguous_letters_give_several_candidates():
    """h/i/o/e/v/w are not forced to one guess."""
    texts = {c.text for c in to_greek_candidates("i", None, limit=8)}
    assert {"ι", "η", "υ", "ει", "οι"} <= texts
    assert {"ο", "ω"} <= {c.text for c in to_greek_candidates("o", None)}
    assert {"β", "υ"} <= {c.text for c in to_greek_candidates("v", None)}
    assert {"ε", "αι"} <= {c.text for c in to_greek_candidates("e", None)}
    assert {"ω", "υ"} <= {c.text for c in to_greek_candidates("w", None)}
    assert {"η", "χ"} <= {c.text for c in to_greek_candidates("h", None)}


def test_digraphs_are_preferred_without_vocabulary():
    """th/ps/ks/ch/ou/ei read as one Greek letter or digraph by prior."""
    assert to_greek_candidates("th", None)[0].text == "θ"
    assert to_greek_candidates("psari", None)[0].text.startswith("ψ")
    assert to_greek_candidates("ksenos", None)[0].text.startswith("ξ")
    assert to_greek_candidates("chorio", None)[0].text.startswith("χ")
    assert to_greek_candidates("mou", None)[0].text == "μου"
    assert to_greek_candidates("telos", None)[0].text == "τελος"  # final sigma


def test_typos_resolve_by_edit_distance_one():
    """One dropped, doubled or swapped letter still resolves when the word has 4+ letters."""
    for typo in ("eliess", "eiles", "kkalokairi", "kalokiari"):
        cand = _best(typo)
        assert normalize(cand.text) in {"ελιεσ", "καλοκαιρι"}, typo
        assert cand.match == "fuzzy" or normalize(cand.text) == "καλοκαιρι"


def test_candidates_never_empty_and_bounded():
    """Unknown words still give readings; limit is respected."""
    cands = to_greek_candidates("zzqxjwv", VOCAB, limit=5)
    assert 1 <= len(cands) <= 5
    assert to_greek_candidates("", VOCAB) == []


# ---- Detection ---------------------------------------------------------------------------------------------


def test_detect_greek():
    """Greek script: language greek, confidence 1."""
    d = detect("Πότε κλαδεύουμε τις ελιές;")
    assert (d.language, d.script, d.confidence, d.ambiguous) == ("greek", "greek", 1.0, False)


def test_detect_english():
    """English questions are detected as English with confidence."""
    d = detect("When should I prune my olive trees?")
    assert d.language == "english" and d.script == "latin"
    assert d.confidence >= 0.8 and not d.ambiguous


def test_detect_greeklish_with_and_without_vocabulary():
    """Greeklish is detected from function words and suffixes alone, and more strongly with a vocabulary."""
    q = "pote prepei na psekaso tis elies mou"
    plain, scored = detect(q), detect(q, VOCAB)
    assert plain.language == scored.language == "greeklish"
    assert scored.confidence >= plain.confidence >= 0.8


def test_detect_unknown_reports_low_confidence_instead_of_guessing():
    """A single token with no evidence carries no evidence: confidence 0.5, flagged ambiguous."""
    d = detect("zorbas")
    assert d.language == "unknown" and d.confidence == 0.5 and d.ambiguous


def test_detect_no_letters():
    """Digits and punctuation only."""
    assert detect("123 ?!").language == "none"
    assert detect("").language == "none"


def test_detect_mixed_script_greek_with_english_loanword():
    """Greek sentence with an English word stays Greek."""
    d = detect("Πώς ρυθμίζω το spray για τα ζιζάνια;")
    assert d.language == "greek" and d.script == "mixed"


def test_detect_mixed_script_greeklish():
    """Greek and Latin words in one question, Latin ones Greeklish."""
    d = detect("Πότε prepei na psekaso tis ελιές;")
    assert d.script == "mixed" and d.language == "greeklish"


# ---- process(): originals, English, ambiguity --------------------------------------------------------------


def test_process_greeklish_keeps_original_and_converts_for_matching():
    """Original verbatim; matching copy is Greek; punctuation kept in converted_text."""
    q = "Pote prepei na psekaso tis elies mou?"
    r = process(q, VOCAB)
    assert r.original == q
    assert r.detection.language == "greeklish"
    assert r.converted_text.endswith("?")
    assert "ελιές" in r.converted_text and "ψεκάσω" in r.converted_text
    assert r.matching_text == normalize(r.converted_text)
    assert "ελιεσ" in r.matching_text.split()
    assert not r.detection.ambiguous and len(r.matching_texts) == 1


def test_process_english_is_never_transliterated():
    """English passes through unchanged, including words that look like Greeklish."""
    q = "How often should the tractor spray the olive trees in spring?"
    r = process(q, VOCAB)
    assert r.detection.language == "english"
    assert r.converted_text == q
    assert r.matching_text == normalize(q)
    assert all(not any("α" <= c <= "ω" for c in w.best) for w in r.words)


def test_process_english_loanword_inside_greeklish_is_kept():
    """spray / GPS / app stay Latin in a Greeklish question."""
    r = process("pws rythmizw to spray me to GPS tou kthmatos", VOCAB)
    kinds = {w.original: w.kind for w in r.words}
    assert kinds["spray"] == "english" and kinds["GPS"] == "english"
    assert "spray" in r.converted_text and "GPS" in r.converted_text


def test_process_ambiguous_returns_both_variants():
    """When detection is ambiguous the caller gets pass-through and converted copies, not a forced guess."""
    r = process("elies", None)
    assert r.detection.ambiguous
    assert len(r.matching_texts) == 2
    assert set(r.matching_texts) == {"elies", "ελιεσ"}


def test_process_short_ambiguous_function_words_convert_inside_greeklish():
    """to / i / ti are shared with English but convert in a Greeklish question."""
    r = process("pote ginetai to mpoliasma", VOCAB)
    assert r.words[2].original == "to" and r.words[2].best == "το"


def test_process_greek_input_passes_through_with_accents():
    """Greek in, Greek out: accents untouched in converted_text, matching copy folded."""
    q = "Πότε ανθίζουν οι αμυγδαλιές;"
    r = process(q, VOCAB)
    assert r.converted_text == q
    assert r.matching_text == normalize(q)
    assert r.detection.language == "greek"


def test_process_mixed_script_word_and_homoglyph_style():
    """Greek letters inside a Latin word are kept; the Latin part is resolved."""
    r = process("pote ψεκάσω tis ελιεs mou", VOCAB)
    assert "ελιές" in r.converted_text and "ψεκάσω" in r.converted_text
    assert r.detection.script == "mixed"


def test_process_diacritics_on_latin_letters():
    """Accented Latin vowels (é, ó) are folded for matching only; original untouched."""
    q = "Póte prépei na psekáso tis eliés"
    r = process(q, VOCAB)
    assert r.original == q
    assert "ελιές" in r.converted_text and "ψεκάσω" in r.converted_text


def test_process_uppercase_and_punctuation():
    """Upper case and heavy punctuation do not break tokenisation."""
    r = process("POTE PREPEI NA PSEKASO TIS ELIES!!! (MOU)", VOCAB)
    assert "ελιές" in r.converted_text
    assert r.converted_text.endswith("!!! (μου)") or r.converted_text.endswith("!!! (μου)".replace("μου", "μου"))


def test_process_typo_in_sentence():
    """A typo in one word does not stop the rest, and the typo word is fuzzily resolved."""
    r = process("pote prepei na psekaso tis eliess mou", VOCAB)
    assert normalize(r.words[5].best) == "ελιεσ" and r.words[5].resolved


def test_process_visual_digits_scheme():
    """8 and 3 inside Latin words are visual letters; plain numbers stay numbers."""
    r = process("8ermokipio 3 poso nero 12", VOCAB)
    assert normalize(r.words[0].best) == "θερμοκηπιο"
    assert r.words[-1].best == "12" and r.words[-1].kind == "other"


# ---- Malformed Unicode -------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad",
    [
        "pote prepei na psekaso tis elies\x00",
        "pote prepei na ps​ekaso tis elies",
        "pote prepei � na psekaso tis elies",
        "pote prepei na psekaso tis elies \ud83d",
        "pote prepei na psekaso tis elies ́",
        "́́ pote prepei na psekaso tis elies",
        "pote prepei na psekaso tis eliés",  # decomposed accent
    ],
)
def test_malformed_unicode_never_raises_and_still_resolves(bad):
    """Control chars, zero-width, replacement char, lone surrogate, stray combining marks."""
    r = process(bad, VOCAB)
    assert r.original == bad
    assert "ελιές" in r.converted_text
    assert r.detection.language == "greeklish"


def test_sanitize_drops_or_blanks_and_keeps_greek_accents():
    """Cf dropped, Cc/Cs/FFFD blanked, Latin diacritics reduced, Greek accents kept."""
    assert sanitize("a​b") == "ab"
    assert sanitize("a\x00b") == "a b"
    assert sanitize("a\ud800b") == "a b"
    assert sanitize("é") == "e"
    assert sanitize("ά") == "ά"


def test_empty_and_whitespace_only():
    """No tokens, no crash."""
    for t in ("", "   ", "\n\t"):
        r = process(t, VOCAB)
        assert r.original == t and r.words == () and r.detection.language == "none"


# ---- Vocabulary --------------------------------------------------------------------------------------------


def test_vocabulary_keys_and_display():
    """Accent-, case- and final-sigma-insensitive keys; most frequent accented surface form."""
    v = Vocabulary(["ελιές", "ελιές", "ΕΛΙΕΣ", "ελιάς"])
    assert "ελιεσ" in v and v.freq("ελιεσ") == 3
    assert v.display("ελιεσ") == "ελιές"
    assert len(Vocabulary([])) == 0


def test_vocabulary_from_texts_ignores_latin_tokens():
    """Only Greek-script tokens enter the vocabulary."""
    v = Vocabulary.from_texts(["Το spray του τρακτέρ 2024"])
    assert "spray" not in v and "τρακτερ" in v


# ---- Fixtures ----------------------------------------------------------------------------------------------


def _load_fixtures():
    return [json.loads(line) for line in FIXTURES.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_fixture_file_size_and_coverage():
    """>= 200 Greeklish questions, several schemes, Greek and English controls, malformed and typo cases."""
    rows = _load_fixtures()
    gl = [r for r in rows if r["kind"] == "greeklish"]
    assert len(gl) >= 200
    assert {"phonetic", "visual", "latin", "mixed", "typo", "accented"} <= {r["scheme"] for r in gl}
    assert {r["kind"] for r in rows} == {"greeklish", "greek", "english"}
    assert any(r["malformed"] for r in gl) and any(r["has_typo"] for r in gl)
    assert any(any("α" <= c <= "ω" for c in r["text"]) and any("a" <= c <= "z" for c in r["text"]) for r in gl)
    assert len({r["id"] for r in rows}) == len(rows)


def test_fixture_file_matches_generator():
    """The committed file is exactly what tools/make_greeklish_fixtures.py produces for its default seed."""
    spec = importlib.util.spec_from_file_location("make_fx", ROOT / "tools" / "make_greeklish_fixtures.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    expected = [json.loads(mod.dump_line(r)) for r in mod.build(20261203)]
    assert _load_fixtures() == expected


def test_fixtures_process_without_error_and_controls_unchanged():
    """Every fixture runs through process(); Greek and English controls are never altered."""
    for r in _load_fixtures():
        res = process(r["text"], VOCAB)
        assert res.original == r["text"]
        if r["kind"] in ("greek", "english"):
            assert res.matching_text == normalize(sanitize(r["text"])), r["id"]
