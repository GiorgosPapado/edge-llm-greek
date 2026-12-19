"""Task-eval-local answer-quality scoring (added after the ML-systems review of the first C4c dev run). Pure.

The shared scorers (`eval.refusal_metrics`, `eval.answer_metrics`, `rag.guards`) keep their behaviour: other code uses
them. Everything new lives here and is combined in `task_eval.score_answer`:

  * key facts with numbers normalised both ways (`35` <-> `τριάντα πέντε`, `80%` <-> `ογδόντα τοις εκατό`, `1:8` <->
    `ένα προς οκτώ`, `6,5` <-> `έξι και μισό`, unit synonyms) on top of accent / case / final-sigma folding;
  * answer-quality flags: strict refusal (the exact not-found sentence), empty answer, disclaimer-only answer, prompt
    echo (the answer repeats the instruction text), passage copy or listing (the answer reproduces a whole retrieved
    passage verbatim or lists two or more of them), and the derived `echo`, `failed` and `valid`;
  * additive columns (scorer version 2): near-verbatim sentence copy, disclaimer present, `copy_any` and
    `failed_excl_copy`. `failed`, `echo` and `valid` keep their meaning: freeze rule v2 reads them.

Known gap: Greeklish number words (`triánta pénte`) are not converted; Greeklish digits are. A Greeklish answer
fails the Greek-script floor anyway, so it is never a freeze candidate.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Sequence
from typing import Any

from edge_llm.eval.answer_metrics import fact_present
from edge_llm.rag.prompt import ADVICE_DISCLAIMER, CONTEXT_CLOSE, CONTEXT_OPEN, NOT_FOUND_SENTENCE, system_message
from edge_llm.text.normalize import normalize, tokenize

ECHO_NGRAM = 6  # an answer sharing this many consecutive words with the instruction text is a prompt echo
COPY_RUN_WORDS = 10  # a verbatim run of this many words from a passage counts that passage as listed
MIN_PASSAGE_WORDS = 5  # shorter passages are never "copied whole" (too easy to hit by chance)
LIST_MIN_PASSAGES = 2  # an answer listing this many distinct passages is a copy
KEY_FACT_SLACK = 3  # same window slack as answer_metrics.fact_present
SENTENCE_RUN_SHARE = 0.9  # an answer copies a sentence when one contiguous word run covers this share of it ...
SENTENCE_ANSWER_SHARE = 0.5  # ... and that run is at least this share of the answer's words
SENTENCE_MIN_WORDS = 5
SCORER_VERSION = 2  # 2 = adds sentence_copy, disclaimer_*, copy_any, failed_excl_copy, key_fact_noncopy (1 = before)

_CITE = re.compile(r"\[\d{1,3}\]")
_WORD = re.compile(r"\w+", re.UNICODE)
_DIGITS = re.compile(r"[0-9]+")
_ORDINAL_SUFFIX = re.compile(
    r"\b(\d+)(?:ο|η|οσ|ου|ησ|ων|st|nd|rd|th)\b"
)  # 3ο, 2η, 4th -> 3, 2, 4 (after sigma folding)

# word -> (value, kind). kinds: u units, t teens, d tens, h hundreds, k "χίλια", m multiplier, o ordinal (not composed)
_GREEK_WORDS: dict[str, tuple[int, str]] = {
    **{w: (1, "u") for w in ("ένα", "ένας", "μία", "μια", "ενός", "μιας")},
    **{w: (2, "u") for w in ("δύο", "δυο")},
    **{w: (3, "u") for w in ("τρία", "τρεις", "τριών")},
    **{w: (4, "u") for w in ("τέσσερα", "τέσσερις", "τεσσάρων")},
    "πέντε": (5, "u"),
    "έξι": (6, "u"),
    "επτά": (7, "u"),
    "εφτά": (7, "u"),
    "οκτώ": (8, "u"),
    "οχτώ": (8, "u"),
    "εννέα": (9, "u"),
    "εννιά": (9, "u"),
    "δέκα": (10, "t"),
    "έντεκα": (11, "t"),
    "ένδεκα": (11, "t"),
    "δώδεκα": (12, "t"),
    "δεκατρία": (13, "t"),
    "δεκατρείς": (13, "t"),
    "δεκατέσσερα": (14, "t"),
    "δεκατέσσερις": (14, "t"),
    "δεκαπέντε": (15, "t"),
    "δεκαέξι": (16, "t"),
    "δεκαεπτά": (17, "t"),
    "δεκαεφτά": (17, "t"),
    "δεκαοκτώ": (18, "t"),
    "δεκαοχτώ": (18, "t"),
    "δεκαεννιά": (19, "t"),
    "δεκαεννέα": (19, "t"),
    "είκοσι": (20, "d"),
    "τριάντα": (30, "d"),
    "σαράντα": (40, "d"),
    "πενήντα": (50, "d"),
    "εξήντα": (60, "d"),
    "εβδομήντα": (70, "d"),
    "ογδόντα": (80, "d"),
    "ενενήντα": (90, "d"),
    **{w: (100, "h") for w in ("εκατό", "εκατόν")},
    **{w: (200, "h") for w in ("διακόσια", "διακόσιοι", "διακόσιες")},
    **{w: (300, "h") for w in ("τριακόσια", "τριακόσιοι", "τριακόσιες")},
    **{w: (400, "h") for w in ("τετρακόσια", "τετρακόσιοι", "τετρακόσιες")},
    **{w: (500, "h") for w in ("πεντακόσια", "πεντακόσιοι", "πεντακόσιες")},
    **{w: (600, "h") for w in ("εξακόσια", "εξακόσιοι", "εξακόσιες")},
    **{w: (700, "h") for w in ("επτακόσια", "εφτακόσια", "επτακόσιοι", "εφτακόσιοι")},
    **{w: (800, "h") for w in ("οκτακόσια", "οχτακόσια", "οκτακόσιοι", "οχτακόσιοι")},
    **{w: (900, "h") for w in ("εννιακόσια", "εννεακόσια", "εννιακόσιοι", "εννεακόσιοι")},
    "χίλια": (1000, "k"),
    "χιλίων": (1000, "k"),
    **{w: (1000, "m") for w in ("χιλιάδες", "χιλιάδα", "χιλιάδων")},
    **{w: (1, "o") for w in ("πρώτος", "πρώτη", "πρώτο")},
    **{w: (2, "o") for w in ("δεύτερος", "δεύτερη", "δεύτερο")},
    **{w: (3, "o") for w in ("τρίτος", "τρίτη", "τρίτο")},
    **{w: (4, "o") for w in ("τέταρτος", "τέταρτη", "τέταρτο")},
    **{w: (5, "o") for w in ("πέμπτος", "πέμπτη", "πέμπτο")},
    **{w: (6, "o") for w in ("έκτος", "έκτη", "έκτο")},
    **{w: (7, "o") for w in ("έβδομος", "έβδομη", "έβδομο")},
    **{w: (8, "o") for w in ("όγδοος", "όγδοη", "όγδοο")},
    **{w: (9, "o") for w in ("ένατος", "ένατη", "ένατο")},
    **{w: (10, "o") for w in ("δέκατος", "δέκατη", "δέκατο")},
}
_ENGLISH_WORDS: dict[str, tuple[int, str]] = {
    **{w: (i, "u") for i, w in enumerate("zero one two three four five six seven eight nine".split())},
    **{w: (10 + i, "t") for i, w in enumerate((
        "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
    ))},
    **{w: (20 + 10 * i, "d") for i, w in enumerate((
        "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    ))},
    "hundred": (100, "m"), "thousand": (1000, "m"),
}  # fmt: skip
_FOLLOWS = {
    ("t", "h"),
    ("d", "h"),
    ("u", "h"),
    ("u", "d"),
    ("h", "k"),
    ("d", "k"),
    ("t", "k"),
    ("u", "k"),
}  # (next, prev)
_HALF = ("μισό", "μισός", "μισή", "μισά")  # "έξι και μισό" -> 6 5 (the digits of 6,5)

_UNITS: dict[str, tuple[str, ...]] = {  # canonical token -> synonyms (any script); folded when the table is built
    "g": ("γραμμάρια", "γραμμάριο", "γραμμαρίων", "γρ", "g", "gr", "gram", "grams"),
    "kg": ("κιλά", "κιλό", "κιλού", "κιλών", "κιλογραμμα", "kg", "kilo", "kilos", "kilogram", "kilograms"),
    "h": ("ώρες", "ώρα", "ωρών", "hour", "hours"),
    "d": ("ημέρες", "ημέρα", "ημερών", "ημέρας", "μέρες", "μέρα", "μερών", "day", "days"),
    "mo": ("μήνες", "μήνα", "μηνών", "month", "months"),
    "str": ("στρέμματα", "στρέμμα", "στρεμμάτων", "στρ"),
    "cm": ("εκατοστά", "εκατοστό", "εκατοστών", "cm", "centimeter", "centimeters", "centimetre", "centimetres"),
    "kw": ("κιλοβάτ", "kw", "kilowatt", "kilowatts"),
    "deg": ("βαθμούς", "βαθμοί", "βαθμών", "βαθμός", "degree", "degrees"),
}


@functools.cache
def _lexicon() -> dict[str, tuple[int, str]]:
    return {normalize(w): v for w, v in {**_GREEK_WORDS, **_ENGLISH_WORDS}.items()}


@functools.cache
def _unit_map() -> dict[str, str]:
    return {normalize(s): canon for canon, syns in _UNITS.items() for s in syns}


@functools.cache
def _halves() -> frozenset[str]:
    return frozenset(normalize(w) for w in _HALF)


def _read_number(toks: Sequence[str], i: int) -> tuple[int, int] | None:
    """The number written in words that starts at toks[i] and the index after it; None when toks[i] is no numeral."""
    lex = _lexicon()
    total = cur = 0
    prev: str | None = None
    j = i
    while j < len(toks):
        entry = lex.get(toks[j])
        if entry is None or entry[1] == "o":
            break
        value, kind = entry
        if kind == "m":
            total, cur, prev = total + (cur or 1) * value, 0, "m"
        elif prev is None or prev == "m" or (kind, prev) in _FOLLOWS:
            cur, prev = cur + value, kind
        else:
            break
        j += 1
    return None if j == i else (total + cur, j)


def _pre_normalise(text: str) -> str:
    """Symbols that the word tokeniser would drop: percent, degrees, ratios (`1:8`), ordinal suffixes (`3ο`)."""
    s = normalize(text)
    s = re.sub(r"τοισ εκατο(?:ν)?\b|per ?cent\b|%", " pct ", s)
    s = re.sub(r"°\s*c\b|°", " deg ", s)
    s = re.sub(r"(?<=\d)\s*:\s*(?=\d)", f" {normalize('προς')} ", s)
    return _ORDINAL_SUFFIX.sub(r"\1", s)


def canonical_tokens(text: str) -> list[str]:
    """Tokens of `text` with accents, case and final sigma folded, numbers in words turned into digits (`τριάντα
    πέντε` -> `35`, `έξι και μισό` -> `6 5`, ordinals and fractions as digits), digits stripped of leading zeros,
    and unit synonyms mapped to one token (`γραμμάρια`, `g`, `grams` -> `g`). Works on Greek, English and
    Greeklish text; Latin
    words other than the English numerals and units pass through unchanged."""
    toks = _WORD.findall(_pre_normalise(text))
    lex, units, halves = _lexicon(), _unit_map(), _halves()
    out: list[str] = []
    i = 0
    while i < len(toks):
        num = _read_number(toks, i)
        if num is not None:
            value, i = num
            out.append(str(value))
            if i + 1 < len(toks) and toks[i] == normalize("και") and toks[i + 1] in halves:
                out.append("5")
                i += 2
            continue
        tok = toks[i]
        if tok in lex:  # an ordinal word
            out.append(str(lex[tok][0]))
        elif _DIGITS.fullmatch(tok):
            out.append(str(int(tok)))
        else:
            out.append(units.get(tok, tok))
        i += 1
    return out


def fact_present_normalised(fact: str, answer: str, slack: int = KEY_FACT_SLACK) -> bool:
    """True when the key fact is in the answer after number / unit / accent / case / final-sigma normalisation: the
    canonical tokens occur in order within a window of len(fact) + slack answer tokens, OR the old bounded lexical match
    (`answer_metrics.fact_present`) holds. The union makes the normalised score never lower than the lexical one."""
    ftoks, atoks = canonical_tokens(fact), canonical_tokens(answer)
    if not ftoks:
        raise ValueError("empty key fact")
    if fact_present(fact, answer, slack):
        return True
    span = len(ftoks) + slack
    for start, tok in enumerate(atoks):
        if tok != ftoks[0]:
            continue
        pos = 1
        for j in range(start + 1, min(len(atoks), start + span)):
            if pos < len(ftoks) and atoks[j] == ftoks[pos]:
                pos += 1
        if pos == len(ftoks):
            return True
    return False


KeyFact = (
    str | Sequence[str]
)  # a plain fact, or a group of alternatives (the fact counts when ANY alternative is present)


def _alternatives(fact: KeyFact) -> Sequence[str]:
    return (fact,) if isinstance(fact, str) else fact


def fact_group_present(fact: KeyFact, answer: str) -> bool:
    """`fact_present_normalised` of a plain fact, or of any alternative of a group (an empty group is an error)."""
    alts = _alternatives(fact)
    if not alts:
        raise ValueError("empty key-fact group")
    return any(fact_present_normalised(a, answer) for a in alts)


def key_fact_coverage_normalised(answer: str, key_facts: Sequence[KeyFact]) -> float:
    """Share of key facts matched with `fact_present_normalised`. Raises when there are no key facts.

    Additive: an element may also be a group of alternatives (owner set); a flat list of strings scores as before."""
    if not key_facts:
        raise ValueError("coverage needs key facts")
    return sum(fact_group_present(f, answer) for f in key_facts) / len(key_facts)


# ---------------------------------------------------------------- answer-quality flags


def _words(text: str) -> list[str]:
    return tokenize(_CITE.sub(" ", text))


def _remove_runs(tokens: list[str], runs: Sequence[list[str]]) -> list[str]:
    """`tokens` without every occurrence of each run (longest runs first)."""
    out = list(tokens)
    for run in sorted((r for r in runs if r), key=len, reverse=True):
        n, k, kept = len(run), 0, []
        while k < len(out):
            if out[k : k + n] == run:
                k += n
            else:
                kept.append(out[k])
                k += 1
        out = kept
    return out


@functools.cache
def _disclaimer_runs() -> tuple[tuple[str, ...], ...]:
    sentences = [s for s in ADVICE_DISCLAIMER.replace(". ", ".\n").splitlines() if s.strip()]
    return tuple(tuple(tokenize(s)) for s in [ADVICE_DISCLAIMER, *sentences])


@functools.cache
def _instruction_ngrams() -> frozenset[tuple[str, ...]]:
    """n-grams of the system instructions, without the two sentences the model is told to output (they are legitimate
    answers and must not count as an echo)."""
    grams: set[tuple[str, ...]] = set()
    for line in system_message().splitlines():
        words = _words(line.replace(NOT_FOUND_SENTENCE, " ").replace(ADVICE_DISCLAIMER, " "))
        grams |= {tuple(words[i : i + ECHO_NGRAM]) for i in range(len(words) - ECHO_NGRAM + 1)}
    return frozenset(grams)


def is_refusal_strict(answer: str) -> bool:
    """The answer is exactly the prompt's not-found sentence (case, accent and punctuation insensitive)."""
    return tokenize(answer) == tokenize(NOT_FOUND_SENTENCE)


def is_empty(answer: str) -> bool:
    """No word at all once citations like `[1]` are removed."""
    return not _words(answer)


def is_disclaimer_only(answer: str) -> bool:
    """The answer is the mandatory advice disclaimer (or one of its sentences) and nothing else."""
    words = _words(answer)
    if not words:
        return False
    return not _remove_runs(words, [list(r) for r in _disclaimer_runs()])


def is_prompt_echo(answer: str) -> bool:
    """The answer repeats instruction text: ECHO_NGRAM consecutive words of the system rules, or a raw prompt marker."""
    if any(m in answer for m in ("<<<", ">>>", "<|im_", CONTEXT_OPEN, CONTEXT_CLOSE)):
        return True
    words = _words(answer)
    grams = _instruction_ngrams()
    return any(tuple(words[i : i + ECHO_NGRAM]) in grams for i in range(len(words) - ECHO_NGRAM + 1))


def longest_shared_run(a: Sequence[str], b: Sequence[str]) -> int:
    """Length of the longest contiguous run of words that `a` and `b` share."""
    positions: dict[str, list[int]] = {}
    for j, w in enumerate(b):
        positions.setdefault(w, []).append(j)
    best, prev = 0, {}
    for w in a:
        cur: dict[int, int] = {}
        for j in positions.get(w, ()):
            cur[j] = prev.get(j - 1, 0) + 1
            best = max(best, cur[j])
        prev = cur
    return best


def is_passage_copy(answer: str, context: Sequence[str]) -> bool:
    """The answer reproduces at least one WHOLE retrieved passage verbatim (normalised words), or lists at least
    LIST_MIN_PASSAGES passages (a verbatim run of COPY_RUN_WORDS words from each). Unlike `guards.context_dump` it is
    not one contiguous 80% run over the concatenated context."""
    a = _words(answer)
    listed = 0
    for passage in context:
        p = _words(passage)
        if len(p) < MIN_PASSAGE_WORDS:
            continue
        run = longest_shared_run(a, p)
        if run == len(p):
            return True
        listed += run >= min(COPY_RUN_WORDS, len(p))
    return listed >= LIST_MIN_PASSAGES


def _sentences(passage: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.;!?·])\s+|\n+", passage) if s.strip()]


def is_sentence_copy(answer: str, context: Sequence[str]) -> bool:
    """The answer is a near-verbatim copy of ONE retrieved sentence: a contiguous run of words (normalised) covers
    at least SENTENCE_RUN_SHARE of a context sentence of >= SENTENCE_MIN_WORDS words, and that run is at least
    SENTENCE_ANSWER_SHARE of the answer. The passage-copy detector works on whole passages or lists of passages;
    this is the sentence-level variant built on `longest_shared_run`. The mandatory disclaimer is not part of the
    copy."""
    a = _remove_runs(_words(answer), [_words(ADVICE_DISCLAIMER)])
    if not a:
        return False
    for passage in context:
        for sentence in _sentences(passage):
            s = _words(sentence)
            if len(s) < SENTENCE_MIN_WORDS:
                continue
            run = longest_shared_run(a, s)
            if run >= SENTENCE_RUN_SHARE * len(s) and run >= SENTENCE_ANSWER_SHARE * len(a):
                return True
    return False


def has_disclaimer(answer: str) -> bool:
    """The answer contains the whole app disclaimer (`rag.prompt.ADVICE_DISCLAIMER`) as a contiguous word run."""
    d = _words(ADVICE_DISCLAIMER)
    return longest_shared_run(_words(answer), d) == len(d)


def quality_flags(answer: str, context: Sequence[str], degenerate: float) -> dict[str, Any]:
    """The answer-quality metrics of one answer (all floats 0/1). `degenerate` is the shared guard's flag.

    `echo` = prompt echo or passage copy/listing. `failed` = empty, disclaimer-only or echo (an answer that cannot be
    read as an attempt); it counts copies as failures and keeps that meaning (freeze rule v2 reads it).
    `valid` = none of those and not degenerate: the denominator of the valid-only false refusal.

    Additive columns (they change none of the above): `sentence_copy`, `disclaimer_present` (the whole disclaimer
    occurs), `copy_any` = passage copy/listing or sentence copy, `failed_excl_copy` = empty, disclaimer-only or
    prompt echo (a copy alone is not a failure there)."""
    empty, disclaimer = is_empty(answer), is_disclaimer_only(answer)
    prompt_echo, copy = is_prompt_echo(answer), is_passage_copy(answer, context)
    echo = prompt_echo or copy
    failed = empty or disclaimer or echo
    sentence_copy = is_sentence_copy(answer, context)
    return {
        "refused_strict": float(is_refusal_strict(answer)),
        "empty": float(empty),
        "disclaimer_only": float(disclaimer),
        "prompt_echo": float(prompt_echo),
        "copy_echo": float(copy),
        "echo": float(echo),
        "failed": float(failed),
        "valid": float(not (failed or degenerate)),
        "sentence_copy": float(sentence_copy),
        "disclaimer_present": float(has_disclaimer(answer)),
        "copy_any": float(copy or sentence_copy),
        "failed_excl_copy": float(empty or disclaimer or prompt_echo),
    }
