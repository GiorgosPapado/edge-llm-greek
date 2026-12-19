"""Greeklish (Greek written in Latin letters) detection and conversion for MATCHING only (clean-room).

Policy: contracts/language-policy.md. The original text is never modified; the converted text is a separate copy
for retrieval. English words are not transliterated. Ambiguous letters produce several candidates which are
scored against a corpus vocabulary (accent- and final-sigma-insensitive); the vocabulary entry supplies the
accented display form, so accents are never stripped from output. Nothing here translates.

Limitations are in docs of the results script; this module is a heuristic with hand-written tables, not a model.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field

from edge_llm.text.normalize import detect_script, fold_diacritics, is_greek_letter, normalize

BEAM = 256
FUZZY_SEEDS = 12
FUZZY_PENALTY = 2.0
AMBIGUOUS_BELOW = 0.8
_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
_GREEK_ALPHABET = "αβγδεζηθικλμνξοπρστυφχψω"
_STRONG_DIGRAPHS = frozenset({"th", "ps", "ks", "ch", "kh", "dh", "ph"})  # splitting these (t+h, p+s ...) is penalised
_SPLIT_PENALTY = 1.5

# Latin unit -> ((greek, cost), ...). Lower cost = more likely a priori; the vocabulary decides the rest.
_UNITS: dict[str, tuple[tuple[str, float], ...]] = {
    "th": (("θ", 0.0),), "ps": (("ψ", 0.0),), "ks": (("ξ", 0.0),), "ch": (("χ", 0.0),),
    "kh": (("χ", 0.0),), "dh": (("δ", 0.0),), "ph": (("φ", 0.0),),
    "ei": (("η", 1.0), ("ι", 1.0)),  # ou/oy/ay/ey/au/eu need no entry: o+u, a+y ... already read as ου, αυ, ευ
    "av": (("αυ", 0.3),), "ev": (("ευ", 0.3),), "af": (("αυ", 0.3),), "ef": (("ευ", 0.3),),
    "a": (("α", 0.0),), "b": (("μπ", 0.0), ("β", 0.4)), "c": (("κ", 0.0), ("σ", 1.0)),
    "d": (("δ", 0.0), ("ντ", 0.8)), "e": (("ε", 0.0), ("αι", 0.6)), "f": (("φ", 0.0),),
    "g": (("γ", 0.0), ("γκ", 0.8)), "h": (("η", 0.0), ("χ", 1.0)),
    "i": (("ι", 0.0), ("η", 0.6), ("υ", 0.6), ("ει", 0.8), ("οι", 1.0)),
    "j": (("ζ", 0.5), ("ξ", 0.8), ("τζ", 1.0)), "k": (("κ", 0.0),), "l": (("λ", 0.0),), "m": (("μ", 0.0),),
    "n": (("ν", 0.0),), "o": (("ο", 0.0), ("ω", 0.4)), "p": (("π", 0.0), ("ρ", 1.2)),
    "q": (("θ", 0.8), ("κ", 0.8)), "r": (("ρ", 0.0),), "s": (("σ", 0.0),), "t": (("τ", 0.0),),
    "u": (("υ", 0.0), ("ου", 1.2)), "v": (("β", 0.0), ("υ", 0.8), ("ν", 1.5)),
    "w": (("ω", 0.0), ("υ", 1.0)), "x": (("χ", 0.0), ("ξ", 0.2)), "y": (("υ", 0.0), ("ι", 0.6)),
    "z": (("ζ", 0.0),), "8": (("θ", 0.0),), "3": (("ε", 0.0),),
}  # fmt: skip

_GREEKLISH_FUNCTION = frozenset(
    "kai den na tha gia apo pos pws pote poso posa poia poios pou ti einai mou sou tou ton tin tis ta sto sta ston "
    "stin stis ama ean otan opws ligo polu poli ola oloi oxi nai kalimera kalispera efxaristw "
    "efharisto parakalw ths twn toy ths mas sas tous tora edw ekei".split()
)  # fmt: skip
_AMBIGUOUS_SHORT = frozenset("a an as i o e me to se de do no so on in is it at be by or my am".split())
_ENGLISH = frozenset(
    """the and for with that this from have has had are was were will would can could should how what when where
    why which who whom whose your you our their they them there here then than into onto over under about after
    before between during while because since until also only very much many more most some any each every other
    another such not but nor yet use used using need needs want get got give make made take find help please
    thanks thank hello hi good best better bad new old high low big small large long short early late first last
    olive olives oil tree trees farm farmer farmers field fields crop crops soil water weather rain irrigation
    pest pests disease diseases leaf leaves fruit fruits grape grapes wheat cotton tomato tomatoes potato potatoes
    harvest planting plant plants sowing seed seeds fertilizer fertiliser spray spraying pesticide herbicide
    subsidy subsidies grant grants application apply deadline payment employer employee worker workers leave
    contract insurance tax pay wage salary law legal rules rule form document documents email phone app apps
    gps drone sms tractor greenhouse vineyard orchard honey bee bees goat goats sheep cow cows chicken chickens
    milk season summer winter spring autumn fall month months week weeks day days year years time times often
    many much per cost price prices cheap expensive buy sell sale market organic certification certified
    storage store stored pruning prune pruned grafting graft frost hail drought heat cold wind temperature
    humidity ph nitrogen copper lime compost manure feed feeding vaccine vaccination animal animals land lease
    rent register registration platform online system service office agency ministry greece greek crete
    does did do is be been being it its if so or of on in at by to as an a i we he she him her his""".split()
)  # fmt: skip
_EN_SUFFIX = ("ing", "tion", "ness", "ment", "able", "ight", "ough", "ally", "ed", "ly", "ck")
_GL_SUFFIX = ("os", "es", "ia", "ou", "on", "oi", "ei", "ai", "ws", "oun", "ete", "ame", "ika", "iko", "ako")


@dataclass(frozen=True)
class Candidate:
    """One Greek-script reading of a Latin word. `match` is exact|fuzzy|none against the vocabulary."""

    text: str
    cost: float
    match: str = "none"


@dataclass(frozen=True)
class Detection:
    """Per-query language/script decision. `confidence` is the probability of `language` under a logistic score."""

    language: str  # greek | english | greeklish | unknown | none
    script: str  # greek | latin | mixed | none (edge_llm.text.normalize.detect_script)
    confidence: float
    ambiguous: bool
    greeklish_evidence: float
    english_evidence: float


@dataclass(frozen=True)
class WordResult:
    """One token: kind is greek|english|greeklish|other; `best` is what goes in the matching copy."""

    original: str
    kind: str
    best: str
    resolved: bool
    candidates: tuple[Candidate, ...] = ()


@dataclass(frozen=True)
class Result:
    """Full output. `original` is verbatim input; `matching_texts[0]` is the primary matching copy."""

    original: str
    detection: Detection
    converted_text: str
    matching_texts: tuple[str, ...]
    words: tuple[WordResult, ...] = field(default=())

    @property
    def matching_text(self) -> str:
        """Primary matching copy (normalised)."""
        return self.matching_texts[0]


def sanitize(text: str) -> str:
    """Processing copy of possibly malformed text: never raises, original untouched.

    Invisible format characters (zero-width etc.) are dropped; control chars, lone surrogates, private use and
    U+FFFD become spaces; Latin letters lose combining marks (diacritics on Latin Greeklish); Greek accents stay.
    """
    out: list[str] = []
    for ch in unicodedata.normalize("NFC", text):
        cat = unicodedata.category(ch)
        if cat == "Cf":
            continue
        if cat in ("Cc", "Cs", "Co", "Cn") and not ch.isspace() or ch == "�":
            out.append(" ")
        elif ch.isalpha() and not is_greek_letter(ch):
            base = unicodedata.normalize("NFD", ch)[0]
            out.append(base if base.isascii() else ch)
        else:
            out.append(ch)
    return "".join(out)


class Vocabulary:
    """Corpus vocabulary keyed by the matching normalisation; keeps the most frequent accented surface form."""

    def __init__(self, words: Iterable[str]):
        counts: Counter[str] = Counter()
        surfaces: dict[str, Counter[str]] = {}
        for w in words:
            surface = unicodedata.normalize("NFC", w).lower()
            key = self.key(surface)
            if not key:
                continue
            counts[key] += 1
            surfaces.setdefault(key, Counter())[surface] += 1
        self._freq = counts
        self._display = {k: s.most_common(1)[0][0] for k, s in surfaces.items()}

    @staticmethod
    def key(word: str) -> str:
        """Matching key: NFC, case fold, accent fold, final sigma folded."""
        return normalize(word)

    @classmethod
    def from_texts(cls, texts: Iterable[str]) -> Vocabulary:
        """Build from running text using the same tokeniser as conversion (Greek-script tokens only)."""
        return cls(t for text in texts for t in _TOKEN.findall(sanitize(text)) if _all_greek(t))

    def __contains__(self, key: object) -> bool:
        return key in self._freq

    def __len__(self) -> int:
        return len(self._freq)

    def freq(self, key: str) -> int:
        """Corpus count of a key (0 if unknown)."""
        return self._freq.get(key, 0)

    def display(self, key: str) -> str:
        """Accented surface form for a key."""
        return self._display[key]


def _all_greek(token: str) -> bool:
    letters = [c for c in token if c.isalpha()]
    return bool(letters) and all(is_greek_letter(c) for c in letters)


def _fold_unit(g: str) -> str:
    return fold_diacritics(g).replace("ς", "σ")


def _options(word: str, i: int) -> list[tuple[int, str, float]]:
    """All (next_index, greek, cost) transitions at position i."""
    ch = word[i]
    if ch.isalpha() and is_greek_letter(ch):
        return [(i + 1, ch, 0.0)]
    out: list[tuple[int, str, float]] = []
    pair = word[i : i + 2]
    if len(pair) == 2 and pair in _UNITS:
        out += [(i + 2, g, c) for g, c in _UNITS[pair]]
    split_penalty = _SPLIT_PENALTY if pair in _STRONG_DIGRAPHS else 0.0
    if ch in _UNITS:
        out += [(i + 1, g, c + split_penalty) for g, c in _UNITS[ch]]
    else:
        out.append((i + 1, ch, 0.0))
    return out


def _generate(word: str) -> list[tuple[str, str, float]]:
    """Beam search over unit readings. Returns (raw_text, key, cost), cheapest first, deduplicated by key."""
    n = len(word)
    layers: list[dict[str, tuple[str, float]]] = [{} for _ in range(n + 1)]
    layers[0][""] = ("", 0.0)
    for i in range(n):
        layer = layers[i]
        if len(layer) > BEAM:
            keep = sorted(layer.items(), key=lambda kv: kv[1][1])[:BEAM]
            layer = dict(keep)
        for key, (raw, cost) in layer.items():
            for nxt, g, c in _options(word, i):
                nk = key + _fold_unit(g)
                total = cost + c
                old = layers[nxt].get(nk)
                if old is None or total < old[1]:
                    layers[nxt][nk] = (raw + g, total)
    final = [(raw, key, cost) for key, (raw, cost) in layers[n].items()]
    final.sort(key=lambda t: (t[2], t[1]))
    return final


def _edits1(key: str) -> set[str]:
    """Damerau-Levenshtein distance-1 variants of a Greek key (deletion, transposition, substitution, insertion)."""
    splits = [(key[:i], key[i:]) for i in range(len(key) + 1)]
    out = {a + b[1:] for a, b in splits if b}
    out |= {a + b[1] + b[0] + b[2:] for a, b in splits if len(b) > 1}
    out |= {a + c + b[1:] for a, b in splits if b for c in _GREEK_ALPHABET}
    out |= {a + c + b for a, b in splits for c in _GREEK_ALPHABET}
    out.discard(key)
    return out


def _rank_exact(gen: list[tuple[str, str, float]], vocab: Vocabulary) -> list[Candidate]:
    hits = [(cost, -vocab.freq(key), key) for _raw, key, cost in gen if key in vocab]
    hits.sort()
    return [Candidate(vocab.display(key), cost, "exact") for cost, _f, key in hits]


def _rank_fuzzy(gen: list[tuple[str, str, float]], vocab: Vocabulary) -> list[Candidate]:
    found: dict[str, float] = {}
    for _raw, key, cost in gen[:FUZZY_SEEDS]:
        for var in _edits1(key):
            if var in vocab and cost + FUZZY_PENALTY < found.get(var, math.inf):
                found[var] = cost + FUZZY_PENALTY
    # the word itself is the last key: `found` is filled from a set, so ties would otherwise follow the per-process
    # hash seed and the same question could be rewritten differently from one run to the next
    ranked = sorted(found.items(), key=lambda kv: (kv[1], -vocab.freq(kv[0]), kv[0]))
    return [Candidate(vocab.display(k), c, "fuzzy") for k, c in ranked]


def _final_sigma(text: str) -> str:
    return re.sub(r"σ(?![α-ωά-ώ])", "ς", text) if text else text


def to_greek_candidates(word: str, vocab: Vocabulary | None = None, limit: int = 8) -> list[Candidate]:
    """Ranked Greek readings of one Latin (or mixed-script) word.

    With a vocabulary: exact hits first (cheapest, then most frequent), then fuzzy (edit distance 1, words of
    4+ letters only), then the cheapest unscored readings. Without: cheapest readings only. Never empty for a
    non-empty word.
    """
    w = sanitize(word).lower().strip()
    if not w:
        return []
    gen = _generate(w)
    cands: list[Candidate] = []
    if vocab is not None:
        cands = _rank_exact(gen, vocab)
        if not cands and len(w) >= 4:
            cands = _rank_fuzzy(gen, vocab)
    seen = {_fold_unit(c.text) for c in cands}
    for raw, key, cost in gen:
        if key not in seen:
            cands.append(Candidate(_final_sigma(raw), cost, "none"))
            seen.add(key)
        if len(cands) >= limit:
            break
    return cands[:limit]


@dataclass
class _Token:
    raw: str
    start: int
    end: int
    latin: str
    candidates: list[Candidate]
    english: bool
    gl: float
    en: float
    kind: str


def _heuristic(word: str) -> tuple[float, float]:
    """Weak (greeklish, english) evidence from suffixes for words with no strong evidence."""
    if len(word) < 3:
        return 0.0, 0.0
    gl = 0.5 if word.endswith(_GL_SUFFIX) else 0.0
    en = 1.0 if word.endswith(_EN_SUFFIX) and len(word) >= 4 else 0.0
    return gl, en


def _evidence(low: str, cands: list[Candidate], mixed: bool) -> tuple[float, float, bool]:
    """(greeklish, english) evidence for one Latin token and whether it is a listed English word."""
    if low in _AMBIGUOUS_SHORT:
        return 0.0, 0.0, False
    english = low in _ENGLISH
    gl = en = 0.0
    if english:
        en += 2.0
    if low in _GREEKLISH_FUNCTION:
        gl += 2.0
    if cands and not english:
        gl += {"exact": 2.0 if len(low) >= 3 else 1.0, "fuzzy": 1.0}.get(cands[0].match, 0.0)
    if any(d in low for d in "83") and any(c.isalpha() for c in low):
        gl += 2.0
    if mixed:
        gl += 1.5
    if gl == 0 and en == 0:
        gl, en = _heuristic(low)
    return gl, en, english


def _analyse(text: str, vocab: Vocabulary | None) -> tuple[str, list[_Token]]:
    clean = sanitize(text)
    tokens: list[_Token] = []
    for m in _TOKEN.finditer(clean):
        raw = m.group()
        letters = [c for c in raw if c.isalpha()]
        if not letters or _all_greek(raw):
            tokens.append(_Token(raw, m.start(), m.end(), raw.lower(), [], False, 0.0, 0.0,
                                 "greek" if letters else "other"))  # fmt: skip
            continue
        low = raw.lower()
        mixed = any(is_greek_letter(c) for c in letters)
        listed = low in _ENGLISH and low not in _AMBIGUOUS_SHORT
        cands = [] if listed else to_greek_candidates(raw, vocab)
        gl, en, english = _evidence(low, cands, mixed)
        tokens.append(_Token(raw, m.start(), m.end(), low, cands, english, gl, en, "latin"))
    return clean, tokens


def _detect(clean: str, tokens: list[_Token]) -> Detection:
    script = detect_script(clean)
    latin = [t for t in tokens if t.kind == "latin"]
    gl = sum(t.gl for t in latin)
    en = sum(t.en for t in latin)
    if script == "none":
        return Detection("none", script, 1.0, False, 0.0, 0.0)
    if not latin:
        return Detection("greek", script, 1.0, False, 0.0, 0.0)
    net = gl - en
    p_gl = 1.0 / (1.0 + math.exp(-0.7 * net))
    if net > 0:
        lang, conf = "greeklish", p_gl
    elif net < 0:
        lang, conf = ("greek" if script == "mixed" else "english"), 1.0 - p_gl
    else:
        lang, conf = "unknown", 0.5
    return Detection(lang, script, round(conf, 4), conf < AMBIGUOUS_BELOW, gl, en)


def detect(text: str, vocab: Vocabulary | None = None) -> Detection:
    """Language/script decision for a query with a confidence; `ambiguous` is True below 0.8."""
    clean, tokens = _analyse(text, vocab)
    return _detect(clean, tokens)


def _convert_token(t: _Token, lang: str) -> tuple[str, bool, str]:
    """Decide (text, resolved, kind) for one token under the query language."""
    if t.kind != "latin":
        return t.raw, False, t.kind
    best = t.candidates[0] if t.candidates else None
    hit = best is not None and best.match != "none"
    mixed = any(is_greek_letter(c) for c in t.raw)
    if t.english or best is None or lang in ("english", "none"):
        return t.raw, False, "english" if t.english else "other"
    if not (lang == "greeklish" or hit or mixed):
        return t.raw, False, "other"
    if not hit and t.en > 0:
        return t.raw, False, "english"  # unresolved and English-looking: never transliterate
    return best.text, hit, "greeklish"


def _build(clean: str, tokens: list[_Token], lang: str) -> tuple[str, tuple[WordResult, ...]]:
    pieces: list[str] = []
    words: list[WordResult] = []
    pos = 0
    for t in tokens:
        text, resolved, kind = _convert_token(t, lang)
        pieces += [clean[pos : t.start], text]
        pos = t.end
        words.append(WordResult(t.raw, kind, text, resolved, tuple(t.candidates[:5])))
    pieces.append(clean[pos:])
    return "".join(pieces), tuple(words)


def process(text: str, vocab: Vocabulary | None = None) -> Result:
    """Detect, then build the matching copy. English-decided queries pass through; ambiguous ones add a variant.

    `matching_texts[0]` is the primary copy; when detection is ambiguous a second copy with the other decision is
    appended so the caller can retrieve with both instead of guessing. The original is returned verbatim.
    """
    clean, tokens = _analyse(text, vocab)
    det = _detect(clean, tokens)
    primary_lang = "greeklish" if det.language == "greeklish" else det.language
    if det.language == "unknown":
        primary_lang = "english"  # pass-through primary; the converted variant is added below
    converted, words = _build(clean, tokens, primary_lang)
    variants = [normalize(converted)]
    if det.ambiguous:
        alt_lang = "greeklish" if primary_lang != "greeklish" else "english"
        alt, _ = _build(clean, tokens, alt_lang)
        if normalize(alt) not in variants:
            variants.append(normalize(alt))
    return Result(text, det, converted, tuple(variants), words)
