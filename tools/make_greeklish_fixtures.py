"""Generate data/eval/greeklish_fixtures.jsonl reproducibly from synthetic Greek sentences written for this repo.

The sentences below are original synthetic questions (no real farmer data, no third-party text), so the fixtures
are licence-clean. Each Greek sentence is transliterated with several schemes (phonetic, visual, latinised,
mixed script, typo, accented Latin) plus perturbations (upper case, malformed Unicode). Greek and English
controls are added. Deterministic: same seed, same file.

Usage: python tools/make_greeklish_fixtures.py [--seed N] [--out PATH]
"""
from __future__ import annotations

import argparse
import json
import random
import re
import unicodedata
from pathlib import Path

DEFAULT_OUT = Path(__file__).resolve().parents[1] / "data" / "eval" / "greeklish_fixtures.jsonl"
SCHEMES = ("phonetic", "visual", "latin", "mixed", "typo", "accented")

# (Greek question, English control or "" ); the first 40 have English controls. Loanwords stay Latin on purpose.
BANK: list[tuple[str, str]] = [
    ("Πότε πρέπει να κλαδέψω τις ελιές μου;", "When should I prune my olive trees?"),
    ("Πώς αντιμετωπίζεται ο δάκος της ελιάς το καλοκαίρι;", "How do I deal with the olive fruit fly in summer?"),
    ("Ποια είναι η καλύτερη εποχή για σπορά σιταριού;", "What is the best season for sowing wheat?"),
    ("Πόσο νερό χρειάζονται οι τομάτες στο θερμοκήπιο;", "How much water do tomatoes need in the greenhouse?"),
    ("Πότε ωριμάζουν τα σταφύλια στην Κρήτη;", "When do grapes ripen in Crete?"),
    ("Τι λίπασμα χρειάζεται το βαμβάκι την άνοιξη;", "What fertiliser does cotton need in spring?"),
    ("Πώς θα καταλάβω ότι το χωράφι μου έχει ανάγκη από άρδευση;", "How will I know my field needs irrigation?"),
    ("Ποιες είναι οι προϋποθέσεις για επιδότηση νέων αγροτών;", "What are the conditions for a young farmer subsidy?"),
    ("Πότε μαζεύονται οι πατάτες μετά τη φύτευση;", "When are potatoes harvested after planting?"),
    ("Πώς προστατεύω τα λεμονόδεντρα από τον παγετό;", "How do I protect lemon trees from frost?"),
    ("Πόσο συχνά ποτίζουμε τα δέντρα το καλοκαίρι;", "How often do we water the trees in summer?"),
    ("Ποια φάρμακα επιτρέπονται για τον περονόσπορο της αμπέλου;", "Which products work against vine downy mildew?"),
    ("Πώς γίνεται η συγκομιδή των αμυγδάλων;", "How is the almond harvest done?"),
    ("Πότε φυτεύουμε τις φράουλες στον κήπο;", "When do we plant strawberries in the garden?"),
    ("Τι πρέπει να κάνω όταν τα φύλλα κιτρινίζουν;", "What should I do when the leaves turn yellow?"),
    ("Πού μπορώ να αναλύσω το έδαφος του κτήματός μου;", "Where can I have my land soil analysed?"),
    ("Πώς φτιάχνεται η κομπόστα από φυτικά υπολείμματα;", "How is compost made from plant residues?"),
    ("Ποια ποικιλία ελιάς αντέχει στην ξηρασία;", "Which olive variety tolerates drought?"),
    ("Πότε ψεκάζουμε με χαλκό τις μηλιές;", "When do we spray apple trees with copper?"),
    ("Πώς αποθηκεύουμε το λάδι μετά το λιομάζωμα;", "How do we store the oil after the olive harvest?"),
    ("Πόσο κοστίζει το αγροτικό πετρέλαιο;", "How much does agricultural diesel cost?"),
    ("Πότε ανοίγει η πλατφόρμα για τις αιτήσεις ενιαίας ενίσχυσης;", "When does the single payment platform open?"),
    ("Πώς γίνεται το μπόλιασμα των κερασιών;", "How is cherry grafting done?"),
    ("Ποια είναι τα συμπτώματα της ασθένειας στα πορτοκάλια;", "What are the symptoms of the disease in oranges?"),
    ("Πόσα κιλά σπόρου χρειάζομαι για ένα στρέμμα καλαμποκιού;", "How much maize seed do I need per stremma?"),
    ("Πώς καταπολεμώ τα ακάρεα στις καλλιέργειες;", "How do I control mites in the crops?"),
    ("Τι κάνω αν οι ντομάτες σαπίζουν στη βάση;", "What do I do if tomatoes rot at the base?"),
    ("Πότε είναι ώρα για τη συγκομιδή του μελιού;", "When is it time to harvest the honey?"),
    ("Πώς φροντίζω τις κυψέλες τον χειμώνα;", "How do I look after the hives in winter?"),
    ("Ποια ζιζανιοκτόνα είναι ασφαλή για τις μέλισσες;", "Which herbicides are safe for bees?"),
    ("Πώς αποζημιώνει ο ΕΛΓΑ μετά από χαλάζι;", "How does ELGA compensate after hail?"),
    ("Πότε πρέπει να σκαλίσω τα κρεμμύδια;", "When should I hoe the onions?"),
    ("Πώς μπορώ να αυξήσω την παραγωγή σε βιολογική καλλιέργεια;", "How can I increase yield in organic farming?"),
    ("Πού βρίσκω οδηγίες για τη βιολογική πιστοποίηση;", "Where do I find guidance on organic certification?"),
    ("Ποια είναι η σωστή απόσταση φύτευσης για τις ροδιές;", "What is the right planting distance for pomegranates?"),
    ("Τι θρέψη χρειάζονται τα εσπεριδοειδή το φθινόπωρο;", "What nutrition do citrus trees need in autumn?"),
    ("Πώς διορθώνω την οξύτητα του εδάφους με ασβέστη;", "How do I correct soil acidity with lime?"),
    ("Πώς γίνεται η στάγδην άρδευση σε κεκλιμένο έδαφος;", "How is drip irrigation done on sloping ground?"),
    ("Πόσο χρόνο ζει ένα δέντρο ελιάς;", "How long does an olive tree live?"),
    ("Ποιοι είναι οι κανόνες για φυτοφάρμακα κοντά σε σπίτια;", "What are the rules for spraying near homes?"),
    ("Πώς θα προστατέψω τη σοδειά από το χαλάζι;", ""),
    ("Ποια είναι η διαφορά ανάμεσα στο φυτοφάρμακο και στο λίπασμα;", ""),
    ("Πότε ανθίζουν οι αμυγδαλιές στη Μακεδονία;", ""),
    ("Πώς ποτίζω τα φυτά όταν λείπει το νερό;", ""),
    ("Τι μπορώ να φυτέψω σε αλατούχο έδαφος;", ""),
    ("Ποια διαδικασία ακολουθώ για άδεια γεωτρήσεως;", ""),
    ("Πόσες εργάσιμες ημέρες δικαιούται ένας εποχικός εργάτης;", ""),
    ("Πώς δηλώνω τους εργάτες γης στην πλατφόρμα;", ""),
    ("Πότε πληρώνεται η ενίσχυση για τα βοσκοτόπια;", ""),
    ("Ποιες είναι οι υποχρεώσεις του εργοδότη για την ασφάλιση;", ""),
    ("Πώς υπολογίζεται η άδεια ενός εργαζομένου;", ""),
    ("Πότε λήγει η προθεσμία για την ενίσχυση των κτηνοτρόφων;", ""),
    ("Πώς εμβολιάζω τα πρόβατα και τις κατσίκες;", ""),
    ("Τι τροφή χρειάζονται οι κότες τον χειμώνα;", ""),
    ("Πώς γίνεται το άρμεγμα των προβάτων;", ""),
    ("Πόσο γάλα δίνει μια αγελάδα την ημέρα;", ""),
    ("Πώς ελέγχω την υγρασία στο θερμοκήπιο με το app;", ""),
    ("Πώς ρυθμίζω το spray για τα ζιζάνια;", ""),
    ("Πότε μπορώ να πετάξω το drone πάνω από το χωράφι;", ""),
    ("Πώς βρίσκω τις συντεταγμένες GPS του κτήματος;", ""),
    ("Ποιο είναι το pH που χρειάζονται τα μύρτιλα;", ""),
    ("Πώς στέλνω την αίτηση με email στην υπηρεσία;", ""),
    ("Πόσο βρέχει τον Νοέμβριο στην Κρήτη;", ""),
    ("Τι ζημιά κάνει ο αέρας στα δέντρα του κήπου;", ""),
    ("Πώς καθαρίζω τα εργαλεία κλαδέματος;", ""),
    ("Ποιες ποικιλίες σταφυλιών είναι κατάλληλες για κρασί;", ""),
    ("Πότε γίνεται ο τρύγος στη Νεμέα;", ""),
    ("Πώς θα φυτέψω ελιές σε πλαγιά με πέτρες;", ""),
]

_VOICELESS = set("κξπστφχψθ")
_VOWELS = "aeiouy"
_TOK = re.compile(r"[^\W_]+", re.UNICODE)

Opts = list[tuple[str, float]]
_BASE: dict[str, Opts] = {
    "α": [("a", 1)], "β": [("v", 1)], "γ": [("g", 1)], "δ": [("d", 9), ("dh", 1)], "ε": [("e", 1)], "ζ": [("z", 1)],
    "η": [("i", 1)], "θ": [("th", 1)], "ι": [("i", 1)], "κ": [("k", 1)], "λ": [("l", 1)], "μ": [("m", 1)],
    "ν": [("n", 1)], "ξ": [("ks", 1)], "ο": [("o", 1)], "π": [("p", 1)], "ρ": [("r", 1)], "σ": [("s", 1)],
    "ς": [("s", 1)], "τ": [("t", 1)], "υ": [("y", 1), ("i", 1)], "φ": [("f", 1)], "χ": [("ch", 1)], "ψ": [("ps", 1)],
    "ω": [("o", 1)], "ου": [("ou", 1)], "ει": [("ei", 2), ("i", 1)], "οι": [("oi", 2), ("i", 1)],
    "αι": [("ai", 2), ("e", 1)], "μπ": [("mp", 1), ("b", 2)], "ντ": [("nt", 1), ("d", 2)],
    "γκ": [("gk", 1), ("g", 2)], "γγ": [("gg", 1), ("ng", 1)],
}
_OVERRIDES: dict[str, dict[str, Opts]] = {
    "visual": {
        "β": [("b", 3), ("v", 1)], "δ": [("d", 1)], "ε": [("3", 4), ("e", 1)], "η": [("h", 4), ("i", 1)],
        "θ": [("8", 1)], "ρ": [("r", 3), ("p", 1)], "υ": [("u", 1), ("y", 1)], "χ": [("x", 1)], "ω": [("w", 1)],
        "ει": [("ei", 1)], "οι": [("oi", 1)],
    },
    "latin": {
        "β": [("b", 3), ("v", 1)], "δ": [("d", 1)], "η": [("h", 3), ("i", 1)], "θ": [("th", 1)],
        "ξ": [("x", 3), ("ks", 1)], "υ": [("y", 1)], "φ": [("f", 2), ("ph", 1)], "χ": [("x", 1), ("ch", 1)],
        "ω": [("w", 1)], "ου": [("oy", 3), ("ou", 1)], "ει": [("ei", 1)], "οι": [("oi", 1)],
    },
}


def _is_latin_word(w: str) -> bool:
    return any("a" <= c.lower() <= "z" for c in w)


def _pick(rng: random.Random, options: list[tuple[str, float]]) -> str:
    return rng.choices([o for o, _w in options], weights=[w for _o, w in options])[0]


def _av(rng: random.Random, nxt: str, base: str) -> str:
    """av/af/au style for αυ/ευ depending on the next consonant."""
    voice = "f" if nxt in _VOICELESS else "v"
    return base + _pick(rng, [(voice, 8.0), ("u", 1.5), ("y", 0.5)])


def _units(word: str) -> list[tuple[str, str]]:
    """Split a lower-case Greek word into (base_unit, accent_marks) tuples; digraphs are single units."""
    decomposed = unicodedata.normalize("NFD", word)
    letters: list[tuple[str, bool]] = []
    for ch in decomposed:
        if unicodedata.combining(ch):
            if letters and ch == "́":
                letters[-1] = (letters[-1][0], True)
        else:
            letters.append((ch, False))
    out: list[tuple[str, str]] = []
    i = 0
    while i < len(letters):
        pair = letters[i][0] + (letters[i + 1][0] if i + 1 < len(letters) else "")
        if pair in ("ου", "ει", "οι", "αι", "αυ", "ευ", "μπ", "ντ", "γκ", "γγ"):
            accent = "́" if letters[i][1] or letters[i + 1][1] else ""
            out.append((pair, accent))
            i += 2
        else:
            out.append((letters[i][0], "́" if letters[i][1] else ""))
            i += 1
    return out


def _unit_latin(unit: str, nxt: str, scheme: str, rng: random.Random) -> str:
    """Latin spelling of one Greek unit under a scheme (random choice among variants)."""
    table = dict(_BASE)
    table.update(_OVERRIDES.get(scheme, {}))
    if unit in ("αυ", "ευ"):
        return _av(rng, nxt, "a" if unit == "αυ" else "e") if scheme != "latin" else ("ay" if unit == "αυ" else "ey")
    return _pick(rng, table.get(unit, [(unit, 1)]))


def transliterate_word(word: str, scheme: str, rng: random.Random, keep_accents: bool = False) -> list[tuple[str, str]]:
    """Return [(greek_unit, latin)] for a Greek word, so callers can leave one unit in Greek (mixed script)."""
    units = _units(word.lower())
    out: list[tuple[str, str]] = []
    for idx, (unit, accent) in enumerate(units):
        nxt = units[idx + 1][0][0] if idx + 1 < len(units) else ""
        lat = _unit_latin(unit, nxt, scheme, rng)
        if keep_accents and accent and lat[-1] in _VOWELS:
            lat += accent
        out.append((unit, lat))
    return out


def _typo(word: str, rng: random.Random) -> str:
    if len(word) < 5:
        return word
    i = rng.randrange(1, len(word) - 2)
    op = rng.choice(("swap", "drop", "double"))
    if op == "swap":
        return word[:i] + word[i + 1] + word[i] + word[i + 2 :]
    if op == "drop":
        return word[:i] + word[i + 1 :]
    return word[:i] + word[i] + word[i:]


def render(gold: str, scheme: str, rng: random.Random) -> tuple[str, bool]:
    """Transliterate a Greek sentence; Latin loanwords already in `gold` are kept. Returns (text, has_typo)."""
    words = [(m.start(), m.end()) for m in _TOK.finditer(gold)]
    typo_idx = -1
    if scheme == "typo":
        cands = [i for i, (s, e) in enumerate(words) if e - s >= 6 and not _is_latin_word(gold[s:e])]
        typo_idx = rng.choice(cands) if cands else -1
    base_scheme = "phonetic" if scheme in ("typo", "accented", "mixed") else scheme
    out, pos = [], 0
    for i, (s, e) in enumerate(words):
        out.append(gold[pos:s])
        w = gold[s:e]
        pos = e
        if _is_latin_word(w):
            out.append(w)
            continue
        parts = transliterate_word(w, base_scheme, rng, keep_accents=scheme == "accented")
        if scheme == "mixed" and rng.random() < 0.4:
            out.append(w)  # whole word stays Greek
            continue
        if scheme == "mixed" and rng.random() < 0.2 and len(parts) > 2:
            out.append("".join(p[1] for p in parts[:-1]) + parts[-1][0])  # last unit stays Greek
            continue
        latin = "".join(p[1] for p in parts)
        out.append(_typo(latin, rng) if i == typo_idx else latin)
    out.append(gold[pos:])
    return "".join(out), typo_idx >= 0


def perturb(text: str, rng: random.Random) -> tuple[str, str]:
    """Optional malformed-Unicode perturbation that keeps token boundaries. Returns (text, label)."""
    kinds = ("zero_width_inside_word", "nul_suffix", "replacement_char", "lone_surrogate", "stray_combining")
    kind = rng.choice(kinds)
    if kind == "zero_width_inside_word":
        idx = [m.start() + len(m.group()) // 2 for m in _TOK.finditer(text) if len(m.group()) >= 4]
        i = rng.choice(idx) if idx else len(text)
        return text[:i] + "​" + text[i:], kind
    suffix = {"nul_suffix": " \x00", "replacement_char": " �", "lone_surrogate": " \ud83d", "stray_combining": " ́"}
    return text + suffix[kind], kind


def build(seed: int) -> list[dict]:
    """Build all fixture rows (deterministic for a seed)."""
    rows: list[dict] = []
    for sid, (gold, english) in enumerate(BANK):
        loan = [w for w in _TOK.findall(gold) if _is_latin_word(w)]
        for scheme in SCHEMES:
            rid = f"gl-{sid:03d}-{scheme}"
            rng = random.Random(f"{seed}/{rid}")
            text, typo = render(gold, scheme, rng)
            flags: dict = {"upper": False, "malformed": None}
            if rng.random() < 0.25:
                text = text.rstrip("?;")
            if rng.random() < 0.3:
                text = text[:1].upper() + text[1:]
            if rng.random() < 0.08:
                text, flags["upper"] = text.upper(), True
            if rng.random() < 0.08:
                text, flags["malformed"] = perturb(text, rng)
            rows.append({
                "id": rid, "kind": "greeklish", "scheme": scheme, "sentence_id": sid, "text": text,
                "gold_greek": gold, "lang_gold": "greeklish", "english_words": loan, "has_typo": typo, **flags,
            })  # fmt: skip
        if sid < 30:
            rows.append({"id": f"el-{sid:03d}", "kind": "greek", "scheme": "greek", "sentence_id": sid, "text": gold,
                         "gold_greek": gold, "lang_gold": "greek", "english_words": loan, "has_typo": False,
                         "upper": False, "malformed": None})  # fmt: skip
        if english:
            rng = random.Random(f"{seed}/en-{sid}")
            text, mal = (english, None)
            if sid % 13 == 0:
                text, mal = perturb(english, rng)
            rows.append({"id": f"en-{sid:03d}", "kind": "english", "scheme": "english", "sentence_id": sid,
                         "text": text, "gold_greek": "", "lang_gold": "english", "english_words": [],
                         "has_typo": False, "upper": False, "malformed": mal})  # fmt: skip
    return rows


def dump_line(row: dict) -> str:
    """One JSON line: UTF-8 when possible, \\u escapes only for rows with unencodable (lone surrogate) text."""
    line = json.dumps(row, ensure_ascii=False)
    try:
        line.encode("utf-8")
    except UnicodeEncodeError:
        line = json.dumps(row, ensure_ascii=True)
    return line


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    rows = build(args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(dump_line(r) for r in rows) + "\n", encoding="utf-8")
    n_gl = sum(r["kind"] == "greeklish" for r in rows)
    print(f"wrote {len(rows)} rows ({n_gl} greeklish) to {args.out}")


if __name__ == "__main__":
    main()
