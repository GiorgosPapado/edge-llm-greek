"""Hand-written test sentences for the tokenizer conformance vectors (data only; no logic).

Each entry is (category, text). Greek, English and Greeklish are all present (repo rule). Strings with "\\ud800" style
escapes are deliberately malformed: the reference text is produced by a UTF-8 "replace" round trip (see
generate_tokenizer.py), the Dart tokenizer maps lone surrogates to U+FFFD the same way.
"""

from __future__ import annotations

GREEK_MONOTONIC = [
    "Πότε πρέπει να ψεκάσω τις ελιές μου;",
    "Ποια φάρμακα επιτρέπονται για τον περονόσπορο της αμπέλου",
    "Πόσο νερό χρειάζονται οι ντομάτες στο θερμοκήπιο",
    "Ο δάκος της ελιάς το καλοκαίρι",
    "Η καλλιέργεια του βαμβακιού απαιτεί άρδευση τον Ιούλιο.",
    "Ο ΕΛΓΑ αποζημιώνει μετά από χαλάζι",
    "Πώς θα κόψω τα κλαδιά της μηλιάς;",
    "Το έδαφος έχει υψηλό pH και λίγο άζωτο.",
    "Χρειάζομαι βοήθεια με τον ψεκασμό των πατατών.",
    "Ο γεωπόνος συνέστησε χαλκούχα σκευάσματα τον χειμώνα.",
    "Ποιες ποικιλίες σιταριού αντέχουν στην ξηρασία;",
    "Η εσοδεία του καλαμποκιού ήταν φέτος καλύτερη.",
    "Τι είναι η ενιαία ενίσχυση και ποιοι την παίρνουν;",
    "Θέλω να φυτέψω αμυγδαλιές στο χωράφι μου.",
    "Το μελίσσι έχασε τη βασίλισσα.",
    "Πόσα κιλά λίπασμα ανά στρέμμα για το σιτάρι;",
    "Η προθεσμία για την αίτηση λήγει στις 15 Μαΐου.",
    "Ο περονόσπορος εμφανίζεται με υγρασία και ζέστη.",
    "Ψεκάζω νωρίς το πρωί, όχι όταν φυσάει.",
    "Μπορώ να χρησιμοποιήσω κοπριά από πρόβατα;",
    "Καλημέρα, έχω ένα πρόβλημα με τις τομάτες μου.",
    "Αύριο θα βρέξει· πρέπει να μαζέψουμε τις ελιές σήμερα.",
    "Η γλυκιά πατάτα ευδοκιμεί σε αμμώδη εδάφη.",
    "Άγγελος, Έλενα, Ίων, Όλγα, Ύδρα, Ώρα",
    "ΐ ΰ ϊ ϋ ά έ ή ί ό ύ ώ",
]
GREEK_POLYTONIC = [
    "Ἐν ἀρχῇ ἦν ὁ λόγος, καὶ ὁ λόγος ἦν πρὸς τὸν θεόν.",
    "Μῆνιν ἄειδε θεὰ Πηληϊάδεω Ἀχιλῆος",
    "ἀνὴρ ἀγαθὸς καὶ σοφός",
    "τῆς ἐλαίας ὁ καρπός",
    "Ὁ ἀγρότης σπείρει τὸν σῖτον ἐν τῷ ἀγρῷ.",
    "ᾠδή ᾄδω ᾧ ᾇ ῷ ῇ ᾳ ῃ",
    "ὕδωρ ὑγρόν, ῥόδον, ῥῆμα",
    "Ἰησοῦς Χριστὸς ὁ σωτήρ",
]
GREEK_FINAL_SIGMA_CASE = [
    "ΟΔΟΣ ΟΔΟΥ ΟΔΩ",
    "οδός οδού οδώ",
    "Σοφός ο ΣΟΦΟΣ σοφὸς ος ός",
    "ΕΛΙΑ ΕΛΙΕΣ ΕΛΙΩΝ ΛΑΔΙ",
    "ΜΕΣΟΓΕΙΟΣ ΜΕΣΟΓΕΙΟΥ",
    "σσς ΣΣΣ ςςς ς σ Σ",
    "ΧΩΡΙΣ ΤΟΝΟΥΣ ΚΑΙ ΜΕ ΤΟΝΟΥΣ: ΆΈΉΊΌΎΏ",
    "αβγδεζηθικλμνξοπρστυφχψω ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ",
]
ENGLISH = [
    "When should I prune my olive trees?",
    "How much water do tomatoes need in the greenhouse?",
    "What is the deadline for the subsidy application?",
    "Olive fly control in summer",
    "hello",
    "ph of the soil",
    "The quick brown fox jumps over the lazy dog.",
    "Can I use copper-based sprays on organic vines?",
    "It's a farmer's market; don't forget the receipts!",
    "Peronospora (downy mildew) spreads in humid weather.",
    "A",
    "I",
    "   leading and trailing spaces   ",
    "multiple    internal     spaces",
    "tabs\tand\nnewlines\r\nand\rcarriage returns",
    "UPPER CASE TEXT AND lower case text",
    "state-of-the-art, e-mail, don't, naive, café, resumé",
    "Question: what's the best fertiliser for wheat? Answer: it depends.",
    "https://example.com/path?query=1&b=2#frag",
    "user@example.org wrote: 'hi'",
    "def f(x):\n    return x ** 2  # square",
    '{"key": [1, 2, 3], "ok": true}',
    "Straße, Æsir, œuvre, ﬁnance, ﬂow, ǆ, ĳ",
]
GREEKLISH = [
    "Pote prepei na psekasw tis elies mou",
    "Poia farmaka epitreponte gia ton peronospora tis ampelou",
    "posa kila lipasma ana stremma gia to sitari",
    "kalimera, exw ena provlima me tis tomates",
    "o dakos tis elias to kalokairi",
    "Ti einai h eniaia enisxysi kai poioi thn pairnoun",
    "ELGA apozimiwnei meta apo xalazi",
    "THELW NA FYTEYSW AMYGDALIES STO XWRAFI",
    "pws tha kopsw ta kladia tis milias",
    "8a mporousa na xrhsimopoihsw kopria?",
    "ksero oti to edafos exei ypsilo pH",
    "gia8e xrono, 3ekina i sodeia",
]
MIXED = [
    "Η εφαρμογή PlantNet αναγνωρίζει φυτά.",
    "Ψέκασμα με Bordeaux mixture τον Μάρτιο",
    "Το pH είναι 6,5 και το EC 2.1 mS/cm",
    "Χρησιμοποίησα το Roundup στα 2 στρέμματα, ok;",
    "Ελαιόλαδο extra virgin από την Κρήτη",
    "Greek Ελληνικά Greeklish Γκρίκλις mixed μικτό",
    "Привет мир, hello, γειά σου κόσμε",
    "日本語のテキストと한국어 텍스트",
    "مرحبا بالعالم שלום עולם",
    "हिन्दी पाठ और தமிழ் உரை",
    "Ελληνικά​με‍μηδενικού πλάτους‌ χαρακτήρες",
    "Αθήνα–Θεσσαλονίκη — 500 km · «εισαγωγικά» “quotes” ‘single’ …",
]
NUMBERS_UNITS = [
    "12345 67890",
    "3,14159 και 3.14159",
    "10 kg/στρέμμα, 2,5 L/ha, 50 mL σε 10 L νερό",
    "€1.250,50 ή $1,250.50 ή 1 250,50 €",
    "25°C, 80% υγρασία, 1013 hPa",
    "0.5 - 1.5 m/s, 1e-3, 1E+10, 0x1F",
    "Τηλέφωνο: +30 210 1234567",
    "15/05/2026, 15-05-2026, 2026-05-15T10:30:00Z",
    "²³ ½ ¼ ¾ ① ② ③ ⑩ ㎏ ㎖ ㎡",
    "１２３ ＡＢＣ ａｂｃ （全角）",
    "1st 2nd 3rd 4th, N°5, №7",
    "٠١٢٣٤٥٦٧٨٩ ०१२३४५६७८९",
]
EMOJI = [
    "🌱🌾🍇 καλή σοδειά!",
    "I love olives 🫒 and tomatoes 🍅",
    "👨‍🌾 αγρότης",
    "👩🏽‍🌾 farmer",
    "🇬🇷 Ελλάδα 🇬🇧 England 🇺🇸",
    "👍🏻 👍🏿 ❤️ ✌️ ☀️",
    "😀😃😄😁😆😅🤣😂",
    "①②③ ✔ ✘ ★ ☆",
    "🏳️‍🌈 and 1️⃣2️⃣3️⃣",
]
MALFORMED = [
    "ab\ud800cd",
    "\udc00 lone low surrogate",
    "high at end \ud83d",
    "pair ok 😀 then lone \ude00x",
    "replacement char � in text",
    "���",
    "nul\x00byte and \x01\x02\x03 controls \x7f \x1b[0m",
    "bom ﻿at start",
    "́ combining mark alone",
    "ά έ ό decomposed tonos",
    "ἔ stacked marks",
    "é̂̃̄̅̆̇̈ many marks",
    "͸͹ unassigned code points ΀",
    " private use \U000f0000",
    "\U0010ffff max code point",
    "  line sep   para sep \u0085 nel",
    " no break spaces em en　ideographic",
    "soft­hyphen and word⁠joiner",
    "각 hangul jamo 가각",
    "ﷺ ﷻ ﬃ ﬀ ⅷ ㍿",
]
SPECIALS = [
    "<s>",
    "</s>",
    "<s>a</s>",
    "<pad> <unk> <mask>",
    "text with <mask> inside",
    "no space<mask>after and before<s>x",
    "<s></s><s></s>",
    "<unknown> <S> </ s> < s>",
    "＜ｓ＞ fullwidth special",
    "<mask><mask>",
    "",
    " ",
    "   ",
    "\n",
]
LONG_BASE = (
    "Η ελιά είναι δέντρο που καλλιεργείται στη Μεσόγειο εδώ και χιλιάδες χρόνια. "
    "Olive trees need pruning every year; the best time is late winter. "
    "Pote prepei na psekasw tis elies mou gia ton dako; "
    "Η συγκομιδή ξεκινά τον Οκτώβριο και τελειώνει τον Ιανουάριο. 🫒 "
)


def long_texts() -> list[tuple[str, str]]:
    """Texts that exceed the 512 token limit (and one that is exactly long enough to need truncation twice over)."""
    return [
        ("long", LONG_BASE * 12),
        ("long", LONG_BASE * 40),
        ("long", "ελιά " * 700),
        ("long", "a " * 800),
        ("long", "Ελληνικά".join(["x"] * 400)),
    ]


def hand_written() -> list[tuple[str, str]]:
    groups = [
        ("greek_monotonic", GREEK_MONOTONIC),
        ("greek_polytonic", GREEK_POLYTONIC),
        ("greek_sigma_case", GREEK_FINAL_SIGMA_CASE),
        ("english", ENGLISH),
        ("greeklish", GREEKLISH),
        ("mixed_script", MIXED),
        ("numbers_units", NUMBERS_UNITS),
        ("emoji", EMOJI),
        ("malformed", MALFORMED),
        ("special_tokens", SPECIALS),
    ]
    return [(cat, text) for cat, texts in groups for text in texts]
