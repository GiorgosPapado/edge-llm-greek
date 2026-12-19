"""Conformance vectors for the Dart tokenizer (app/lib/embed/), produced by the Hugging Face `tokenizers` library.

Run: python generate_tokenizer.py            (writes tokenizer_e5_small.json when the pinned tokenizer.json is cached,
                                              always writes tokenizer_toy.json + tokenizer_toy.edgetok)
Outputs (ASCII-escaped JSON so lone surrogates survive):
  tokenizer_e5_small.json  vectors for intfloat/multilingual-e5-small @ REVISION (needs models/multilingual-e5-small/
                           tokenizer.json, which is gitignored; Dart tests read the full asset from models/ and skip
                           with a reason when it is missing)
  tokenizer_toy.json       vectors for an INVENTED vocabulary and charsmap (not a subset of any real tokenizer) that run
                           everywhere; exercises Viterbi ties, unknown fusing, specials, truncation, padding and the
                           charsmap/grapheme code path with hand-made rules
  tokenizer_toy.edgetok    the invented vocabulary in the app's EDGETOK1 format (a few KB)
Regenerate only on purpose (new pinned revision or tokenizer behaviour change). Needs `tokenizers`.
"""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import random
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MODEL_DIR = ROOT / "models" / "multilingual-e5-small"
SEED = 20261203
MAX_LENGTH = 512


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


corpus = _load("tokenizer_corpus", HERE / "tokenizer_corpus.py")
asset = _load("build_tokenizer_asset", ROOT / "scripts" / "build_tokenizer_asset.py")


# ---------------------------------------------------------------- reference helpers


def reference_text(text: str) -> str:
    """What the reference sees: lone surrogates cannot cross into Rust, so each becomes ONE U+FFFD (policy shared with
    the Dart tokenizer; Python's own UTF-8 'replace' round trip would emit three)."""
    return "".join("�" if 0xD800 <= ord(c) <= 0xDFFF else c for c in text)


def _fresh(tokenizer_json: str):
    from tokenizers import Tokenizer

    return Tokenizer.from_str(tokenizer_json)


def encode_vectors(tj: str, texts: list[tuple[str, str]], pad_id: int) -> dict:
    tok = _fresh(tj)
    enc = []
    for cat, text in texts:
        e = tok.encode(reference_text(text))
        row = {"category": cat, "text": text, "ids": e.ids}
        if reference_text(text) != text:
            row["reference_text"] = reference_text(text)
        enc.append(row)
    return {"encode": enc, "pad_id": pad_id}


def truncation_vectors(tj: str, texts: list[tuple[str, str]], limits: list[int]) -> list[dict]:
    out = []
    for cat, text in texts:
        for limit in limits:
            tok = _fresh(tj)
            tok.enable_truncation(max_length=limit)
            full = len(_fresh(tj).encode(text).ids)
            out.append(
                {"category": cat, "text": text, "max_length": limit, "full_length": full, "ids": tok.encode(text).ids}
            )
    return out


def padding_vectors(tj: str, texts: list[str], lengths: list[int], pad_id: int) -> list[dict]:
    out = []
    for text in texts:
        for length in lengths:
            tok = _fresh(tj)
            tok.enable_padding(length=length, pad_id=pad_id, pad_token="<pad>")
            tok.enable_truncation(max_length=length)
            e = tok.encode(text)
            out.append({"text": text, "length": length, "ids": e.ids, "attention_mask": e.attention_mask})
    return out


def normalise_vectors(tj: str, strings: list[str]) -> list[dict]:
    norm = _fresh(tj).normalizer
    return [{"in": s, "out": norm.normalize_str(reference_text(s))} for s in strings]


# ---------------------------------------------------------------- text generation


def expand_greek(texts: list[str]) -> list[tuple[str, str]]:
    """Derived Greek variants: decomposed (NFD), upper case, accents stripped, Greek-with-Latin-lookalikes."""
    out = []
    for text in texts:
        nfd = unicodedata.normalize("NFD", text)
        stripped = "".join(c for c in nfd if unicodedata.category(c) != "Mn")
        out += [("greek_nfd", nfd), ("greek_upper", text.upper()), ("greek_unaccented", stripped)]
    return out


def stress_strings(n: int, seed: int) -> list[str]:
    """Random short strings over characters that stress the grapheme + charsmap code (combining marks, jamo...)."""
    rng = random.Random(seed)
    ranges = [(0x20, 0x7F), (0x300, 0x370), (0x370, 0x400), (0x1F00, 0x2000), (0x1100, 0x1200), (0x3130, 0x3190)]
    singles = [
        0x0D,
        0x0A,
        0x09,
        0x200B,
        0x200C,
        0x200D,
        0xFEFF,
        0x2028,
        0x3099,
        0x309A,
        0x1F600,
        0x1F1E6,
        0x1F1E7,
        0x1F3FB,
        0xFF9E,
        0xFF9F,
        0xAC00,
        0xAC01,
        0x0E33,
        0x0E4D,
        0x0600,
        0x2581,
        0xFFFD,
    ]
    pool = [chr(c) for lo, hi in ranges for c in range(lo, hi)] + [chr(c) for c in singles]
    return ["".join(rng.choice(pool) for _ in range(rng.randint(1, 7))) for _ in range(n)]


def codepoint_digest(tj: str) -> dict:
    """sha256 over the normalisation of every non-surrogate code point alone, joined by U+0000-free '\\n' framing."""
    norm = _fresh(tj).normalizer
    h = hashlib.sha256()
    count = 0
    for cp in range(0x110000):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        h.update(norm.normalize_str(chr(cp)).encode("utf-8"))
        h.update(b"\n")
        count += 1
    return {"count": count, "sha256": h.hexdigest(), "framing": "utf8(normalise(chr(cp))) + b'\\n' per code point"}


# ---------------------------------------------------------------- the real model


def real_corpus() -> list[tuple[str, str]]:
    texts = corpus.hand_written()
    texts += expand_greek(corpus.GREEK_MONOTONIC[:12] + corpus.GREEK_POLYTONIC[:4])
    return texts


def build_real(tokenizer_json_path: Path) -> dict:
    import tokenizers

    raw = tokenizer_json_path.read_bytes()
    tj = raw.decode("utf-8")
    cfg = json.loads(tj)
    pad_id = next(t["id"] for t in cfg["added_tokens"] if t["content"] == "<pad>")
    texts = real_corpus() + corpus.long_texts()
    vec = encode_vectors(tj, texts, pad_id)
    short = [t for _, t in texts if len(t) < 200][:40]
    return {
        "meta": {
            "repo": asset.REPO,
            "revision": asset.REVISION,
            "tokenizers_version": tokenizers.__version__,
            "tokenizer_json_sha256": hashlib.sha256(raw).hexdigest(),
            "max_length": MAX_LENGTH,
            "vocab_size": len(cfg["model"]["vocab"]),
            "note": "reference: Hugging Face tokenizers; desktop-only vectors, no phone measurement",
        },
        **vec,
        "truncation": truncation_vectors(tj, corpus.long_texts() + texts[:6], [MAX_LENGTH, 128, 16, 3, 2]),
        "padding": padding_vectors(tj, short[:12], [16, 64], pad_id),
        "normalise": normalise_vectors(tj, [t for _, t in texts] + stress_strings(800, SEED)),
        "codepoint_digest": codepoint_digest(tj),
    }


# ---------------------------------------------------------------- the invented toy tokenizer


def build_trie_units(keys: dict[bytes, int]) -> list[int]:
    """Minimal darts-style double array (same unit layout the reference reads): label in bits 0-7, has-leaf bit 8,
    offset = unit >> 10 (extension bit 9 unused); leaf unit = value | 1<<31 stored at base ^ 0."""
    tree: dict = {}
    for key, value in keys.items():
        node = tree
        for b in key:
            node = node.setdefault(b, {})
        node["leaf"] = value
    used = {0}
    bases: set[int] = set()  # two nodes must never share a base, or a label match could cross parents
    units: dict[int, int] = {}

    def place(node: dict) -> int:
        labels = [b for b in node if b != "leaf"] + ([0] if "leaf" in node else [])
        base = 1
        while base in bases or base in labels or any((base ^ b) in used for b in labels):
            base += 1
        bases.add(base)
        for b in labels:
            used.add(base ^ b)
        if "leaf" in node:
            units[base] = node["leaf"] | (1 << 31)
        for b in labels:
            if b == 0 and "leaf" in node:
                continue
            child = node[b]
            child_base = place(child)
            units[base ^ b] = b | ((1 << 8) if "leaf" in child else 0) | (child_base << 10)
        return base

    root_base = place(tree)
    units[0] = root_base << 10
    size = 256
    while size <= max(units):
        size *= 2
    return [units.get(i, 0) for i in range(size)]


def build_charsmap(rules: dict[str, str]) -> bytes:
    pool = bytearray(b"\0")
    offsets: dict[str, int] = {"": 0}
    keys: dict[bytes, int] = {}
    for src, dst in rules.items():
        if dst not in offsets:
            offsets[dst] = len(pool)
            pool += dst.encode("utf-8") + b"\0"
        keys[src.encode("utf-8")] = offsets[dst]
    units = build_trie_units(keys)
    return (len(units) * 4).to_bytes(4, "little") + b"".join(u.to_bytes(4, "little") for u in units) + bytes(pool)


TOY_RULES = {
    " ": " ",
    "​": " ",
    "\t": " ",
    "\n": " ",
    "\r": " ",
    "▁": " ",
    "　": " ",
    "\u0001": "",
    "ﬁ": "fi",
    "①": "1",
    "Ａ": "A",
    "Ｂ": "B",
    "ǆ": "dž",
    "ά": "ά",
    "ό": "ό",
    "ε": "e",
    "ἀ": "α",
    "Ά": "Ά",
    "é": "é",
    "ı": "i",
}


def toy_vocab() -> list[tuple[str, float]]:
    specials = [("<s>", 0.0), ("<pad>", 0.0), ("</s>", 0.0), ("<unk>", 0.0)]
    pieces: list[tuple[str, float]] = [("▁", -2.0)]
    letters = "abcdefghijklmnopqrstuvwxyz"
    pieces += [(c, -8.0 - 0.01 * i) for i, c in enumerate(letters)]
    pieces += [(c, -9.0 - 0.01 * i) for i, c in enumerate("αβγδεζηθικλμνξοπρσςτυφχψωάέήίόύώ")]
    pieces += [(c, -10.0) for c in "0123456789.,;?!-:'\"()/"]
    pieces += [
        ("▁the", -3.0),
        ("the", -4.0),
        ("ing", -4.5),
        ("▁in", -3.5),
        ("▁a", -3.2),
        ("▁και", -3.0),
        ("▁ελ", -5.0),
        ("ιά", -4.0),
        ("▁ελιά", -4.2),
        ("▁ps", -5.0),
        ("ek", -5.0),
        ("ab", -2.0),
        ("abc", -3.0),
        ("bc", -2.0),
        ("▁ab", -4.0),
        ("fi", -4.0),
        ("▁fi", -6.0),
        ("▁e", -4.0),
        ("▁ά", -4.0),
        ("▁τ", -4.0),
        ("12", -6.0),
        ("▁▁", -5.0),
    ]
    mask = [("<mask>", 0.0)]
    return specials + pieces + mask


def toy_tokenizer_json(charsmap: bytes) -> dict:
    vocab = toy_vocab()
    added = [
        {
            "id": i,
            "content": c,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        }
        for i, (c, _) in enumerate(vocab)
        if c in ("<s>", "<pad>", "</s>", "<unk>", "<mask>")
    ]
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": {
            "type": "Sequence",
            "normalizers": [
                {"type": "Precompiled", "precompiled_charsmap": base64.b64encode(charsmap).decode("ascii")},
                {"type": "Replace", "pattern": {"Regex": " {2,}"}, "content": " "},
            ],
        },
        "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "add_prefix_space": True},
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [
                {"SpecialToken": {"id": "<s>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "</s>", "type_id": 0}},
            ],
            "pair": [],
            "special_tokens": {
                "</s>": {"id": "</s>", "ids": [2], "tokens": ["</s>"]},
                "<s>": {"id": "<s>", "ids": [0], "tokens": ["<s>"]},
            },
        },
        "decoder": {"type": "Metaspace", "replacement": "▁", "add_prefix_space": True},
        "model": {"type": "Unigram", "unk_id": 3, "vocab": [[p, s] for p, s in vocab]},
    }


TOY_REPO = "invented/toy-unigram (not a real model)"
TOY_TEXTS = [
    ("english", "the thing in a fish"),
    ("english", "abc ab bc a b c"),
    ("english", "  spaced   out  "),
    ("english", "ping ek psek abcabc"),
    ("english", "THE Fi fi ﬁ ① 12 123"),
    ("greek", "και ελιά ελιές"),
    ("greek", "άό έ ἔ αβγ Ά"),
    ("greek", "οδός ΟΔΟΣ σς"),
    ("greeklish", "pote prepei na psekasw tis elies"),
    ("greeklish", "kai elia kai fi"),
    ("mixed", "the και in ελιά"),
    ("emoji", "a \U0001f331 b \U0001f1ec\U0001f1f7 c"),
    ("unknown", "͸͹ x ͸ ͹ y"),
    ("unknown", "z中文z"),
    ("unknown", "@#$%"),
    ("whitespace", "a\tb\nc\r\nd e​f　g▁h"),
    ("whitespace", "▁▁lead"),
    ("whitespace", "  "),
    ("whitespace", ""),
    ("whitespace", "\u0001\u0000"),
    ("specials", "<s>a</s>b<mask>c<pad>d<unk>"),
    ("specials", "<s><s>"),
    ("specials", "a <mask> b"),
    ("specials", "x<s"),
    ("specials", "▁<unk>"),
    ("malformed", "ab\ud800cd"),
    ("malformed", "\udc00x"),
    ("malformed", "tail\ud83d"),
    ("malformed", "́ alone"),
    ("malformed", "έ́ two marks"),
    ("malformed", "ά̂"),
    ("malformed", "é é"),
    ("long", "abc " * 30),
    ("long", "the " * 300),
]


def build_toy() -> tuple[dict, bytes]:
    charsmap = build_charsmap(TOY_RULES)
    tok = toy_tokenizer_json(charsmap)
    tj = json.dumps(tok)
    blob = asset.asset_from_tokenizer_json(tok, repo=TOY_REPO, revision="invented", max_length=MAX_LENGTH)
    vec = encode_vectors(tj, TOY_TEXTS, 1)
    stress = stress_strings(600, SEED + 1) + [t for _, t in TOY_TEXTS]
    fixture = {
        "meta": {
            "repo": TOY_REPO,
            "note": "INVENTED vocabulary and rules; exercises the algorithm, not the real model",
        },
        **vec,
        "truncation": truncation_vectors(
            tj, [t for t in TOY_TEXTS if t[0] == "long"] + TOY_TEXTS[:4], [MAX_LENGTH, 16, 5, 2]
        ),
        "padding": padding_vectors(tj, [t for _, t in TOY_TEXTS[:12]], [8, 24], 1),
        "normalise": normalise_vectors(tj, [s for s in stress if "\x00" not in s or s in ("\u0001\u0000",)]),
    }
    return fixture, blob


def dump(obj: dict) -> str:
    return json.dumps(obj, ensure_ascii=True, indent=None, separators=(",", ":")) + "\n"


def main() -> int:
    fixture, blob = build_toy()
    (HERE / "tokenizer_toy.json").write_text(dump(fixture), encoding="ascii")
    (HERE / "tokenizer_toy.edgetok").write_bytes(blob)
    print(f"wrote tokenizer_toy.json ({len(fixture['encode'])} cases) and tokenizer_toy.edgetok ({len(blob)} bytes)")
    src = MODEL_DIR / "tokenizer.json"
    if src.exists():
        real = build_real(src)
        (HERE / "tokenizer_e5_small.json").write_text(dump(real), encoding="ascii")
        print(f"wrote tokenizer_e5_small.json ({len(real['encode'])} encode cases)")
    else:
        print(f"skipped tokenizer_e5_small.json: {src} missing (python scripts/build_tokenizer_asset.py downloads it)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
