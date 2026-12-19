"""Conformance vectors for the Dart E5Embedder (app/lib/embed/e5_embedder.dart).

Run: python generate_embedder.py        (needs onnxruntime, tokenizers, numpy and the LOCAL, gitignored files below)
Reads (never downloads):
  models/embed/onnx/multilingual-e5-small/int8/model.onnx   the INT8 ONNX encoder the app ships (dynamic QInt8)
  models/multilingual-e5-small/tokenizer.json               pinned tokenizer (falls back to models/embed/...)
Writes embedder_e5_small_int8.json: for ~40 invented Greek / English / Greeklish sentences, each fed with its 'query: '
or 'passage: ' prefix and truncated to MAX_TOKENS tokens (so the file stays small),
  - input_ids          what the tokenizer produced (the Dart test can compare them with the Dart tokenizer),
  - hidden             the REAL int8 model's last_hidden_state for that single sequence, float32, base64, [T, 384],
  - embedding          mean pool over the mask + L2 normalise of that hidden state (numpy, edge_llm.rag.embedders),
and the model sha256 / tokenizer sha256 / registry revision the numbers came from.
The Dart test feeds `hidden` through FakeOnnxSession and checks pooling, normalisation and prefix handling to 1e-5.
Committed only when the JSON is < MAX_BYTES; otherwise the generator refuses (the meta hashes stay the record).
Regenerate only on purpose (new model export, new pinned revision).
"""

from __future__ import annotations

import base64
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))

OUT = HERE / "embedder_e5_small_int8.json"
ONNX_PATH = ROOT / "models" / "embed" / "onnx" / "multilingual-e5-small" / "int8" / "model.onnx"
TOKENIZER_PATHS = (
    ROOT / "models" / "multilingual-e5-small" / "tokenizer.json",
    ROOT / "models" / "embed" / "multilingual-e5-small" / "tokenizer.json",
)
MAX_TOKENS = 14  # including <s> and </s>
MAX_BYTES = 1_500_000
QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "

# (category, text). Invented sentences. Roles alternate query / passage.
SENTENCES: list[tuple[str, str]] = [
    ("greek", "Πότε πρέπει να ραντίσω τις ελιές για δάκο;"),
    ("greek", "Το ψεκασμένο ελαιόλαδο χρειάζεται δύο εβδομάδες αναμονή πριν τη συγκομιδή."),
    ("greek", "Τα φύλλα της τομάτας κιτρινίζουν στις άκρες."),
    ("greek", "Πόσο νερό θέλει το βαμβάκι τον Ιούλιο;"),
    ("greek", "Η άρδευση με σταγόνες μειώνει την κατανάλωση νερού."),
    ("greek", "Ποια λιπάσματα ταιριάζουν στο σιτάρι τον χειμώνα;"),
    ("greek", "Το περονόσπορο εμφανίζεται με υγρό και ζεστό καιρό στα αμπέλια."),
    ("greek", "Πώς κλαδεύω τις αμυγδαλιές μετά την ανθοφορία;"),
    ("greek", "Η αμειψισπορά με όσπρια βελτιώνει το έδαφος."),
    ("greek", "Θέλω να καταπολεμήσω τα ζιζάνια χωρίς φάρμακα."),
    ("greek", "Η ψύχρα τον Απρίλιο κατέστρεψε τα άνθη των ροδακινιών."),
    ("greek", "Ανάλυση εδάφους: το pH είναι 7,8 και η αγωγιμότητα χαμηλή."),
    ("greek", "Ο ψεκασμός γίνεται νωρίς το πρωί, χωρίς άνεμο."),
    ("greek", "Ελληνικά ΑΕΙ ΟΠΕΚΕΠΕ δηλώσεις καλλιεργειών 2026"),
    ("english", "When should I spray olive trees against the olive fruit fly?"),
    ("english", "Drip irrigation reduces water use in cotton fields."),
    ("english", "The tomato leaves are turning yellow at the edges."),
    ("english", "How much nitrogen does winter wheat need per hectare?"),
    ("english", "Downy mildew appears in warm, humid weather on grapevines."),
    ("english", "Prune almond trees right after flowering."),
    ("english", "Crop rotation with legumes improves soil structure."),
    ("english", "Which weeds can I control without herbicides?"),
    ("english", "A late frost in April destroyed the peach blossoms."),
    ("english", "Soil test: pH 7.8, low electrical conductivity."),
    ("english", "Spray early in the morning when there is no wind."),
    ("english", "ok"),
    ("greeklish", "Pote prepei na rantiso tis elies gia dako?"),
    ("greeklish", "Ta fylla tis tomatas kitrinizoun sta akra."),
    ("greeklish", "Posa nera thelei to bambaki ton Iulio;"),
    ("greeklish", "I stagona kai i ardefsi meionei tin katanalosi neroy."),
    ("greeklish", "Poia lipasmata tairiazoun sto sitari ton cheimona?"),
    ("greeklish", "O peronosporos vgainei me zesto kai ygro kairo sta ampelia."),
    ("greeklish", "Pos klado tis amygdalies meta tin anthoforia?"),
    ("greeklish", "Thelo na katapolemiso ta zizania choris farmaka."),
    ("greeklish", "I psychra ton Aprilio katestrepse ta anthi ton rodakinion."),
    ("greeklish", "Analysi edafous: to pH einai 7,8."),
    ("greeklish", "O psekasmos ginetai noris to proi choris anemo."),
    ("greeklish", "ΟΠΕΚΕΠΕ dilosi kalliergeion 2026 poia imerominia"),
    ("greeklish", "Eleolado kai dakos: kathe poso kairo?"),
    ("greeklish", "ntomata, patata, agouri"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def tokenizer_path() -> Path | None:
    return next((p for p in TOKENIZER_PATHS if p.exists()), None)


def b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype="<f4").tobytes()).decode("ascii")


def unb64(s: str, shape: tuple[int, ...]) -> np.ndarray:
    return np.frombuffer(base64.b64decode(s), dtype="<f4").reshape(shape).astype(np.float32)


def prefixed() -> list[tuple[str, str, str]]:
    """(category, role, prefixed text); roles alternate so both prefixes are exercised in every category."""
    out = []
    for i, (cat, text) in enumerate(SENTENCES):
        role = "query" if i % 2 == 0 else "passage"
        out.append((cat, role, (QUERY_PREFIX if role == "query" else PASSAGE_PREFIX) + text))
    return out


def make_tokenizer(path: Path):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(path))
    tok.enable_truncation(max_length=MAX_TOKENS)
    return tok


def make_session(onnx_path: Path):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])


def encode_hidden(sess, ids: list[int]) -> np.ndarray:
    arr = np.asarray([ids], dtype=np.int64)
    (hidden,) = sess.run(["last_hidden_state"], {"input_ids": arr, "attention_mask": np.ones_like(arr)})
    return hidden[0].astype(np.float32)


def pooled(hidden: np.ndarray) -> np.ndarray:
    from edge_llm.rag.embedders import l2_normalise, pool

    mask = np.ones((1, hidden.shape[0]), dtype=np.int64)
    return l2_normalise(pool(hidden[None], mask, "mean"))[0]


def build() -> dict:
    from edge_llm.rag.embedders import load_specs

    tpath = tokenizer_path()
    if tpath is None or not ONNX_PATH.exists():
        raise SystemExit(f"need {ONNX_PATH} and a tokenizer.json under models/ (local, gitignored); no download")
    spec = load_specs()["multilingual-e5-small"]
    tok, sess = make_tokenizer(tpath), make_session(ONNX_PATH)
    rows = []
    for cat, role, text in prefixed():
        ids = tok.encode(text).ids
        hidden = encode_hidden(sess, ids)
        rows.append(
            {
                "category": cat, "role": role, "text": text, "input_ids": ids, "tokens": len(ids),
                "hidden": b64(hidden), "embedding": b64(pooled(hidden)),
            }
        )  # fmt: skip
    return {
        "meta": {
            "model": spec.repo, "revision": spec.revision, "quant": "onnx int8 (ORT dynamic QInt8 weights)",
            "model_sha256": sha256_file(ONNX_PATH), "tokenizer_json_sha256": sha256_file(tpath),
            "onnx_file": "models/embed/onnx/multilingual-e5-small/int8/model.onnx (gitignored)",
            "max_tokens": MAX_TOKENS, "hidden_size": spec.dim, "threads": 1, "pooling": spec.pooling,
            "query_prefix": QUERY_PREFIX, "passage_prefix": PASSAGE_PREFIX,
            "encoding": "float32 little-endian, base64; hidden is [tokens, hidden_size] (one sequence, no padding)",
            "measurement_kind": "conformance vectors, not a measurement; sentences are invented",
        },
        "rows": rows,
    }  # fmt: skip


def main(out: Path = OUT) -> None:
    text = json.dumps(build(), ensure_ascii=True, separators=(",", ":")) + "\n"
    if len(text.encode()) >= MAX_BYTES:
        raise SystemExit(f"fixture would be {len(text.encode())} bytes (>= {MAX_BYTES}): lower MAX_TOKENS")
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out} ({len(text.encode())} bytes, {len(SENTENCES)} sentences)")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else OUT)
