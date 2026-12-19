"""Generate conformance vectors for the mobile ports from the Python reference. Run: python generate.py [outdir].

Output files (JSON, UTF-8): normalise.json, bm25.json, rrf.json, guards.json, gate.json,
prompt.json. Regenerate only on a deliberate behaviour change and bump NORMALISER_VERSION when normalisation changes.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from edge_llm.rag import gate, guards, prompt  # noqa: E402
from edge_llm.rag.bm25 import BM25Index, tokenize  # noqa: E402
from edge_llm.rag.fusion import rrf  # noqa: E402
from edge_llm.text.normalize import normalize  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompt_cases import PROMPT_CASES, PROMPT_ERRORS  # noqa: E402

NORMALISE_INPUTS = [
    "Ο ΛΟΓΟΣ  του Ελαιώνα",
    "Άνθρακας ΐ ϊ ΰ",
    "Ψεκασμός ελιάς",
    "psekasmos elias",
    "Olive FLY  spray",
    "  τρέχον\tκείμενο\n",
    "ΣΑΣ ΑΣ",
    "",
]
BM25_DOCS = [
    "Ο δάκος της ελιάς προσβάλλει τους καρπούς το καλοκαίρι.",
    "Ο ψεκασμός της ελιάς γίνεται με κατάλληλο σκεύασμα.",
    "Το σιτάρι σπέρνεται τον Νοέμβριο.",
    "psekasmos elias me hali",
    "Olive fly control in summer.",
]
BM25_QUERIES = ["δακος ελιας", "Ψεκασμός ελιάς", "psekasmos elias", "olive fly", "τίποτα"]
RRF_RANKINGS = [[["a", "b", "c", "d"], ["c", "a", "e"]], [[1, 2, 3], [3, 2, 1]], [[], ["x"]]]
_REPEAT = "το φυτό " * 12
_CTX = "ο δάκος της ελιάς προσβάλλει τους καρπούς το καλοκαίρι και απαιτεί έγκαιρο ψεκασμό των δέντρων"
GUARD_TEXTS = {
    "repetition": _REPEAT,
    "normal": "Ο ψεκασμός γίνεται νωρίς το πρωί όταν δεν φυσά.",
    "english": "Spray early in the morning when there is no wind.",
    "greeklish": "O psekasmos ginetai noris to proi.",
}

def _prompt_vectors() -> dict[str, object]:
    """Prompt-builder vectors: question/chunks/template -> exact prompt string (UTF-8 byte comparison in Dart)."""
    cases = [{"name": n, "template": t, "question": q, "chunks": c, "prompt": prompt.build_prompt(q, c, t)}
             for n, t, q, c in PROMPT_CASES]  # fmt: skip
    errors = [{"name": n, "template": t, "question": q, "chunks": c} for n, t, q, c in PROMPT_ERRORS]
    return {"system_message": prompt.system_message(), "cases": cases, "errors": errors}


STUDY = ROOT / "results" / "rag" / "gate_calibration.json"


def _ramp(top: float, step: float, n: int = 20) -> list[float]:
    """Synthetic descending cosines: ``top`` then ``n - 1`` values stepping down (no model involved)."""
    return [round(top - step * i, 6) for i in range(n)]


# Synthetic per-variant dense-cosine arrays (candidates = 20) as the pipeline sees them. NOT measured scores: they
# only exercise the maths and the decision rule in Greek, informal Greek (no accents, final sigma as sigma), English
# and Greeklish (two variants: the typed text and its transliteration).
_FLAT = [0.8] * 20
GATE_CASES = {
    "el_in_corpus": [_ramp(0.88, 0.004)],
    "el_off_topic": [_ramp(0.80, 0.0008)],
    "el_informal_in_corpus_ποια_εισαι": [_ramp(0.86, 0.0035)],
    "el_informal_off_topic_ποια_η_πρωτευουσα_τησ_γαλλιασ": [_ramp(0.81, 0.0007)],
    "en_in_corpus": [_ramp(0.84, 0.0012)],
    "en_off_topic": [_ramp(0.79, 0.0005)],
    "greeklish_two_variants_second_wins": [_ramp(0.80, 0.0006), _ramp(0.87, 0.004)],
    "greeklish_two_variants_off_topic": [_ramp(0.80, 0.0006), _ramp(0.82, 0.0009)],
    "ties_all_equal": [_FLAT],
    "single_hit": [[0.9]],
    "no_hits": [[]],
    "no_variants": [],
    "empty_and_real_variant": [[], _ramp(0.86, 0.004)],
    "margin_exactly_quarter": [[0.5] + [0.25] * 19],
}


def _gate_vectors() -> dict[str, object]:
    study = json.loads(STUDY.read_text(encoding="utf-8"))
    configs = {
        "placeholder_cosine": gate.GateConfig.placeholder(),
        "provisional_margin": gate.provisional_from_study(study, "results/rag/gate_calibration.json"),
        "margin_quarter": gate.GateConfig(gate.SCORE_MARGIN, 0.25, gate.PROVISIONAL, "x.json", 1, "INVENTED"),
    }
    cases = []
    for name, variants in GATE_CASES.items():
        per = {
            "s1": gate.best_over_variants([gate.best_cosine(v) for v in variants]),
            "s2": gate.best_over_variants([gate.margin(v) for v in variants]),
            "s3": gate.best_over_variants([gate.zscore(v) for v in variants]),
        }
        decisions = {
            k: gate.refuses(gate.gate_score(c, variants), c.threshold) for k, c in configs.items()
        }
        cases.append({"name": name, "variants": variants, **per, "refuses": decisions})
    return {"configs": {k: c.to_dict() for k, c in configs.items()}, "cases": cases, "resolve": _resolve_vectors()}


def _resolve_vectors() -> list[dict[str, object]]:
    """Which gate a bundle uses given its gate block and its corpus fingerprint (fallback to the placeholder)."""
    fp, other = "ab" * 32, "cd" * 32
    block = gate.GateConfig(gate.SCORE_MARGIN, 0.02, gate.PROVISIONAL, "x.json", 3, "INVENTED",
                            corpus_fingerprint=fp).to_dict()
    no_fp = {k: v for k, v in block.items() if k != "corpus_fingerprint"}
    placeholder = {"score": "cosine", "threshold": 0.4, "status": "placeholder"}
    out = []
    for name, raw, bundle_fp in (("no_block", None, fp), ("matching", block, fp), ("mismatch", block, other),
                                 ("missing_fingerprint", no_fp, fp), ("placeholder_block", placeholder, other)):
        cfg, why = gate.resolve_bundle_gate(raw, bundle_fp)
        out.append({"name": name, "block": raw, "bundle_fingerprint": bundle_fp, "score": cfg.score,
                    "threshold": cfg.threshold, "status": cfg.status, "fallback": why})
    return out


def build() -> dict[str, object]:
    index = BM25Index.build(BM25_DOCS)
    return {
        "normalise": [
            {"in": t, "fold": f, "out": normalize(t, fold_accents=f)} for t in NORMALISE_INPUTS for f in (True, False)
        ],
        "bm25": {
            "docs": BM25_DOCS,
            "k1": index.k1,
            "b": index.b,
            "cases": [
                {"query": q, "tokens": tokenize(q), "scores": [round(s, 9) for s in index.scores(q)]}
                for q in BM25_QUERIES
            ],
        },
        "rrf": [
            {"rankings": r, "k": 60, "order": [i for i, _ in rrf(r)], "scores": [round(s, 12) for _, s in rrf(r)]}
            for r in RRF_RANKINGS
        ],
        "gate": _gate_vectors(),
        "prompt": _prompt_vectors(),
        "guards": {
            "degenerate_repetition": {k: guards.degenerate_repetition(v) for k, v in GUARD_TEXTS.items()},
            "greek_script_ok": {k: guards.greek_script_ok(v) for k, v in GUARD_TEXTS.items()},
            "context": _CTX,
            "lexical_overlap": {
                k: guards.lexical_overlap_with_context(v, _CTX)
                for k, v in {
                    "copy": "ο δάκος της ελιάς προσβάλλει τους καρπούς",
                    "accent_fold": "Ο ΔΑΚΟΣ ΤΗΣ ΕΛΙΑΣ ΠΡΟΣΒΑΛΛΕΙ ΤΟΥΣ",
                    "unrelated": "το σιτάρι σπέρνεται τον Νοέμβριο",
                }.items()
            },
            "not_found": [
                {"score": s, "threshold": 0.3, "out": guards.not_found(s, 0.3)} for s in (None, 0.1, 0.3, 0.9)
            ],
        },
    }


def main(outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    for name, data in build().items():
        (outdir / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent)
