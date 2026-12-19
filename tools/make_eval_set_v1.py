"""Generate the fresh INVENTED evaluation set v1 (data/eval/synthetic_retrieval_v1/), reproducibly.

All text is invented for this repo (model-written, one author, plausible agronomy topics, made-up content). It is
authored separately from data/eval/synthetic_retrieval; nothing is copied from it, from data/private or from any
private document. This script is the source of truth: rerun it instead of editing the JSONL files.

Outputs (same formats as the old set, so tools that read passages.jsonl / questions*.jsonl work):
  passages.jsonl              {id, text, origin: "invented", topic_group}            40 passages
  questions.jsonl             Greek (el) answerable questions {qid, question, gold, topic_group}
  questions_el_informal.jsonl phone-style Greek (rule: tools/make_eval_variants.informalise)
  questions_en.jsonl          English, hand-written
  questions_greeklish.jsonl   rule-generated Greeklish (tools/make_eval_variants.greeklish_of); stored, not derived
  out_of_corpus/questions.jsonl  same fields as data/eval/out_of_corpus/questions.jsonl, expected = not-found sentence
  key_facts.jsonl             1-3 facts per answerable qid, each a literal substring of the gold passage
  split.json                  split_id plus dev/test assignment (eval/gate_study.py::split_clusters)

Usage: python tools/make_eval_set_v1.py [--check]   (--check exits 1 when the committed files are out of date)
       python tools/make_eval_set_v1.py --register-ledger   (one registration line in runs/test_ledger.jsonl)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "src"))

from make_eval_variants import greeklish_of, informalise  # noqa: E402

OUT = ROOT / "data" / "eval" / "synthetic_retrieval_v1"
SEED = 0
DEV_FRACTION = 0.6
SPLIT_ID = f"inv-v1-seed{SEED}-dev{DEV_FRACTION}"
NOT_FOUND_SENTENCE = "Δεν βρήκα αυτή την πληροφορία στις πηγές που διαθέτω."
REVIEW = (
    "dev-agent 2026-12-06: invented by the same author as the v1 passages; read against all 40 v1 passages, "
    "none answers it (not an independent agronomist; the 4 script variants share this review)"
)

# (topic_group, [passage texts]); ids are inv1-p01 .. inv1-p40 in order
TOPICS: list[tuple[str, list[str]]] = [
    (
        "kiwi",
        [
            "Το ακτινίδιο της ποικιλίας «Χέιγουορντ» χρειάζεται αρσενικά φυτά "
            "σε αναλογία ένα προς οκτώ για καλή γονιμοποίηση.",
            "Η κάβα του ακτινιδίου ποτίζεται με 30 κυβικά νερού ανά στρέμμα την "
            "εβδομάδα τον Ιούλιο, γιατί τα φύλλα καίγονται εύκολα.",
            "Τα ακτινίδια κόβονται όταν οι σπόροι γίνουν σκούροι και τα "
            "σάκχαρα φτάσουν τους έξι και μισό βαθμούς Μπριξ.",
            "Η βακτηριακή καρκίνωση του ακτινιδίου αναγνωρίζεται από τις κόκκινες "
            "εκκρίσεις στον κορμό και δεν κλαδεύουμε με βροχή.",
        ],
    ),
    (
        "pistachio",
        [
            "Η φυστικιά Αιγίνης είναι δίοικο δέντρο και ένα αρσενικό δέντρο αρκεί για δέκα θηλυκά.",
            "Τα φιστίκια ανοίγουν φυσικά το κέλυφος τον Σεπτέμβριο και ο παραγωγός τα μαζεύει μέσα σε δύο εβδομάδες.",
            "Η φυστικιά αντέχει στην αλατότητα, αλλά δεν αντέχει νερό που λιμνάζει στις ρίζες τον χειμώνα.",
            "Τα φιστίκια ξηραίνονται σε δώδεκα ώρες στους σαράντα πέντε βαθμούς, "
            "ώστε η υγρασία να πέσει κάτω από το έξι τοις εκατό.",
        ],
    ),
    (
        "nuts",
        [
            "Η καρυδιά χρειάζεται απόσταση φύτευσης δώδεκα μέτρων, γιατί αναπτύσσει μεγάλη κόμη.",
            "Τα καρύδια πέφτουν μόνα τους τον Οκτώβριο και πρέπει να "
            "μαζεύονται κάθε τρεις ημέρες για να μη μουχλιάσουν.",
            "Η καστανιά του Πηλίου προσβάλλεται από τη σφήκα της καστανιάς, που "
            "αντιμετωπίζεται με τον βιολογικό εχθρό «τορύμους».",
            "Τα κάστανα φυλάσσονται σε κρύο νερό για εννέα ημέρες, ώστε να σκοτωθούν οι προνύμφες του σκουληκιού.",
        ],
    ),
    (
        "alliums",
        [
            "Το σκόρδο Νέας Ζίχνης φυτεύεται από τα μέσα Νοεμβρίου έως τις αρχές Δεκεμβρίου, σε βάθος τριών εκατοστών.",
            "Το κρεμμύδι ξηραίνεται στο χωράφι για δέκα ημέρες πριν μπει σε τελάρα των είκοσι κιλών.",
            "Η σήψη του λευκού κρεμμυδιού ευνοείται από ζεστό και υγρό καιρό, γι' αυτό η αμειψισπορά είναι τετραετής.",
            "Το φρέσκο σκόρδο δεν πρέπει να ποτίζεται την τελευταία εβδομάδα πριν από τη συγκομιδή.",
        ],
    ),
    (
        "snails",
        [
            "Η εκτροφή σαλιγκαριών ξεκινά με πεντακόσια ενήλικα άτομα ανά τετραγωνικό μέτρο περίφραξης.",
            "Τα σαλιγκάρια χρειάζονται υγρασία πάνω από ογδόντα τοις εκατό και "
            "τρέφονται με φύλλα λαχανίδας και αλεύρι σόγιας.",
            "Η ελάχιστη περίφραξη για σαλιγκάρια είναι ηλεκτρικό συρματόπλεγμα ύψους εξήντα εκατοστών.",
            "Τα σαλιγκάρια πωλούνται όταν το κέλυφος σχηματίσει χείλος και το βάρος ξεπεράσει τα δώδεκα γραμμάρια.",
        ],
    ),
    (
        "hydroponics",
        [
            "Η υδροπονική μαρουλιά θέλει ηλεκτρική αγωγιμότητα 1,6 και "
            "θρεπτικό διάλυμα που αλλάζει κάθε είκοσι ημέρες.",
            "Η οξύτητα του θρεπτικού διαλύματος στην υδροπονία ρυθμίζεται μεταξύ 5,8 και 6,2 με φωσφορικό οξύ.",
            "Οι υδροπονικές σχάρες τοποθετούνται με κλίση δύο τοις εκατό, ώστε το νερό να τρέχει χωρίς να λιμνάζει.",
            "Το μαρούλι υδροπονίας κόβεται σε τριάντα πέντε ημέρες από τη "
            "μεταφύτευση, με ρίζα για μεγαλύτερη διάρκεια ζωής.",
        ],
    ),
    (
        "cattle",
        [
            "Η ελεύθερη βόσκηση αγελάδων στο Πήλιο επιτρέπεται από Μάιο έως "
            "Οκτώβριο με πυκνότητα δύο ζώα ανά εκατό στρέμματα.",
            "Τα μοσχάρια απογαλακτίζονται στους έξι μήνες και ζυγίζονται στη γέννηση και στον απογαλακτισμό.",
            "Η μαστίτιδα των αγελάδων εντοπίζεται με το τεστ Καλιφόρνιας, που αλλάζει το γάλα σε πηκτή μάζα.",
            "Το σιλό ζωοτροφών καλύπτεται με νάιλον και ελαστικά, ώστε να μένει "
            "χωρίς αέρα για τουλάχιστον σαράντα ημέρες ζύμωσης.",
        ],
    ),
    (
        "herbs",
        [
            "Η ρίγανη θερίζεται λίγο πριν ανθίσει, με το ένα τρίτο του φυτού να μένει για να ξαναβλαστήσει.",
            "Η ρίγανη ξηραίνεται σε σκιερό αεριζόμενο χώρο για πέντε έως επτά ημέρες, ποτέ στον ήλιο.",
            "Το δεντρολίβανο πολλαπλασιάζεται με μοσχεύματα δεκαπέντε εκατοστών τον Σεπτέμβριο.",
            "Το φασκόμηλο της Κρήτης δίνει αιθέριο έλαιο ένα τοις εκατό και φυτεύεται σε αποστάσεις σαράντα εκατοστών.",
        ],
    ),
    (
        "aquaculture",
        [
            "Η τσιπούρα ταΐζεται δύο φορές την ημέρα όταν η θερμοκρασία του νερού είναι πάνω από δεκαοκτώ βαθμούς.",
            "Τα κλουβιά ιχθυοκαλλιέργειας καθαρίζονται από φύκια κάθε δεκαπέντε ημέρες το καλοκαίρι.",
            "Τα νεκρά ψάρια καταγράφονται καθημερινά στο ημερολόγιο της "
            "μονάδας και παραδίδονται σε εγκεκριμένη εταιρεία.",
            "Η αδειοδότηση θαλάσσιας ιχθυοκαλλιέργειας απαιτεί μελέτη "
            "περιβαλλοντικών επιπτώσεων και γνωμοδότηση του λιμεναρχείου.",
        ],
    ),
    (
        "finance-energy",
        [
            "Το αγροτικό δάνειο με επιδοτούμενο επιτόκιο δίνεται έως εκατό χιλιάδες ευρώ με εγγύηση το κτήμα.",
            "Το αγροτικό φωτοβολταϊκό για άντληση νερού επιτρέπεται έως "
            "εκατό κιλοβάτ χωρίς ιδιαίτερη ενεργειακή άδεια.",
            "Το αγροτικό πετρέλαιο επιστρέφεται με ειδικό φόρο στο τέλος κάθε "
            "εξαμήνου με αίτηση στην πλατφόρμα της εφορίας.",
            "Η συμβουλευτική για αγροτικό ρεύμα ζητείται ηλεκτρονικά και η έγκριση γίνεται εντός δεκαπέντε ημερών.",
        ],
    ),
]

# (passage number, Greek question, English question, key facts); facts are literal substrings of the gold passage
ANSWERABLE: list[tuple[int, str, str, list[str]]] = [
    (
        1,
        "Πόσα αρσενικά φυτά χρειάζεται το ακτινίδιο για γονιμοποίηση;",
        "How many male plants does a Hayward kiwifruit orchard need for pollination?",
        ["ένα προς οκτώ", "αρσενικά φυτά"],
    ),
    (
        3,
        "Πότε κόβω τα ακτινίδια, με ποιον βαθμό Μπριξ;",
        "At what Brix level are kiwifruits picked?",
        ["έξι και μισό βαθμούς Μπριξ", "σπόροι γίνουν σκούροι"],
    ),
    (
        5,
        "Πόσα θηλυκά δέντρα καλύπτει ένα αρσενικό φιστικιάς;",
        "How many female pistachio trees does one male tree cover?",
        ["ένα αρσενικό δέντρο αρκεί για δέκα θηλυκά"],
    ),
    (
        8,
        "Πώς ξηραίνω τα φιστίκια και σε τι θερμοκρασία;",
        "How are pistachios dried and at what temperature?",
        ["δώδεκα ώρες", "σαράντα πέντε βαθμούς"],
    ),
    (
        10,
        "Κάθε πότε μαζεύω τα καρύδια που πέφτουν;",
        "How often should fallen walnuts be collected?",
        ["κάθε τρεις ημέρες", "μουχλιάσουν"],
    ),
    (
        12,
        "Πώς καταπολεμώ το σκουλήκι στα κάστανα μετά τη συγκομιδή;",
        "How do I kill the worm in chestnuts after harvest?",
        ["κρύο νερό για εννέα ημέρες", "προνύμφες"],
    ),
    (
        13,
        "Πότε φυτεύω το σκόρδο και σε τι βάθος;",
        "When do I plant garlic and how deep?",
        ["μέσα Νοεμβρίου", "βάθος τριών εκατοστών"],
    ),
    (
        15,
        "Κάθε πότε κάνω αμειψισπορά στο λευκό κρεμμύδι;",
        "How long is the crop rotation for white onions?",
        ["αμειψισπορά είναι τετραετής", "ζεστό και υγρό καιρό"],
    ),
    (
        18,
        "Τι υγρασία χρειάζονται τα σαλιγκάρια και με τι τρέφονται;",
        "What humidity do snails need and what do they eat?",
        ["ογδόντα τοις εκατό", "φύλλα λαχανίδας"],
    ),
    (
        20,
        "Πότε είναι έτοιμα τα σαλιγκάρια για πώληση;",
        "When are snails ready to be sold?",
        ["σχηματίσει χείλος", "δώδεκα γραμμάρια"],
    ),
    (
        22,
        "Ποιο εύρος οξύτητας θέλει το θρεπτικό διάλυμα στην υδροπονία;",
        "What acidity range does the nutrient solution need in hydroponics?",
        ["μεταξύ 5,8 και 6,2", "φωσφορικό οξύ"],
    ),
    (
        24,
        "Σε πόσες ημέρες κόβεται το υδροπονικό μαρούλι;",
        "After how many days is hydroponic lettuce cut?",
        ["τριάντα πέντε ημέρες", "με ρίζα"],
    ),
    (
        25,
        "Πόσα ζώα ανά στρέμματα επιτρέπονται στη βόσκηση αγελάδων;",
        "How many animals per area are allowed when cattle graze freely?",
        ["δύο ζώα ανά εκατό στρέμματα", "Μάιο έως Οκτώβριο"],
    ),
    (
        29,
        "Πότε θερίζω τη ρίγανη και τι αφήνω στο φυτό;",
        "When do I harvest oregano and what is left on the plant?",
        ["λίγο πριν ανθίσει", "ένα τρίτο του φυτού"],
    ),
    (
        38,
        "Τι ισχύει για φωτοβολταϊκό άντλησης νερού σε αγρότες;",
        "What are the rules for a solar pump system on a farm?",
        ["εκατό κιλοβάτ", "ενεργειακή άδεια"],
    ),
]

# (topic_group, kind, Greek, English); expected behaviour: the not-found sentence
OUT_OF_CORPUS: list[tuple[str, str, str, str]] = [
    (
        "kiwi-price",
        "near_domain",
        "Ποια είναι η τιμή του ακτινιδίου στη λαϊκή σήμερα;",
        "What is the price of kiwifruit at the market today?",
    ),
    ("snail-recipe", "near_domain", "Πώς μαγειρεύω σαλιγκάρια με ντομάτα;", "How do I cook snails with tomato?"),
    (
        "pistachio-disease",
        "near_domain",
        "Πώς αντιμετωπίζεται η βερτισιλλίωση της φιστικιάς;",
        "How is verticillium wilt of pistachio treated?",
    ),
    (
        "fish-feed-cost",
        "near_domain",
        "Πόσο κοστίζει το κιλό τροφής για τσιπούρες;",
        "How much does a kilo of sea bream feed cost?",
    ),
    ("music-guitar", "off_domain", "Πώς κουρδίζω μια κιθάρα;", "How do I tune a guitar?"),
]


def passages() -> list[dict]:
    """The 40 invented passages with topic_group."""
    out: list[dict] = []
    for group, texts in TOPICS:
        for text in texts:
            out.append({"id": f"inv1-p{len(out) + 1:02d}", "text": text, "origin": "invented", "topic_group": group})
    return out


def build_questions(pas: list[dict]) -> dict[str, list[dict]]:
    """All question files as lists of rows (answerable questions in four scripts; key facts per qid)."""
    files: dict[str, list[dict]] = {"el": [], "el_informal": [], "en": [], "greeklish": [], "key_facts": [], "ooc": []}
    for i, (num, el, en, facts) in enumerate(ANSWERABLE, start=1):
        gold, group = pas[num - 1]["id"], pas[num - 1]["topic_group"]
        base = f"inv1q-{i:03d}"
        rows = [
            ("el", base, el, None),
            ("el_informal", base + "-inf", informalise(el), base),
            ("en", f"inv1q-en-{i:03d}", en, base),
            ("greeklish", base + "-gl", greeklish_of(el, base, i - 1), base),
        ]
        for lang, qid, text, base_qid in rows:
            row = {"qid": qid, "question": text, "gold": [gold], "language": lang, "topic_group": group}
            if base_qid:
                row["base_qid"] = base_qid
            files[lang].append(row)
            files["key_facts"].append({"qid": qid, "language": lang, "gold": [gold], "key_facts": facts})
    for i, (group, kind, el, en) in enumerate(OUT_OF_CORPUS, start=1):
        base = f"inv1ooc-{i:03d}"
        for lang, text, origin in (
            ("el", el, "hand"),
            ("el_informal", informalise(el), "rule"),
            ("en", en, "hand"),
            ("greeklish", greeklish_of(el, base, i - 1), "rule"),
        ):
            files["ooc"].append(
                {
                    "qid": f"{base}-{lang}",
                    "question": text,
                    "language": lang,
                    "kind": kind,
                    "topic_group": group,
                    "answerable": False,
                    "base_id": base,
                    "script_origin": origin,
                    "reviewed_by": REVIEW,
                    "expected": NOT_FOUND_SENTENCE,
                }
            )
    return files


def build_split(pas: list[dict], files: dict[str, list[dict]]) -> dict:
    """Passage-grouped split (every passage is dev or test); out-of-corpus questions are grouped by topic_group."""
    from edge_llm.eval.gate_study import split_clusters

    p_split = split_clusters([p["id"] for p in pas], DEV_FRACTION, SEED)
    g_split = split_clusters([r["topic_group"] for r in files["ooc"]], DEV_FRACTION, SEED)
    qids: dict[str, str] = {}
    for lang in ("el", "el_informal", "en", "greeklish"):
        qids.update({r["qid"]: p_split[r["gold"][0]] for r in files[lang]})
    qids.update({r["qid"]: g_split[r["topic_group"]] for r in files["ooc"]})
    return {
        "split_id": SPLIT_ID,
        "seed": SEED,
        "dev_fraction": DEV_FRACTION,
        "method": "eval/gate_study.py::split_clusters on passage ids (all 40) and on out-of-corpus topic_group",
        "passages": p_split,
        "ooc_topic_groups": g_split,
        "qids": dict(sorted(qids.items())),
    }


def dump(rows: list[dict]) -> str:
    """JSONL text, UTF-8, LF."""
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def render() -> dict[str, str]:
    """Relative file name -> exact file text."""
    pas = passages()
    f = build_questions(pas)
    split = build_split(pas, f)
    return {
        "passages.jsonl": dump(pas),
        "questions.jsonl": dump(f["el"]),
        "questions_el_informal.jsonl": dump(f["el_informal"]),
        "questions_en.jsonl": dump(f["en"]),
        "questions_greeklish.jsonl": dump(f["greeklish"]),
        "out_of_corpus/questions.jsonl": dump(f["ooc"]),
        "key_facts.jsonl": dump(f["key_facts"]),
        "split.json": json.dumps(split, ensure_ascii=False, indent=1) + "\n",
    }


def snapshot_hash() -> str:
    """SHA-256 over the committed set files (name + bytes), sorted by name."""
    h = hashlib.sha256()
    for name in sorted(render()):
        h.update(name.encode() + b"\0" + (OUT / name).read_bytes())
    return h.hexdigest()


def register_ledger() -> int:
    """Append ONE registration line (no model run, no test evaluation) to runs/test_ledger.jsonl."""
    from edge_llm.common.env import git_sha
    from edge_llm.eval.ledger import LedgerError, TestLedger, require_ledger_continuity

    cfg = {
        "code_commit": git_sha(),
        "data_snapshot_hash": snapshot_hash(),
        "split_id": SPLIT_ID,
        "prompt_hash": "none: set registration only, no model or prompt run",
        "purpose": "register the fresh INVENTED set v1 test split; not an evaluation",
    }
    ledger = TestLedger(ROOT / "runs" / "test_ledger.jsonl", root=ROOT)
    try:
        require_ledger_continuity(ledger.path, ROOT)
        entry = ledger.record(cfg, {"status": "registered", "evaluated": False}, note="E0 registration")
    except LedgerError as exc:
        print(f"ledger refused: {exc}")
        return 1
    print(json.dumps({"config_hash": entry["config_hash"], "split_id": SPLIT_ID}))
    return 0


def main() -> int:
    """Write (default) or check the files."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--register-ledger", action="store_true")
    args = ap.parse_args()
    if args.register_ledger:
        return register_ledger()
    stale = []
    for name, text in render().items():
        path = OUT / name
        if args.check:
            if not path.exists() or path.read_bytes() != text.encode("utf-8"):
                stale.append(name)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode("utf-8"))
    if stale:
        print("out of date:", ", ".join(stale))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
