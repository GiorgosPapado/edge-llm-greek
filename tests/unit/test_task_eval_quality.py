"""Task-eval answer-quality scoring and key-fact normalisation (compress/task_eval_quality.py, task_eval.score_answer).

Pure: no weights, GPU or network. Reads the committed v1 set (read only). Greek, English and Greeklish cases.
Run: python -m pytest tests/unit/test_task_eval_quality.py
"""

import json
from pathlib import Path

import pytest

from edge_llm.compress import task_eval as te
from edge_llm.compress import task_eval_quality as q
from edge_llm.rag.prompt import ADVICE_DISCLAIMER, CURRENT_REFUSAL_RULE, NOT_FOUND_SENTENCE

V1 = Path(__file__).resolve().parents[2] / "data" / "eval" / "synthetic_retrieval_v1"
PAIRS = [  # (key fact as written in v1, the same fact written with digits / symbols)
    ("τριάντα πέντε ημέρες", "35 ημέρες"),
    ("δώδεκα γραμμάρια", "12 g"),
    ("δώδεκα ώρες", "12 ώρες"),
    ("εκατό κιλοβάτ", "100 kW"),
    ("ογδόντα τοις εκατό", "80%"),
    ("σαράντα πέντε βαθμούς", "45 °C"),
    ("έξι και μισό βαθμούς Μπριξ", "6,5 βαθμούς Μπριξ"),
    ("βάθος τριών εκατοστών", "βάθος 3 cm"),
    ("δύο ζώα ανά εκατό στρέμματα", "2 ζώα ανά 100 στρέμματα"),
    ("κάθε τρεις ημέρες", "κάθε 3 ημέρες"),
    ("κρύο νερό για εννέα ημέρες", "κρύο νερό για 9 ημέρες"),
    ("ένα προς οκτώ", "1:8"),
    ("ένα τρίτο του φυτού", "1/3 του φυτού"),
    ("ένα αρσενικό δέντρο αρκεί για δέκα θηλυκά", "1 αρσενικό δέντρο αρκεί για 10 θηλυκά"),
]


def _v1_facts() -> set[str]:
    rows = (json.loads(x) for x in (V1 / "key_facts.jsonl").read_text(encoding="utf-8").splitlines() if x.strip())
    return {f for r in rows for f in r["key_facts"]}


@pytest.fixture(scope="module")
def jobs():
    return te.dev_jobs(te.load_eval_set(V1))


@pytest.mark.parametrize(("words", "digits"), PAIRS)
def test_numbers_normalise_both_ways(words, digits):
    assert q.canonical_tokens(words) == q.canonical_tokens(digits)
    assert q.fact_present_normalised(words, f"Η απάντηση είναι: {digits}.")
    assert q.fact_present_normalised(digits, f"Η απάντηση είναι: {words}.")


def test_pairs_cover_real_v1_key_facts_and_every_v1_fact_matches_itself():
    facts = _v1_facts()
    assert {w for w, _ in PAIRS} <= facts, "a pair is not a v1 key fact any more"
    numeric = {f for f in facts if any(t.isdigit() for t in q.canonical_tokens(f))}
    assert {w for w, _ in PAIRS} <= numeric  # each number-word fact really becomes digits
    for f in facts:
        assert q.fact_present_normalised(f, f"Απάντηση: {f.upper()}."), f  # case, accent and final-sigma folding


def test_folding_accents_case_and_final_sigma():
    assert q.fact_present_normalised("αρσενικά φυτά", "ΑΡΣΕΝΙΚΑ ΦΥΤΑ χρειάζονται")
    assert q.fact_present_normalised("μέσα Νοεμβρίου", "μεσα νοεμβριου")
    assert not q.fact_present_normalised("τριάντα πέντε ημέρες", "σαράντα πέντε ημέρες")
    assert not q.fact_present_normalised("εκατό κιλοβάτ", "10 kW")


def test_english_and_greeklish_inputs():
    assert q.canonical_tokens("thirty-five days") == ["35", "d"] == q.canonical_tokens("35 days")
    assert q.canonical_tokens("two hundred forty five") == ["245"]
    assert q.canonical_tokens("H apantisi einai 35 meres") == ["h", "apantisi", "einai", "35", "meres"]
    assert q.canonical_tokens("") == []
    with pytest.raises(ValueError, match="empty key fact"):
        q.fact_present_normalised("", "x")


@pytest.mark.xfail(strict=True, reason="known gap: Greeklish number words are not converted (digits are)")
def test_greeklish_number_words_are_converted():
    assert q.canonical_tokens("trianta pente meres") == q.canonical_tokens("35 meres")


def test_normalised_coverage_is_never_below_the_lexical_one(jobs):
    job = next(j for j in jobs if j.answerable and j.key_facts)
    answers = [" ".join(job.key_facts), "τίποτα σχετικό", "35 12 100", job.gold_text or ""]
    for a in answers:
        norm = q.key_fact_coverage_normalised(a, job.key_facts)
        assert norm >= te.key_fact_coverage(a, job.key_facts)
    with pytest.raises(ValueError, match="needs key facts"):
        q.key_fact_coverage_normalised("x", [])


def test_score_answer_reports_normalised_and_lexical_key_facts_side_by_side(jobs):
    job = next(j for j in jobs if "τριάντα πέντε ημέρες" in j.key_facts or "δώδεκα ώρες" in j.key_facts)
    digits = {"τριάντα πέντε ημέρες": "35 ημέρες", "δώδεκα ώρες": "12 ώρες"}
    answer = " ".join(digits.get(f, f) for f in job.key_facts)
    m = te.score_answer(job, answer)
    assert m["key_fact_coverage"] == 1.0 and m["key_fact_lexical"] < 1.0
    assert m["key_fact_lexical"] <= m["key_fact_coverage"]


# ------------------------------------------------------------ quality flags

COPY = "Το τεστ χρησιμοποιεί ένα πολύ μεγάλο απόσπασμα κειμένου για τον έλεγχο της πλήρους αντιγραφής του."


@pytest.mark.parametrize(
    ("answer", "flag"),
    [
        (NOT_FOUND_SENTENCE, "refused_strict"),
        ("δεν βρήκα αυτή την πληροφορία στις πηγές που διαθέτω", "refused_strict"),  # case/accent/punctuation
        ("", "empty"),
        ("  \n ", "empty"),
        ("[1] [2]", "empty"),
        (ADVICE_DISCLAIMER, "disclaimer_only"),
        (ADVICE_DISCLAIMER + " [1]", "disclaimer_only"),
        ("Ελέγξτε την ετικέτα του προϊόντος και συμβουλευτείτε γεωπόνο.", "disclaimer_only"),
        (CURRENT_REFUSAL_RULE, "prompt_echo"),
        ("Αν τα αποσπάσματα δεν στηρίζουν την απάντηση, γράψε ακριβώς αυτή την πρόταση", "prompt_echo"),
        ("<<<ΠΛΑΙΣΙΟ [1] κείμενο ΠΛΑΙΣΙΟ>>>", "prompt_echo"),
        (f"Η απάντηση: {COPY}", "copy_echo"),
    ],
)
def test_quality_flags_fire(answer, flag):
    f = q.quality_flags(answer, [COPY, "Άλλο κείμενο που δεν σχετίζεται καθόλου με το θέμα της ερώτησης εδώ."], 0.0)
    assert f[flag] == 1.0, (answer, f)
    if flag != "refused_strict":
        assert f["failed"] == 1.0 and f["valid"] == 0.0
    if flag in ("prompt_echo", "copy_echo"):
        assert f["echo"] == 1.0


@pytest.mark.parametrize(
    "answer",
    [
        "Χρειάζονται αρσενικά φυτά σε αναλογία ένα προς οκτώ [1].",
        "The orchard needs one male plant for every eight female plants [1].",
        "Chreiazontai arsenika fita se analogia ena pros okto [1].",
        NOT_FOUND_SENTENCE,
        "Ψεκάστε το πρωί. " + ADVICE_DISCLAIMER,  # content plus the mandatory disclaimer is a normal answer
    ],
)
def test_ordinary_answers_are_not_failed(answer):
    f = q.quality_flags(answer, [COPY], 0.0)
    assert f["failed"] == 0.0 and f["valid"] == 1.0 and f["echo"] == 0.0


def test_a_degenerate_answer_is_not_valid_but_not_counted_failed():
    f = q.quality_flags("Χρειάζονται φυτά [1].", [COPY], 1.0)
    assert f["valid"] == 0.0 and f["failed"] == 0.0


def test_passage_listing_needs_two_passages_but_one_run_is_not_enough():
    p1 = "Η πρώτη παράγραφος μιλάει για την άρδευση των κήπων το καλοκαίρι με λίγο νερό κάθε πρωί."
    p2 = "Η δεύτερη παράγραφος μιλάει για τον ψεκασμό των δέντρων την άνοιξη με ήπιο διάλυμα καθαρού νερού."
    one = "Κατά την πηγή, μιλάει για την άρδευση των κήπων το καλοκαίρι με λίγο νερό."  # 10+ words from p1 only
    both = f"{one} Επίσης για τον ψεκασμό των δέντρων την άνοιξη με ήπιο διάλυμα καθαρού νερού."
    assert not q.is_passage_copy(one, [p1, p2])
    assert q.is_passage_copy(both, [p1, p2])
    assert q.is_passage_copy(p2.upper() + " [1]", [p1, p2])  # whole passage, any case / accent
    assert not q.is_passage_copy("Ναι.", [])


def test_empty_answers_never_show_clean_zeros(jobs):
    job = next(j for j in jobs if j.answerable)
    m = te.score_answer(job, "")
    assert m["empty"] == 1.0 and m["failed"] == 1.0 and m["valid"] == 0.0
    assert m["false_refusal_valid"] is None  # undefined, not 0
    scores = te.score_all(jobs, {j.job_id: "" for j in jobs})
    s = te.summarise(scores, jobs)
    assert s["all"]["empty"] == 1.0 and s["all"]["failed"] == 1.0 and s["answerable"]["n_valid"] == 0
    assert s["answerable"]["false_refusal_valid"] is None


def test_the_shared_scorers_are_unchanged():
    from edge_llm.eval import refusal_metrics as rm

    m = rm.answer_metrics("", [COPY], None, None)
    assert set(m) == {"refused", "refused_broad", "greek_ratio", "citation_valid", "cited", "context_dump",
                      "degenerate", "overlap_gold", "n_words"}  # fmt: skip


# ------------------------------------------------------------ scorer version 2: additive columns

SRC_EL = "Το ακτινίδιο χρειάζεται ένα αρσενικό φυτό για κάθε οκτώ θηλυκά φυτά στον οπωρώνα."
SRC_EN = "The kiwifruit orchard needs one male plant for every eight female plants in the orchard."
SRC_GL = "To aktinidio xreiazetai ena arseniko fyto gia kathe okto thilyka fyta ston oporona."
V2_COLUMNS = ("sentence_copy", "disclaimer_present", "copy_any", "failed_excl_copy")


@pytest.mark.parametrize(
    ("source", "copy", "paraphrase"),
    [
        (SRC_EL, SRC_EL + " [1]", "Χρειάζεται ένα αρσενικό ανά οκτώ θηλυκά [1]."),
        (SRC_EN, SRC_EN.upper() + " [1]", "One male plant per eight females [1]."),
        (SRC_GL, SRC_GL + " [1]", "Xreiazetai ena arseniko ana okto thilyka [1]."),
    ],
    ids=["el", "en", "greeklish"],
)
def test_sentence_copy_vs_paraphrase(source, copy, paraphrase):
    c, p = q.quality_flags(copy, [source], 0.0), q.quality_flags(paraphrase, [source], 0.0)
    assert c["sentence_copy"] == 1.0 and c["copy_any"] == 1.0
    assert p["sentence_copy"] == 0.0 and p["copy_any"] == 0.0
    # one sentence is a sentence copy but not a whole-passage copy when the passage has more text: not `failed`
    long_passage = source + " Δεύτερη πρόταση με άλλο περιεχόμενο που δεν αντιγράφεται από την απάντηση."
    one = q.quality_flags(copy, [long_passage], 0.0)
    assert one["sentence_copy"] == 1.0 and one["copy_echo"] == 0.0 and one["copy_any"] == 1.0
    assert one["failed"] == 0.0 and one["failed_excl_copy"] == 0.0  # nothing else is wrong with it


@pytest.mark.parametrize(
    ("body", "context"),
    [
        ("Ψεκάστε το πρωί με ήπιο διάλυμα [1].", SRC_EL),
        ("Spray in the morning with a mild solution [1].", SRC_EN),
        ("Psekaste to proi me ipio dialyma [1].", SRC_GL),
    ],
    ids=["el", "en", "greeklish"],
)
def test_disclaimer_inside_a_longer_answer_vs_disclaimer_only_vs_refusal(body, context):
    longer = q.quality_flags(f"{body} {ADVICE_DISCLAIMER}", [context], 0.0)
    assert longer["disclaimer_present"] == 1.0 and longer["disclaimer_only"] == 0.0
    assert longer["failed"] == 0.0 and longer["failed_excl_copy"] == 0.0 and longer["valid"] == 1.0
    only = q.quality_flags(ADVICE_DISCLAIMER, [context], 0.0)
    assert only["disclaimer_present"] == 1.0 and only["disclaimer_only"] == 1.0
    assert only["failed"] == 1.0 and only["failed_excl_copy"] == 1.0
    refusal = q.quality_flags(NOT_FOUND_SENTENCE, [context], 0.0)
    assert refusal["disclaimer_present"] == 0.0 and refusal["copy_any"] == 0.0 and refusal["failed"] == 0.0
    assert q.quality_flags(body, [context], 0.0)["disclaimer_present"] == 0.0


def test_failed_excl_copy_ignores_a_passage_copy_but_keeps_failed_and_valid_meaning():
    f = q.quality_flags(f"Η απάντηση: {COPY}", [COPY], 0.0)
    assert f["copy_echo"] == 1.0 and f["failed"] == 1.0 and f["valid"] == 0.0  # unchanged: copies fail
    assert f["failed_excl_copy"] == 0.0 and f["copy_any"] == 1.0
    echo = q.quality_flags(CURRENT_REFUSAL_RULE, [COPY], 0.0)
    assert echo["failed_excl_copy"] == 1.0 and echo["failed"] == 1.0
    assert q.quality_flags("", [COPY], 0.0)["failed_excl_copy"] == 1.0


def test_old_columns_are_unchanged_by_the_new_ones():
    answers = [NOT_FOUND_SENTENCE, "", ADVICE_DISCLAIMER, CURRENT_REFUSAL_RULE, f"Η απάντηση: {COPY}",
               "Χρειάζονται αρσενικά φυτά [1].", "Ψεκάστε το πρωί. " + ADVICE_DISCLAIMER]  # fmt: skip
    for a in answers:
        f = q.quality_flags(a, [COPY], 0.0)
        old_failed = f["empty"] or f["disclaimer_only"] or f["prompt_echo"] or f["copy_echo"]
        assert f["failed"] == float(old_failed)
        assert f["echo"] == float(f["prompt_echo"] or f["copy_echo"])
        assert f["valid"] == float(not old_failed)
    assert q.SCORER_VERSION == 2


def test_score_answer_disclaimer_expected_when_needed_and_key_fact_noncopy(jobs):
    from edge_llm.train.sft_data import needs_disclaimer

    gold_jobs = [j for j in jobs if j.answerable and j.ctx_mode == "gold"]
    need = next(j for j in gold_jobs if needs_disclaimer(f"{j.question} {j.gold_text}"))
    no_need = next(j for j in gold_jobs if not needs_disclaimer(f"{j.question} {j.gold_text}"))
    with_d = " ".join(need.key_facts) + " " + ADVICE_DISCLAIMER
    m = te.score_answer(need, with_d)
    assert m["disclaimer_expected"] == 1.0 and m["disclaimer_when_needed"] == 1.0
    assert m["disclaimer_when_not_needed"] is None and m["key_fact_noncopy"] == m["key_fact_coverage"]
    m = te.score_answer(need, " ".join(need.key_facts))
    assert m["disclaimer_when_needed"] == 0.0
    m = te.score_answer(no_need, " ".join(no_need.key_facts) + " " + ADVICE_DISCLAIMER)
    assert m["disclaimer_expected"] == 0.0 and m["disclaimer_when_needed"] is None
    assert m["disclaimer_when_not_needed"] == 1.0
    copy = te.score_answer(need, need.gold_text or "")
    assert copy["copy_echo"] == 1.0 and copy["key_fact_noncopy"] is None  # a copy is left out
    ooc = next(j for j in jobs if not j.answerable)
    o = te.score_answer(ooc, NOT_FOUND_SENTENCE)
    assert all(o[k] is None for k in ("disclaimer_expected", "disclaimer_when_needed", "key_fact_noncopy"))


def test_summary_has_language_slices_and_denominators(jobs):
    scores = te.score_all(jobs, {j.job_id: NOT_FOUND_SENTENCE for j in jobs})
    s = te.summarise(scores, jobs)
    assert {"lang_el", "lang_el_informal", "lang_en", "lang_greeklish"} <= set(s)
    assert sum(s[f"lang_{x}"]["n"] for x in te.LANGUAGES) == s["all"]["n"]
    assert s["answerable"]["n_false_refusal_valid"] == s["answerable"]["n_valid"]  # a refusal is a valid answer
    assert s["answerable"]["key_fact_noncopy"] is not None and s["all"]["copy_any"] == 0.0


def _fake_scores(ids, defined):
    return {i: {"false_refusal_valid": 0.0 if i in defined else None, "x": 1.0} for i in ids}


def test_denominator_gate_39_vs_14_is_not_comparable_and_50_vs_48_is_normal():
    ids = [f"j{i}" for i in range(50)]
    res = {"n": 14, "mean_diff": 0.1, "verdict": "a higher than b", "excludes_zero": True, "testable": True}
    a, b = _fake_scores(ids, set(ids[:39])), _fake_scores(ids, set(ids[:14]))
    out = te._flag_denominators(dict(res), a, b, "false_refusal_valid")
    assert (out["n_a"], out["n_b"], out["comparable"]) == (39, 14, False)
    assert out["report_verdict"] == "not comparable (denominators 39 vs 14, 14 paired)"
    assert out["verdict"] == "a higher than b" and out["excludes_zero"] is True  # the contrast itself is untouched
    a, b = _fake_scores(ids, set(ids)), _fake_scores(ids, set(ids[:48]))
    out = te._flag_denominators(dict(res, n=48), a, b, "false_refusal_valid")
    assert (out["n_a"], out["n_b"], out["comparable"]) == (50, 48, True)
    assert out["report_verdict"] == "a higher than b"
    few = te._flag_denominators(dict(res, n=19), _fake_scores(ids[:19], set(ids)), _fake_scores(ids[:19], set(ids)),
                                "false_refusal_valid")  # fmt: skip
    assert few["comparable"] is False  # equal denominators but fewer than 20 paired answers
    assert te._flag_denominators(dict(res), a, b, "x") == res  # an unconditional metric is not annotated


def test_contrasts_keep_every_legacy_value_and_only_add_denominator_keys(jobs):
    base = te.score_all(jobs, {j.job_id: " ".join(j.key_facts) or NOT_FOUND_SENTENCE for j in jobs})
    rung = te.score_all(jobs, {j.job_id: j.gold_text or NOT_FOUND_SENTENCE for j in jobs})
    got = te.contrasts_vs_baseline(rung, base, jobs, n_boot=50)
    clusters = {j.job_id: j.cluster for j in jobs}
    added = {"n_a", "n_b", "comparable", "report_verdict"}
    for name, per_metric in got.items():
        ids = {j.job_id for j in jobs if name in j.slices}
        for metric, res in per_metric.items():
            raw = te._gate_clusters(te.contrast(
                {i: v for i, v in rung.items() if i in ids}, {i: v for i, v in base.items() if i in ids},
                metric, clusters, seed=te.SEED, n_boot=50,
            ))  # fmt: skip
            assert {k: v for k, v in res.items() if k not in added} == raw, (name, metric)
            assert (added <= set(res)) == (metric in te.CONDITIONAL_METRICS)


def test_freeze_configs_output_is_identical_with_and_without_the_denominator_keys(jobs, monkeypatch):
    from edge_llm.compress import task_eval_freeze as freeze
    from edge_llm.compress import task_eval_run as run

    def answers(q8: bool):
        return {
            j.job_id: (" ".join(j.key_facts) if j.answerable else NOT_FOUND_SENTENCE)
            + ("" if q8 or sum(map(ord, j.job_id)) % 3 else " " + NOT_FOUND_SENTENCE)
            for j in jobs
        }

    table = {
        te.ConfigKey("qwen3-1.7b", "Q8_0"): te.score_all(jobs, answers(True)),
        te.ConfigKey("qwen3-1.7b", "Q4_K_M"): te.score_all(jobs, answers(False)),
        te.ConfigKey("qwen3-1.7b", "Q5_K_M"): te.score_all(jobs, answers(True)),
    }

    def persisted():  # what the report writes as `frozen` (the per-rung contrast blocks live in `configs`)
        frozen = freeze.freeze_configs(table, jobs, n_boot=50)
        return json.dumps(run.strip_contrasts(frozen), sort_keys=True, default=str)

    flagged = persisted()
    real = te.contrasts_vs_baseline
    extra = {"n_a", "n_b", "comparable", "report_verdict"}

    def stripped(*a, **k):
        return {
            s: {m: {x: y for x, y in r.items() if x not in extra} for m, r in d.items()}
            for s, d in real(*a, **k).items()
        }

    monkeypatch.setattr(te, "contrasts_vs_baseline", stripped)
    assert persisted() == flagged


def test_render_shows_n_c_with_the_denominators_and_keeps_normal_cells():
    from edge_llm.compress import task_eval_render as render

    cell = {"mean_diff": 0.1, "lower": 0.0, "upper": 0.2, "excludes_zero": False, "testable": True, "n": 14}
    nc = render._ci({**cell, "n_a": 39, "n_b": 14, "comparable": False})
    assert nc.startswith("n/c (39 vs 14; 14 paired;") and "descriptive" in nc
    assert render._ci({**cell, "n_a": 50, "n_b": 48, "comparable": True}) == "+0.100 [+0.000, +0.200]"
    assert render._ci({**cell, "testable": False, "comparable": False, "n_a": 1, "n_b": 1}) == "n/t"
    assert render._ci(cell) == "+0.100 [+0.000, +0.200]"  # a result of the older scorer has no flag


def test_cluster_equals_base_qid_one_to_one_on_v1_dev():
    split = json.loads((V1 / "split.json").read_text(encoding="utf-8"))["qids"]
    rows = []
    for name in te.QUESTION_FILES:
        rows += [json.loads(x) for x in (V1 / name).read_text(encoding="utf-8").splitlines() if x.strip()]
    dev = [r for r in rows if split[r["qid"]] == "dev"]
    pairs = {(r["gold"][0], r.get("base_qid") or r["qid"]) for r in dev}
    assert len(pairs) == len({g for g, _ in pairs}) == len({b for _, b in pairs}) == 11
