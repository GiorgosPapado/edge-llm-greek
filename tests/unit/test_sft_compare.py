"""Unit tests of the SFT-vs-base comparison and the blind A/B sheet (synthetic cache data: no weights, no GPU)."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import pytest

from edge_llm.compress.task_eval import ConfigKey, Job
from edge_llm.compress.task_eval_quality import has_disclaimer, is_sentence_copy
from edge_llm.rag.prompt import ADVICE_DISCLAIMER, NOT_FOUND_SENTENCE
from edge_llm.train import sft_compare as sc

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ("el", "el_informal", "greeklish", "en")
QUESTIONS = {
    "el": "Κάθε πότε ποτίζεται η καλλιέργεια;",
    "el_informal": "Ρε φίλε, κάθε πότε το ποτίζω;",
    "greeklish": "Kathe pote potizetai i kalliergeia?",
    "en": "How often should the crop be watered?",
}
N_ANSWERABLE, N_OOC = 12, 3
BASE, SFT = "qwen3-1.7b", "qwen3-1.7b+sft-aaaa1111"


def _passage(i: int) -> str:
    return f"Η καλλιέργεια {i} θέλει πότισμα κάθε {i + 2} ημέρες το καλοκαίρι. Το χειμώνα δεν χρειάζεται νερό."


def make_jobs() -> list[Job]:
    jobs: list[Job] = []

    def job(qid: str, mode: str, i: int, answerable: bool, ctx: tuple[str, ...], ids: tuple[str, ...]) -> Job:
        gold = f"p{i}" if answerable else None
        return Job(
            job_id=f"{qid}|{mode}", qid=qid, language=SCRIPTS[i % 4], ctx_mode=mode, answerable=answerable,
            question=QUESTIONS[SCRIPTS[i % 4]], context=ctx, context_ids=ids, gold_id=gold,
            gold_text=_passage(i) if answerable else None,
            gold_index=(ids.index(gold) + 1) if gold in ids else None, cluster=gold or f"topic{i}",
            key_facts=(f"{i + 2} ημέρες",) if answerable else (), prompt="p", prompt_sha256="x", side="dev",
        )  # fmt: skip

    for i in range(N_ANSWERABLE):
        jobs.append(job(f"q{i}", "gold", i, True, (_passage(i),), (f"p{i}",)))
        other = (i + 1) % N_ANSWERABLE
        jobs.append(job(f"q{i}", "top4", i, True, (_passage(other),), (f"p{other}",)))  # gold absent
    for i in range(N_OOC):
        jobs.append(job(f"o{i}", "top4", i, False, (_passage(i),), (f"p{i}",)))
    return jobs


def base_answer(j: Job) -> str:
    return NOT_FOUND_SENTENCE if not j.answerable else f"Χρειάζεται πότισμα κάθε {j.key_facts[0]} [1]."


def sft_answer(j: Job) -> str:
    if not j.answerable:
        return "Δεν ξέρω."
    return j.context[0] + " " + ADVICE_DISCLAIMER  # copies the passage and appends the disclaimer


def make_entry(label_model: str, quant: str, answers: dict[str, str], jobs: list[Job], imat: str = "none") -> dict:
    return {
        "complete": True, "answers": answers, "stop_types": {k: "eos" for k in answers}, "hit_limit": 0,
        "artefact": {"model": label_model, "quant": quant, "imatrix_id": imat, "source": "own", "sha256": "s" + quant},
        "prompt_set_sha256": "ps", "split_id": "sp", "data_snapshot_hash": "ds",
    }  # fmt: skip


PLAN = {"prompt_set_sha256": "ps", "split_id": "sp", "data_snapshot_hash": "ds", "n_jobs": 0}


@pytest.fixture
def jobs() -> list[Job]:
    return make_jobs()


@pytest.fixture
def entries(jobs):
    out = {}
    for quant in ("Q8_0", "Q4_K_M"):
        imat = "greek" if quant == "Q4_K_M" else "none"
        out[ConfigKey(BASE, quant, imat)] = make_entry(
            BASE, quant, {j.job_id: base_answer(j) for j in jobs}, jobs, imat
        )
        out[ConfigKey(SFT, quant, imat)] = make_entry(SFT, quant, {j.job_id: sft_answer(j) for j in jobs}, jobs, imat)
    return out


# ---------------------------------------------------------------- pairing


def test_pairs_match_quant_and_imatrix(entries):
    pairs = sc.rung_pairs(list(entries))
    assert len(pairs) == 2
    for base, sft in pairs:
        assert base.model == BASE and sft.model == SFT
        assert (base.quant, base.imatrix_id) == (sft.quant, sft.imatrix_id)


def test_sft_without_base_is_an_error(entries):
    del entries[ConfigKey(BASE, "Q8_0", "none")]
    with pytest.raises(sc.SftCompareError, match="no base rung"):
        sc.rung_pairs(list(entries))


def test_entries_must_cover_all_jobs(entries, jobs):
    key = ConfigKey(SFT, "Q8_0", "none")
    del entries[key]["answers"][jobs[0].job_id]
    with pytest.raises(sc.SftCompareError, match="do not cover"):
        sc.check_entries(entries, jobs, PLAN)


def test_load_cache_rejects_other_version(tmp_path):
    p = tmp_path / "results.json"
    p.write_text(json.dumps({"version": 1, "entries": {}}), encoding="utf-8")
    with pytest.raises(sc.SftCompareError):
        sc.load_cache(p)
    with pytest.raises(sc.SftCompareError):
        sc.load_cache(tmp_path / "missing.json")


def test_gpu_entries_keys_by_artefact(tmp_path, jobs):
    e = make_entry(BASE, "Q8_0", {}, jobs)
    p = tmp_path / "results.json"
    p.write_text(
        json.dumps(
            {
                "version": 2,
                "entries": {"gpu:b1|x.gguf": e, "cpu:b1|x.gguf": e, "gpu:b1|y.gguf": {**e, "complete": False}},
            }
        ),
        encoding="utf-8",
    )
    got = sc.gpu_entries(sc.load_cache(p))
    assert list(got) == [ConfigKey(BASE, "Q8_0", "none")]


# ---------------------------------------------------------------- metrics


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (ADVICE_DISCLAIMER, True),
        ("Κάθε 5 ημέρες. " + ADVICE_DISCLAIMER.upper(), True),
        ("Η απάντηση είναι ενημερωτική.", False),  # only part of it
        ("Kathe 5 imeres. The answer is informative and is not agronomic advice.", False),  # English / Greeklish
        ("", False),
    ],
)
def test_has_disclaimer(text, expected):
    assert has_disclaimer(text) is expected


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("Η καλλιέργεια 3 θέλει πότισμα κάθε 5 ημέρες το καλοκαίρι.", True),  # Greek, verbatim sentence
        (
            "Ναι: η καλλιέργεια 3 θέλει πότισμα κάθε 5 ημέρες το καλοκαίρι. [1]",
            True,
        ),  # the copied run is most of the answer
        ("Watering every 5 days in summer.", False),  # English paraphrase
        ("I kalliergeia 3 theli potisma kathe 5 imeres to kalokairi.", False),  # Greeklish is not a Greek-word copy
        ("", False),
    ],
)
def test_is_sentence_copy(answer, expected):
    ctx = (_passage(3),)
    assert is_sentence_copy(answer, ctx) is expected


def test_rung_scores_extra_metrics(jobs, entries):
    s = sc.rung_scores(jobs, entries[ConfigKey(SFT, "Q8_0", "none")])
    gold = next(j for j in jobs if j.answerable and j.ctx_mode == "gold")
    m = s[gold.job_id]
    assert m["copy_echo"] == 1.0 and m["disclaimer_present"] == 1.0
    # a whole two-sentence passage is a passage copy; one sentence plus the disclaimer is a sentence copy too
    assert is_sentence_copy(_passage(0).split(". ")[0] + ". " + ADVICE_DISCLAIMER, (_passage(0),))
    assert m["key_fact_coverage"] == 1.0 and m["key_fact_noncopy"] is None  # a copy is left out of non-copy key-fact
    assert m["hit_limit"] == 0.0 and m["answer_chars"] == float(len(sft_answer(gold)))
    ooc = next(j for j in jobs if not j.answerable)
    assert s[ooc.job_id]["key_fact_noncopy"] is None and s[ooc.job_id]["correct_refusal"] == 0.0


def test_hit_limit_is_none_without_stop_types(jobs, entries):
    e = dict(entries[ConfigKey(SFT, "Q8_0", "none")], stop_types={})
    assert sc.rung_scores(jobs, e)[jobs[0].job_id]["hit_limit"] is None


# ---------------------------------------------------------------- comparison


def test_compare_delta_direction_and_n_t_rule(jobs, entries):
    r = sc.build_results(jobs, PLAN | {"n_jobs": len(jobs)}, entries, n_boot=200)
    assert r["answerable_clusters"] == 12 and r["ooc_topic_groups"] == 3
    blk = next(b for b in r["comparisons"] if b["quant"] == "Q8_0")
    assert blk["base"] == f"{BASE}/Q8_0" and blk["sft"] == f"{SFT}/Q8_0"
    copy = blk["contrasts"]["all"]["copy_echo"]
    assert copy["mean_diff"] > 0.5 and copy["testable"] is True  # 12 + 3 clusters
    assert blk["contrasts"]["answerable"]["key_fact_coverage"]["testable"] is True
    ooc = blk["contrasts"]["ooc_top4"]["correct_refusal"]  # 3 topic groups < 8
    assert ooc["testable"] is False and ooc["excludes_zero"] is None and "not testable" in ooc["verdict"]
    md = sc.render_tables(r)
    assert "n/t" in md and "Q4_K_M+imat-greek: SFT minus base" in md and "Q8_0: SFT minus base" in md
    assert any("'failed' counts copying as a failure" in n for n in r["scorer_notes"])


def test_bootstrap_is_deterministic_for_a_seed(jobs, entries):
    plan = PLAN | {"n_jobs": len(jobs)}
    a = sc.build_results(jobs, plan, entries, n_boot=300, seed=7)
    b = sc.build_results(jobs, plan, entries, n_boot=300, seed=7)
    assert a == b
    assert "seed 7" in a["contrast_method"]


# ---------------------------------------------------------------- blind sheet


def _answers(jobs):
    return {j.job_id: base_answer(j) for j in jobs}, {j.job_id: sft_answer(j) for j in jobs}


def test_sheet_selection_is_stratified_seeded_and_sized(jobs):
    base, sft = _answers(jobs)
    a = sc.select_sheet_jobs(jobs, base, sft, n=24, seed=0)
    b = sc.select_sheet_jobs(jobs, base, sft, n=24, seed=0)
    assert [j.job_id for j in a] == [j.job_id for j in b] and len(a) == len({j.job_id for j in a}) == 24
    assert {j.language for j in a} == set(SCRIPTS)  # el, el_informal, greeklish, en all present
    assert {sc.sheet_slice(j) for j in a} == {"gold", "top4_no_gold", "ooc"}
    c = sc.select_sheet_jobs(jobs, base, sft, n=24, seed=1)
    assert [j.job_id for j in a] != [j.job_id for j in c]


def test_sheet_key_matches_the_columns_and_hides_the_rung(jobs, tmp_path):
    base, sft = _answers(jobs)
    picked = sc.select_sheet_jobs(jobs, base, sft, n=24, seed=3)
    sheet, key = sc.sheet_rows(picked, base, sft, f"{BASE}/Q8_0", f"{SFT}/Q8_0", seed=3)
    assert [r["job_id"] for r in sheet] == [r["job_id"] for r in key]
    by_label = {f"{BASE}/Q8_0": base, f"{SFT}/Q8_0": sft}
    for s, k in zip(sheet, key, strict=True):
        assert s["answer_A"] == by_label[k["answer_A_is"]][s["job_id"]]
        assert s["answer_B"] == by_label[k["answer_B_is"]][s["job_id"]]
        assert {k["answer_A_is"], k["answer_B_is"]} == set(by_label)
        assert s["owner_choice"] == "" and s["owner_notes"] == ""
        assert BASE not in json.dumps(s, ensure_ascii=False)  # no rung name in the blind sheet
    assert {k["answer_A_is"] for k in key} == set(by_label)  # both orders occur
    again, key2 = sc.sheet_rows(picked, base, sft, f"{BASE}/Q8_0", f"{SFT}/Q8_0", seed=3)
    assert key == key2 and again == sheet


def test_sheet_rows_cover_scripts_and_expected_facts(jobs):
    base, sft = _answers(jobs)
    sheet, _ = sc.sheet_rows(jobs, base, sft, "b", "s")
    by_script = {r["script"]: r for r in sheet}
    assert set(by_script) == set(SCRIPTS)
    assert (
        by_script["en"]["question"] == QUESTIONS["en"] and by_script["greeklish"]["question"] == QUESTIONS["greeklish"]
    )
    assert by_script["el"]["question"] == QUESTIONS["el"]
    ooc = next(r for r in sheet if r["slice"] == "ooc")
    assert ooc["key_facts_expected"] == sc.OOC_EXPECTED
    gold = next(r for r in sheet if r["slice"] == "gold")
    assert "ημέρες" in gold["key_facts_expected"] and gold["retrieved_passage_ids"].startswith("p")


def test_passage_text_is_truncated(jobs):
    j = jobs[0]
    long_job = Job(**{**j.__dict__, "context": ("α" * 1000,), "context_ids": ("p0",)})
    ids, text = sc.passage_cell(long_job, limit=50)
    assert ids == "p0" and text.endswith("...") and len(text) < 100
    empty = Job(**{**j.__dict__, "context": (), "context_ids": ()})
    assert sc.passage_cell(empty) == ("", "(nothing retrieved)")


def test_csv_has_bom_and_survives_greek_and_newlines(tmp_path, jobs):
    base, sft = _answers(jobs)
    sheet, key = sc.sheet_rows(jobs[:6], base, sft, "b", "s")
    sheet[0]["answer_A"] = 'Γραμμή 1\nΓραμμή 2, με κόμμα και "εισαγωγικά"'
    path = tmp_path / "out" / "sheet.csv"
    sc.write_csv(path, sc.SHEET_COLUMNS, sheet)
    raw = path.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf") and not raw.startswith(b"\xef\xbb\xbf\xef\xbb\xbf")
    with path.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert rows[0]["answer_A"] == sheet[0]["answer_A"] and len(rows) == 6
    assert list(rows[0]) == list(sc.SHEET_COLUMNS)
    sc.write_csv(tmp_path / "key.csv", sc.KEY_COLUMNS, key)
    assert (tmp_path / "key.csv").read_bytes().startswith(b"\xef\xbb\xbf")


def test_tool_parser_and_lazy_import():
    spec = importlib.util.spec_from_file_location("sft_compare_tool", ROOT / "tools" / "sft_compare.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    a = mod.parse_args(["sheet", "--n", "10"])
    assert a.cmd == "sheet" and a.n == 10 and a.seed == 0
    assert mod.parse_args(["compare"]).out.name == "sft_dev_compare"
