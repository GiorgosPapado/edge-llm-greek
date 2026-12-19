"""N-model blind sheet (plan PLAN_owner-model-test-set.md, phase 4): seeded balanced order, stratified selection with
differing answers first, KEY round-trip, unblinding summary. Greek, English and Greeklish rows. Tiny INVENTED fixture
(`tests/fixtures/owner_set_tiny/`) only: no weights, no private data.
Run: python -m pytest tests/unit/test_blind_sheet.py
"""

from __future__ import annotations

import dataclasses
from collections import Counter
from pathlib import Path

import pytest

from edge_llm.compress import task_eval_owner as owner
from edge_llm.eval import owner_set as os_
from edge_llm.train import blind_sheet as bs

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests" / "fixtures" / "owner_set_tiny"
LABELS = ["qwen3-1.7b/Q8_0", "qwen3-0.6b/Q8_0", "qwen3-1.7b/Q4_K_M", "qwen3-1.7b+sft-1c146b00/Q8_0"]
TEXTS = {
    "el": "Η απάντηση είναι δεκαεπτά βαθμοί",
    "en": "The answer is seventeen degrees",
    "greeklish": "Einai deka-efta",
}


@pytest.fixture(scope="module")
def base_jobs():
    return {j.qid: j for j in owner.owner_jobs(os_.load_set(FIXTURE, os_.load_references(ROOT)))}


@pytest.fixture(scope="module")
def jobs(base_jobs):
    """Synthetic grid: 3 categories x 3 languages x 4 jobs (copies of the fixture jobs), 36 jobs, 9 cells."""
    out = []
    for qid, cat in (("os-a-001", "rag_answerable"), ("os-c-001", "gen_short"), ("os-c-002", "gen_mc")):
        for lang in ("el", "en", "greeklish"):
            for i in range(4):
                b = base_jobs[qid]
                suffix = "ctx" if b.family == owner.RAG else "gen"
                out.append(dataclasses.replace(
                    b, job_id=f"{qid}-{lang}-{i}|{suffix}", qid=f"{qid}-{lang}-{i}", language=lang, category=cat,
                    cluster=f"{qid}-{lang}-{i}",
                ))  # fmt: skip
    return out


def _answers(jobs, n=4, same_every=3):
    """Per label: answer text per job (Greek/English/Greeklish by the job's language); every `same_every`-th job has
    identical answers across the rungs."""
    out = {lab: {} for lab in LABELS[:n]}
    for i, j in enumerate(jobs):
        for k, lab in enumerate(LABELS[:n]):
            tag = "" if i % same_every == 0 else f" #{k}"
            out[lab][j.job_id] = TEXTS[j.language] + tag
    return out


# ---------------------------------------------------------------- order


@pytest.mark.parametrize("n_models", [2, 3, 4])
def test_orders_are_seeded_and_position_balanced(n_models):
    rows = 6 * n_models
    orders = bs.balanced_orders(rows, n_models, seed=7)
    assert orders == bs.balanced_orders(rows, n_models, seed=7)
    assert orders != bs.balanced_orders(rows, n_models, seed=8)
    for pos in range(n_models):  # whole blocks: every model in every position exactly 6 times
        assert set(Counter(o[pos] for o in orders).values()) == {6}
    longer = bs.balanced_orders(30, n_models, seed=0)  # 30 rows: any position differs by at most one
    for pos in range(n_models):
        counts = Counter(o[pos] for o in longer).values()
        assert max(counts) - min(counts) <= 1
    assert all(sorted(o) == list(range(n_models)) for o in longer)
    assert len(set(longer)) > 1  # the order is randomised, not one fixed rotation


def test_number_of_rungs_is_limited():
    for n in (1, 5):
        with pytest.raises(bs.BlindSheetError, match="2..4"):
            bs.balanced_orders(3, n)


# ---------------------------------------------------------------- selection


def test_selection_is_stratified_and_prefers_differing_answers(jobs):
    ans = _answers(jobs)
    picked = bs.select_jobs(jobs, list(ans.values()), n=18, seed=0)
    assert len(picked) == 18
    assert Counter((j.category, j.language) for j in picked) == Counter({
        (c, lang): 2 for c in ("rag_answerable", "gen_short", "gen_mc") for lang in TEXTS
    })  # fmt: skip
    differ = [j for j in picked if len({a[j.job_id] for a in ans.values()}) > 1]
    for cell in {(j.category, j.language) for j in jobs}:  # a cell has 4 jobs, >= 2 of them differ: both picks differ
        in_cell = [j for j in picked if (j.category, j.language) == cell]
        assert all(j in differ for j in in_cell)
    assert bs.select_jobs(jobs, list(ans.values()), n=18, seed=0) == picked
    assert bs.select_jobs(jobs, list(ans.values()), n=18, seed=1) != picked
    everything = bs.select_jobs(jobs, list(ans.values()), n=100, seed=0)  # fewer jobs than asked: all of them
    assert len(everything) == len(jobs)


def test_identical_answers_come_last_within_a_cell(jobs):
    ans = _answers(jobs, same_every=2)  # half the jobs identical
    first = bs.select_jobs(jobs, list(ans.values()), n=9, seed=0)  # one per cell
    assert all(len({a[j.job_id] for a in ans.values()}) > 1 for j in first)


# ---------------------------------------------------------------- sheet, key, round trip


def test_key_round_trip_and_no_rung_name_in_the_sheet(jobs, tmp_path):
    ans = _answers(jobs)
    ok = {lab: {j.job_id: float(k % 2) for j in jobs} for k, lab in enumerate(LABELS)}
    sheet, key = bs.build_sheet(jobs, LABELS, ans, ok, n=30, seed=3)
    assert len(sheet) == len(key) == 30
    assert set(sheet[0]) == set(bs.sheet_columns(4)) and set(key[0]) == set(bs.key_columns(4))
    path = tmp_path / "out" / "sheet.csv"
    key_path = bs.write_sheet(path, sheet, key, 4)
    assert key_path.name == "sheet_KEY.csv"
    raw, raw_key = path.read_bytes(), key_path.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf") and raw_key.startswith(b"\xef\xbb\xbf") and b"\r" not in raw + raw_key
    text = raw.decode("utf-8-sig")
    assert not any(lab in text for lab in LABELS) and "seed" not in text  # the sheet is blind
    rows, krows = bs.read_csv(path), bs.read_csv(key_path)
    assert [r["job_id"] for r in rows] == [k["job_id"] for k in krows] and krows[0]["seed"] == "3"
    for r, k in zip(rows, krows, strict=True):
        job_id = r["job_id"]
        assert Counter(k[f"answer_{p}_is"] for p in range(1, 5)) == Counter(LABELS)  # a permutation of the rungs
        for p in range(1, 5):
            assert r[f"answer_{p}"] == ans[k[f"answer_{p}_is"]][job_id]  # position -> rung -> answer
            assert k[f"answer_{p}_auto_ok"] == str(int(LABELS.index(k[f"answer_{p}_is"]) % 2))
        same = len({ans[lab][job_id] for lab in LABELS}) == 1
        assert k["answers_identical"] == str(same).lower() and k["n_distinct"] == ("1" if same else "4")
        assert r["best"] == r["unacceptable"] == r["notes"] == ""
    assert {r["language"] for r in rows} == set(TEXTS) and any("Einai" in r["answer_1"] for r in rows)
    assert any("Η απάντηση" in r["answer_1"] for r in rows) and any("The answer" in r["answer_1"] for r in rows)


def test_sheet_cells_for_mc_and_refusal_items(base_jobs):
    mc, ref, ans = base_jobs["os-c-002"], base_jobs["os-b-001"], base_jobs["os-a-001"]
    jobs = [mc, ref, ans]
    answers = {lab: {j.job_id: f"{lab} {j.job_id}" for j in jobs} for lab in LABELS[:2]}
    sheet, _ = bs.build_sheet(jobs, LABELS[:2], answers, n=3)
    by = {r["job_id"]: r for r in sheet}
    assert "A) " in by[mc.job_id]["question"] and by[mc.job_id]["key_facts_expected"] == "correct option: B"
    assert by[ref.job_id]["key_facts_expected"] == bs.NO_FACTS
    assert "δεκαεπτά / 17" in by[ans.job_id]["key_facts_expected"] and by[ans.job_id]["retrieved_passages"]
    assert by[mc.job_id]["retrieved_passages"].startswith("(no passages")


def test_bad_inputs(jobs):
    ans = _answers(jobs)
    with pytest.raises(bs.BlindSheetError, match="2..4"):
        bs.build_sheet(jobs, LABELS[:1], ans)
    with pytest.raises(bs.BlindSheetError, match="distinct"):
        bs.build_sheet(jobs, [LABELS[0], LABELS[0]], ans)
    del ans[LABELS[1]][jobs[0].job_id]
    with pytest.raises(bs.BlindSheetError, match="no answer"):
        bs.build_sheet(jobs, LABELS[:2], ans)


# ---------------------------------------------------------------- unblinding


def test_parse_best_and_unacceptable():
    assert (
        bs.parse_best("", 3, "j") is None
        and bs.parse_best("Tie", 3, "j") == bs.TIE
        and bs.parse_best(" 2 ", 3, "j") == 2
    )
    for bad in ("4", "0", "x", "1,2"):
        with pytest.raises(bs.BlindSheetError, match="best"):
            bs.parse_best(bad, 3, "j")
    assert (
        bs._numbers("1, 3", 3, "j") == {1, 3}
        and bs._numbers("none", 3, "j") == set()
        and bs._numbers("", 3, "j") == set()
    )
    with pytest.raises(bs.BlindSheetError, match="answer numbers"):
        bs._numbers("5", 3, "j")


def test_unblind_summarises_per_rung_with_the_automatic_score(jobs):
    labels = LABELS[:3]
    ans = _answers(jobs, n=3)
    ok = {lab: {j.job_id: 1.0 if lab == labels[0] else 0.0 for j in jobs} for lab in labels}  # auto: only rung 0 ok
    sheet, key = bs.build_sheet(jobs, labels, ans, ok, n=12, seed=5)
    pos0 = [next(p for p in (1, 2, 3) if k[f"answer_{p}_is"] == labels[0]) for k in key]
    for i, row in enumerate(sheet):  # the owner always prefers rung 0 and calls the others unacceptable
        row["best"] = str(pos0[i])
        row["unacceptable"] = ",".join(str(p) for p in (1, 2, 3) if p != pos0[i])
    sheet[0]["best"], sheet[0]["unacceptable"] = "tie", ""  # one tie, nothing unacceptable
    sheet[1]["best"] = ""  # one row not judged
    s = bs.unblind(sheet, key)
    assert s["n_rows_judged"] == 11 and s["n_rows_in_sheet"] == 12 and s["n_ties"] == 1
    r0, r1 = s["rungs"][labels[0]], s["rungs"][labels[1]]
    assert r0["rows"] == r1["rows"] == 11 and r0["best"] == 10 and r0["best_share"] == round(10 / 11, 4)
    assert r0["unacceptable"] == 0 and r1["unacceptable"] == 10
    # row 0 (tie, nothing unacceptable): auto says rungs 1/2 are not ok -> 2 disagreements there
    assert (
        s["rows_auto_score_wrong"] == 1
        and r1["auto_not_ok_but_acceptable"] == 1
        and r0["auto_ok_but_unacceptable"] == 0
    )
    assert r0["auto_agreement"] == 1.0 and r1["auto_agreement"] == round(10 / 11, 4)
    assert s["best_matches_auto_rows"] == s["best_rows_with_auto"] == 10
    md = bs.render_unblind_md(s)
    assert "aggregates only" in md and labels[0] in md and "11 of 12" in md
    assert "Η απάντηση" not in md and "Einai" not in md and "The answer" not in md


def test_unblind_rejects_a_foreign_sheet(jobs):
    ans = _answers(jobs, n=2)
    sheet, key = bs.build_sheet(jobs, LABELS[:2], ans, n=4)
    sheet[0]["job_id"] = "other"
    with pytest.raises(bs.BlindSheetError, match="not in the key"):
        bs.unblind(sheet, key)
