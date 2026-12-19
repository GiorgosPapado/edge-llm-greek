"""Owner-set N-model report, blind sheet and unblind through `tools/task_eval.py` (plan PLAN_owner-model-test-set.md,
phase 4): reference-rung pairing, n/c gates, the text-free output (with a negative control), the `looks` counter, the
required labels. The set is the INVENTED fixture `tests/fixtures/owner_set_tiny/` (copied to tmp_path: the report
writes `looks` into the private manifest); caches are made by the fake llama.cpp backend. No weights, GPU or private
data. Run: python -m pytest tests/unit/test_owner_report.py
"""

from __future__ import annotations

import dataclasses
import json
import shutil

import pytest
from task_eval_cli_helpers import ROOT, FakeWorld, cuda_dir, load_tool, make_env, make_manifests

from edge_llm.compress import task_eval_owner as owner
from edge_llm.compress import task_eval_owner_report as orep
from edge_llm.eval import owner_set as os_
from edge_llm.train import blind_sheet as bs

FIXTURE = ROOT / "tests" / "fixtures" / "owner_set_tiny"
REF, OTHER = "qwen3-1.7b/Q8_0", "qwen3-0.6b/Q8_0"
ANSWERS = {  # per model: a Greek answer, an English one; the 1.7B copies a long passage-like sentence in Greeklish
    "qwen3-1.7b": "Ο καλλιεργητής κρατά τον θάλαμο στους δεκαεπτά βαθμούς. A",
    "qwen3-0.6b": "The grower keeps the chamber warm; Den xero tin apantisi.",
}


@pytest.fixture(scope="module")
def tool():
    return load_tool()


@pytest.fixture()
def setup(tmp_path):
    owner_dir = tmp_path / "private_set"
    shutil.copytree(FIXTURE, owner_dir)
    return owner_dir, make_manifests(tmp_path / "runs")


def _argv(cmd, tmp_path, owner_dir, manifests, *extra):
    out = [cmd, "--tag", "o1", "--owner-set", str(owner_dir), "--arm-data-root", str(ROOT)]
    for m in manifests:
        out += ["--manifest", str(m)]
    return [*out, *extra]


def _run_rungs(tool, tmp_path, owner_dir, manifests, labels=(REF, OTHER)):
    for label in labels:
        world = FakeWorld(lambda rung: ANSWERS[rung.key.model])
        argv = ["run", "--tag", "o1", "--jobs", "owner", "--owner-set", str(owner_dir), "--arm-data-root", str(ROOT)]
        for m in manifests:
            argv += ["--manifest", str(m)]
        argv += ["--llama-dir", cuda_dir(tmp_path), "--device", "CUDA0", "--only", label]
        assert tool.main(argv, make_env(tool, tmp_path, world)) == 0


def _report(tool, tmp_path, owner_dir, manifests, *extra):
    world = FakeWorld()
    argv = _argv(
        "owner-report", tmp_path, owner_dir, manifests, "--out", str(tmp_path / "results/owner_eval/o1"), *extra
    )
    return tool.main(argv, make_env(tool, tmp_path, world)), world


# ---------------------------------------------------------------- pure: pairing, gates


def _grid(n=10):
    """n gen_short jobs of n clusters (INVENTED copies of the fixture job) and the matching answers of two rungs."""
    oset = os_.load_set(FIXTURE, os_.load_references(ROOT))
    base = next(j for j in owner.owner_jobs(oset) if j.category == "gen_short")
    jobs = [
        dataclasses.replace(base, job_id=f"g{i}|gen", qid=f"g{i}", cluster=f"g{i}", base_qid=f"g{i}") for i in range(n)
    ]
    return jobs


def test_contrasts_are_paired_against_the_reference_rung():
    jobs = _grid(10)
    good, bad = {j.job_id: "οι ελιές" for j in jobs}, {j.job_id: "δεν ξέρω" for j in jobs}
    r = orep.build_results(jobs, {"A": good, "B": bad}, "B", n_boot=200)
    cell = r["slices"]["own_gen_short"]["contrasts_vs_reference"]["A"]["all_facts"]
    assert cell["n_c"] is False and cell["delta"] == 1.0 and cell["excludes_zero"] and cell["shown"] and cell["n"] == 10
    assert "B" not in r["slices"]["own_gen_short"]["contrasts_vs_reference"]  # the reference has no contrast
    assert r["slices"]["own_gen_short"]["means"]["A"]["all_facts"] == {"mean": 1.0, "n": 10}
    flipped = orep.build_results(jobs, {"A": good, "B": bad}, "A", n_boot=200)  # the reference decides the sign
    assert flipped["slices"]["own_gen_short"]["contrasts_vs_reference"]["B"]["all_facts"]["delta"] == -1.0
    assert r["n_contrasts_uncorrected"] == r["n_contrasts_computed"] + r["n_contrasts_not_computed"] > 0
    with pytest.raises(orep.OwnerReportError, match="reference"):
        orep.build_results(jobs, {"A": good}, "B")


def test_a_gap_below_the_power_limit_is_not_shown_and_few_clusters_are_nc():
    jobs = _grid(10)
    a = {j.job_id: ("οι ελιές" if i < 9 else "ξέρω") for i, j in enumerate(jobs)}  # 9 of 10 vs 10 of 10: gap 0.1
    ref = {j.job_id: "οι ελιές" for j in jobs}
    cell = orep.build_results(jobs, {"A": a, "R": ref}, "R", n_boot=200)["slices"]["own_gen_short"]
    c = cell["contrasts_vs_reference"]["A"]["all_facts"]
    assert c["n_c"] is False and abs(c["delta"]) < orep.MIN_GAP and c["shown"] is False
    few = orep.build_results(_grid(5), {"A": {f"g{i}|gen": "οι ελιές" for i in range(5)},
                                        "R": {f"g{i}|gen": "τίποτα" for i in range(5)}}, "R", n_boot=200)  # fmt: skip
    c5 = few["slices"]["own_gen_short"]["contrasts_vs_reference"]["A"]["all_facts"]
    assert c5["n_c"] is True and "5 clusters" in c5["reason"]
    assert "n/c" in orep.render_tables(few)


def test_arm_column_takes_its_general_answers_from_the_app_run(setup):
    oset = os_.load_set(FIXTURE, os_.load_references(ROOT))
    jobs = owner.owner_jobs(oset)
    app = {j.job_id: f"app {j.job_id}" for j in jobs}
    arm = {j.job_id: f"arm {j.job_id}" for j in jobs if j.family == owner.RAG}
    merged = orep.merged_answers(jobs, app, arm)
    assert all(a.startswith("arm ") == (j.family == owner.RAG) for j, a in zip(jobs, merged.values(), strict=True))
    with pytest.raises(orep.OwnerReportError, match="no answer"):
        orep.merged_answers(jobs, {}, arm)
    assert orep.column_label(REF, "p0-abs") == f"{REF}@p0-abs" and orep.column_label(REF) == REF


# ---------------------------------------------------------------- the text-free scan


def _all_set_text(oset) -> list[str]:
    texts = [p.text for p in oset.passages] + [i.question for i in oset.items]
    texts += [t for i in oset.items for _, t in i.options] + [a for i in oset.items for g in i.key_facts for a in g]
    return texts


def test_text_scan_has_a_negative_control(tool, tmp_path, setup):
    owner_dir, manifests = setup
    oset = os_.load_set(FIXTURE, os_.load_references(ROOT))
    jobs = owner.owner_jobs(oset)
    long_answer = oset.passages[0].text  # an answer that pastes a whole passage
    columns = {REF: {j.job_id: long_answer for j in jobs}, OTHER: {j.job_id: ANSWERS["qwen3-0.6b"] for j in jobs}}
    results = orep.build_results(jobs, columns, REF, n_boot=100)
    rendered = json.dumps([results, orep.render_tables(results)], ensure_ascii=False)
    orep.check_text_free(rendered, oset, columns)  # positive: nothing leaks
    for text in (oset.passages[0].text, oset.items[0].question, oset.items[5].question):
        assert len(text) > orep.LEAK_WINDOW
        with pytest.raises(orep.OwnerReportError, match="text of"):  # negative control: injected text is caught
            orep.check_text_free(rendered + " " + text, oset, columns)
    leaked = orep.find_text_leaks("x " + long_answer + " y", orep.set_texts(oset, columns))
    assert "passage fx-p1" in leaked or any(k.startswith("answer") for k in leaked)
    assert all(t not in rendered for t in _all_set_text(oset) if len(t) > orep.LEAK_WINDOW)


# ---------------------------------------------------------------- the CLI end to end


def test_owner_report_writes_labelled_text_free_files_and_counts_looks(tool, tmp_path, setup):
    owner_dir, manifests = setup
    _run_rungs(tool, tmp_path, owner_dir, manifests)
    committed = (FIXTURE / "manifest.json").read_bytes()
    code, world = _report(tool, tmp_path, owner_dir, manifests)
    assert code == 0 and "looks: 1 recorded in the PRIVATE manifest" in world.text and "NOT changed" in world.text
    js, md = tmp_path / "results/owner_eval/o1.json", tmp_path / "results/owner_eval/o1.md"
    raw_js, raw_md = js.read_bytes(), md.read_bytes()
    assert b"\r" not in raw_js + raw_md
    text = raw_md.decode("utf-8")
    sha = os_.load_manifest(FIXTURE)["set_sha256"]
    for needle in (
        "desktop proxy, not a phone measurement".upper(), f"manifest sha {sha}", "not in git", "not a ledger test",
        "SINGLE SEED, GREEDY", "SELECTION ON THIS SET IS OPTIMISTIC", "UNCORRECTED MULTIPLICITY", "CPU/GPU PARITY",
        "only gaps of about 0.15", "does not mean no difference", "look number 1", REF, OTHER, "own_rag_answerable_el",
        "own_gen_mc_greeklish", "gen_mc letter choice", "n/c",
    ):  # fmt: skip
        assert needle in text, needle
    doc = json.loads(raw_js)
    assert (
        doc["metadata"]["looks"] == 1
        and doc["metadata"]["set_sha256"] == sha
        and doc["metadata"]["reference_rung"] == REF
    )
    assert doc["metadata"]["measurement_kind"] == "desktop_proxy" and doc["results"]["set"]["looks"] == 1
    assert set(doc["results"]["rungs"]) == {REF, OTHER}
    oset = os_.load_set(FIXTURE, os_.load_references(ROOT))
    blob = raw_js.decode() + text
    for t in _all_set_text(oset) + list(ANSWERS.values()):
        assert len(t) <= orep.LEAK_WINDOW or t not in blob  # no question, passage or answer text anywhere
    private = json.loads((owner_dir / "manifest.json").read_text(encoding="utf-8"))
    assert private["looks"] == 1 and (FIXTURE / "manifest.json").read_bytes() == committed
    assert (owner_dir / "manifest.json").read_bytes().endswith(b"}\n") and b"\r" not in (
        owner_dir / "manifest.json"
    ).read_bytes()
    _report(tool, tmp_path, owner_dir, manifests)  # a second look counts again
    assert json.loads((owner_dir / "manifest.json").read_text(encoding="utf-8"))["looks"] == 2
    assert "look number 2" in md.read_text(encoding="utf-8")
    assert (
        os_.load_set(owner_dir, os_.load_references(ROOT)).manifest["looks"] == 2
    )  # the set still loads (sha unchanged)


def test_owner_report_refuses_bad_out_and_reference(tool, tmp_path, setup):
    owner_dir, manifests = setup
    _run_rungs(tool, tmp_path, owner_dir, manifests)
    env = make_env(tool, tmp_path, FakeWorld())
    with pytest.raises(SystemExit):  # --out is required by the parser
        tool.main(_argv("owner-report", tmp_path, owner_dir, manifests), env)
    bad = tmp_path / "results" / "compression" / "x"
    with pytest.raises(SystemExit, match="results/compression"):
        tool.main(_argv("owner-report", tmp_path, owner_dir, manifests, "--out", str(bad)), env)
    with pytest.raises(SystemExit, match="--reference"):
        out = str(tmp_path / "results/owner_eval/o1")
        tool.main(_argv("owner-report", tmp_path, owner_dir, manifests, "--out", out, "--reference", "nope/Q8_0"), env)
    assert json.loads((owner_dir / "manifest.json").read_text(encoding="utf-8"))["looks"] == 0  # refusals are no look
    assert not (tmp_path / "results" / "compression").exists()


def test_sheet_and_unblind_through_the_cli(tool, tmp_path, setup):
    owner_dir, manifests = setup
    _run_rungs(tool, tmp_path, owner_dir, manifests)
    assert _report(tool, tmp_path, owner_dir, manifests)[0] == 0
    env_world = FakeWorld()
    env = make_env(tool, tmp_path, env_world)
    elsewhere = tmp_path / "results" / "owner_eval" / "sheet.csv"
    with pytest.raises(SystemExit, match="runs/owner_review"):  # the sheet holds text: never outside runs/owner_review
        tool.main(
            _argv(
                "owner-sheet", tmp_path, owner_dir, manifests, "--rungs", REF, "--rungs", OTHER, "--out", str(elsewhere)
            ),
            env,
        )
    with pytest.raises(SystemExit, match="not complete rungs"):
        tool.main(_argv("owner-sheet", tmp_path, owner_dir, manifests, "--rungs", REF, "--rungs", "x/y"), env)
    assert (
        tool.main(
            _argv("owner-sheet", tmp_path, owner_dir, manifests, "--rungs", REF, "--rungs", OTHER, "--n", "6"), env
        )
        == 0
    )
    sheet_path = tmp_path / "runs" / "owner_review" / "o1_blind_sheet.csv"
    rows, key = bs.read_csv(sheet_path), bs.read_csv(sheet_path.with_name("o1_blind_sheet_KEY.csv"))
    assert len(rows) == len(key) == 6 and {r["language"] for r in rows} == {"el", "en", "greeklish"}
    assert sheet_path.read_bytes().startswith(b"\xef\xbb\xbf")
    assert any("δεκαεπτά" in r["answer_1"] or "δεκαεπτά" in r["answer_2"] for r in rows)  # the Greek answer is shown
    for r, k in zip(rows, key, strict=True):  # the owner prefers the 1.7B answer everywhere
        pos = 1 if k["answer_1_is"] == REF else 2
        r["best"], r["unacceptable"] = str(pos), str(3 - pos)
    bs.write_csv(sheet_path, bs.sheet_columns(2), rows)
    results_md = tmp_path / "results/owner_eval/o1.md"
    before = results_md.read_text(encoding="utf-8")
    assert tool.main(["owner-unblind", "--sheet", str(sheet_path), "--append-to", str(results_md)], env) == 0
    after = results_md.read_text(encoding="utf-8")
    assert after.startswith(before.rstrip("\n")) and "## Owner blind judgement (aggregates only)" in after
    assert "6 of 6 sheet rows judged" in after and "\r" not in after
    assert tool.main(["owner-unblind", "--sheet", str(sheet_path), "--append-to", str(results_md)], env) == 0
    assert results_md.read_text(encoding="utf-8").count("## Owner blind judgement") == 1  # replaced, not stacked
    for t in ANSWERS.values():
        assert t not in after
    with pytest.raises(SystemExit, match="compression"):
        tool.main(
            ["owner-unblind", "--sheet", str(sheet_path), "--append-to", str(tmp_path / "results/compression/x.md")],
            env,
        )
