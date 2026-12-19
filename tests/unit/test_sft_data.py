"""Phases A2a and A2b: extractive reference answers, the review sheet, the SFT examples and their leak tests.

Needs nothing (no weights, tokenizer, network or phone). Greek, English and Greeklish cases throughout.
Run: python -m pytest tests/unit/test_sft_data.py
"""

import json
import sys
from pathlib import Path

import pytest

from edge_llm.compress import task_eval as te
from edge_llm.compress.task_eval_quality import key_fact_coverage_normalised
from edge_llm.eval.answer_metrics import fact_present, greek_script_ratio
from edge_llm.rag.prompt import ADVICE_DISCLAIMER, NOT_FOUND_SENTENCE, build_prompt
from edge_llm.train import sft_build as sb
from edge_llm.train import sft_data as sd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from make_eval_variants import greeklish_of  # noqa: E402

V1 = ROOT / "data" / "eval" / "synthetic_retrieval_v1"
OLD = ROOT / "data" / "eval" / "synthetic_retrieval"
OOC = ROOT / "data" / "eval" / "out_of_corpus" / "questions.jsonl"
TRAIN = ROOT / "data" / "train"


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


@pytest.fixture(scope="module")
def old() -> sd.OldDev:
    return sd.load_old_dev(ROOT)


@pytest.fixture(scope="module")
def answers() -> dict[str, dict]:
    return sd.load_answers(ROOT)


@pytest.fixture(scope="module")
def examples(old, answers) -> list[dict]:
    return sb.build_examples(old, answers, greeklish_of)[0]


# ------------------------------------------------------------ allowlist and the old dev set


def test_allowlist_and_modules_never_name_forbidden_sources():
    assert all(p.startswith(("data/eval/synthetic_retrieval/", "data/eval/out_of_corpus/", "data/train/sft_answers"))
               for p in sd.ALLOWED_INPUTS)  # fmt: skip
    assert not any("synthetic_retrieval_v1" in p for p in sd.ALLOWED_INPUTS)
    for path in ("src/edge_llm/train/sft_data.py", "src/edge_llm/train/sft_build.py", "tools/sft_build_data.py"):
        text = (ROOT / path).read_text(encoding="utf-8")
        assert "data/private" not in text and "corpora" not in text and "synthetic_retrieval_v1" not in text, path
    with pytest.raises(sd.SftDataError):
        sd._read_jsonl(ROOT, "data/eval/synthetic_retrieval_v1/passages.jsonl")


def test_old_dev_set_reproduces_the_recorded_gate_calibration_split(old):
    design = json.loads((ROOT / "results/rag/gate_calibration.json").read_text(encoding="utf-8"))["results"][
        "pre_test"
    ]["design"]
    n_in = len(old.questions) + sum(1 for q in old.questions if q["language"] == "el")  # + one Greeklish per Greek
    assert n_in == design["n_dev_in"] == 254
    assert len(old.ooc) == design["n_dev_out"] == 76
    assert len(old.passages) == 38 and old.n_test_passages_dropped == 26
    assert set(old.passage_split.values()) == {"train", "val"}
    assert sorted(old.passage_split.values()).count("train") == 28


def test_old_dev_holds_no_test_side_text(old):
    sides = sd.split_sides([p["id"] for p in _jsonl(OLD / "passages.jsonl")], [r["topic_group"] for r in _jsonl(OOC)])
    test_ids = {i for i, s in sides["passages"].items() if s == "test"}
    assert test_ids and not test_ids & set(old.passages)
    assert not test_ids & {q["gold_id"] for q in old.questions}
    test_groups = {g for g, s in sides["ooc"].items() if s == "test"}
    assert test_groups and not test_groups & {r["topic_group"] for r in old.ooc}


# ------------------------------------------------------------ A2a: extractive answers


def test_sentence_extraction_greek_english_and_greeklish_facts():
    passage = "Η ελιά κλαδεύεται τον χειμώνα. Ο δάκος εμφανίζεται το καλοκαίρι; οι παγίδες βοηθούν."
    assert sd.split_sentences(passage) == [
        "Η ελιά κλαδεύεται τον χειμώνα.",
        "Ο δάκος εμφανίζεται το καλοκαίρι;",
        "οι παγίδες βοηθούν.",
    ]
    # key facts are Greek whatever the question script: English and Greeklish questions share them
    for question in ("When is the olive pruned?", "Pote klaδevetai i elia?", "Πότε κλαδεύεται η ελιά;"):
        got, mode = sd.extract_sentences(passage, ["τον χειμώνα"])
        assert question and got == ["Η ελιά κλαδεύεται τον χειμώνα."] and mode == "sentences"
    got, mode = sd.extract_sentences(passage, ["κλαδεύεται τον χειμώνα", "οι παγίδες"])
    assert len(got) == 2 and mode == "sentences"
    with pytest.raises(sd.SftDataError):
        sd.extract_sentences(passage, ["ψεκασμός με χαλκό"])


def test_render_answer_marker_and_disclaimer():
    assert sd.render_answer(["Κλαδεύουμε τον χειμώνα."], 3, False) == "Κλαδεύουμε τον χειμώνα [3]."
    full = sd.render_answer(["Ψεκάζουμε με 2 kg χαλκό."], 1, True)
    assert full == "Ψεκάζουμε με 2 kg χαλκό [1]. " + ADVICE_DISCLAIMER
    assert sd.needs_disclaimer("ψεκασμός με χαλκό πριν την άνθιση")
    assert sd.needs_disclaimer("Use 25 kg per hectare") and sd.needs_disclaimer("psekasmos 3 lt")  # dose pattern
    assert not sd.needs_disclaimer("Η ελιά κλαδεύεται τον χειμώνα.")


def test_committed_answers_are_the_deterministic_rebuild(old):
    text = (ROOT / sd.ANSWERS_FILE).read_text(encoding="utf-8")
    assert text == sd.dump_jsonl(sd.build_answer_rows(old))
    assert "\r" not in text


def test_one_answer_per_dev_base_question_with_all_key_facts(old, answers):
    base = {q["qid"] for q in old.questions if q["language"] in ("el", "en")}
    assert set(answers) == base and len(answers) == 102
    assert sum(r["language"] == "el" for r in answers.values()) == 76
    for qid, r in answers.items():
        assert r["origin"] == "invented-extractive" and r["reviewed_by"] is None
        assert all(fact_present(f, r["answer"]) for f in r["key_facts"]), qid
        assert key_fact_coverage_normalised(r["answer"], r["key_facts"]) == 1.0, qid
        assert greek_script_ratio(r["answer"]) >= 0.9, qid
        assert r["answer"].endswith(ADVICE_DISCLAIMER) == r["needs_disclaimer"], qid
        assert r["answer"].count("[1]") == len(r["answer_sentences"])
        assert r["passage_sha256"] and r["gold_id"] in old.passages


def test_informal_and_greeklish_variants_have_the_same_key_facts_as_their_base(old):
    facts = {r["qid"]: r["key_facts"] for r in _jsonl(OLD / "key_facts.jsonl")}
    informal = [q for q in old.questions if q["language"] == "el_informal"]
    assert len(informal) == 76 and all(q["key_facts"] == facts[q["base_qid"]] for q in informal)


# ------------------------------------------------------------ owner review sheet


def test_review_sample_is_deterministic_25_percent_and_reaches_the_minimum(answers):
    ids = sorted(r["id"] for r in answers.values())
    s1, s2 = sd.review_sample_ids(ids), sd.review_sample_ids(list(reversed(ids)))
    assert s1 == s2 and len(s1) == -(-len(ids) // 4) == 26
    assert len(s1) / len(ids) >= sd.MIN_REVIEW_SHARE


def test_committed_review_sheet_lists_every_item_and_marks_the_sample(old, answers):
    rows = sd.read_review_csv(TRAIN / "sft_answers.v0.review.csv")
    assert [r["id"] for r in rows] == sorted(r["id"] for r in answers.values())
    assert sum(r["sampled"] == "yes" for r in rows) == 26
    # only the owner's two columns may differ from the generated sheet; verdicts exist only on the sampled rows
    assert all(r["owner_verdict"] in ("", "ok", "fix", "reject") for r in rows)
    assert all(r["owner_verdict"] == "" for r in rows if r["sampled"] != "yes")
    own = ("owner_verdict", "owner_note")
    generated = sd.review_sheet_rows(sorted(answers.values(), key=lambda a: a["id"]), old.passages)
    strip = lambda rs: [{k: v for k, v in r.items() if k not in own} for r in rs]  # noqa: E731
    assert strip(rows) == strip(generated)


def _filled(answers, verdict_for) -> list[dict]:
    rows = sd.review_sheet_rows(
        sorted(answers.values(), key=lambda a: a["id"]), {a["gold_id"]: "p" for a in answers.values()}
    )
    for r in rows:
        r["owner_verdict"] = verdict_for(r)
    return rows


def test_review_status_needs_the_sample_and_twenty_percent_and_no_fixes(answers):
    rows = list(answers.values())
    assert sd.evaluate_review(_filled(answers, lambda r: ""), rows)["status"] == "unreviewed"
    done = sd.evaluate_review(_filled(answers, lambda r: "ok" if r["sampled"] == "yes" else ""), rows)
    assert done["status"] == "spot-checked" and done["checked_share"] >= 0.2
    partial = sd.evaluate_review(_filled(answers, lambda r: "ok" if r["id"] < "sft-ans-synq-0" else ""), rows)
    assert partial["status"] == "unreviewed"  # sampled rows without a verdict
    fixes = sd.evaluate_review(_filled(answers, lambda r: "fix" if r["sampled"] == "yes" else ""), rows)
    assert fixes["status"] == "needs-fixes" and fixes["ids_fix_or_reject"]
    with pytest.raises(sd.SftDataError):
        sd.evaluate_review(_filled(answers, lambda r: "yes"), rows)
    with pytest.raises(sd.SftDataError):
        sd.evaluate_review(_filled(answers, lambda r: "ok")[:-1], rows)


def test_unreviewed_unless_the_status_file_is_bound_to_these_answer_bytes():
    text = (ROOT / sd.ANSWERS_FILE).read_text(encoding="utf-8")
    ok = {"status": "spot-checked", "answers_sha256": sd.sha256_text(text)}
    assert sd.review_status(text, None) == "unreviewed"
    assert sd.review_status(text, ok) == "spot-checked"
    assert sd.review_status(text + " ", ok) == "unreviewed"
    assert sd.review_status(text, {**ok, "status": "needs-fixes"}) == "unreviewed"
    status_file = TRAIN / "sft_answers.v0.review_status.json"
    if not status_file.exists():  # owner has not reviewed yet
        assert sd.review_status(text, None) == "unreviewed"


# ------------------------------------------------------------ A2b: examples


def test_four_scripts_and_greeklish_comes_from_the_rule_helper(examples):
    scripts = {e["script"] for e in examples}
    assert scripts == set(sd.LANGUAGES)
    gl = [e for e in examples if e["script"] == "greeklish" and e["kind"] == "answer"]
    assert gl and all(e["origin"] == "rule" and e["qid"].endswith("-gl") for e in gl)
    assert all(greek_script_ratio(e["question"]) < 0.5 for e in gl)  # Latin letters
    assert all(greek_script_ratio(e["question"]) > 0.9 for e in examples if e["script"] == "el")
    assert any(
        e["script"] == "en" and e["question"].startswith(("When", "How", "What", "Why", "Which")) for e in examples
    )


def test_prompt_is_byte_identical_to_the_task_eval_builder_and_ends_with_im_end(old, examples):
    ev = te.EvalSet(
        passage_ids=tuple(old.passages),
        passage_text=dict(old.passages),
        passage_side=dict.fromkeys(old.passages, "dev"),
        questions=(),
        split_id=te.SPLIT_ID,
        snapshot_hash="n/a",
    )
    for e in examples:
        q = te.Question(e["qid"], e["question"], e["script"], e["gold_id"] is not None, e["gold_id"], "c", (), "dev")
        job = te._job(ev, q, "top4", e["context_ids"])
        assert e["prompt"] == job.prompt == build_prompt(e["question"], [old.passages[i] for i in e["context_ids"]])
        assert e["completion"].endswith("<|im_end|>") and e["prompt"].endswith("<think>\n\n</think>\n\n")
        assert len(e["context_ids"]) <= sb.TOP_K == te.TOP_K and len(e["context_ids"]) == len(set(e["context_ids"]))


def test_answer_marker_points_at_the_gold_passage_and_refusals_use_the_exact_sentence(examples, old):
    for e in examples:
        text = sb.completion_text(e)
        if e["kind"] == "answer":
            assert f"[{e['gold_index']}]" in text and e["context_ids"][e["gold_index"] - 1] == e["gold_id"]
            assert greek_script_ratio(text) >= 0.9
        else:
            assert text == NOT_FOUND_SENTENCE and e["gold_id"] is None and e["gold_index"] is None
    assert {e["gold_index"] for e in examples if e["kind"] == "answer"} >= {1, 2, 3, 4}  # natural BM25 ranks


def test_refusal_share_all_splits_scripts_and_kinds(examples):
    c = sb.counts(examples)
    assert 0.24 <= c["refusal_share"] <= 0.26
    assert all(0.24 <= s <= 0.26 for s in c["refusal_share_per_split"].values())
    assert set(c["per_split"]) == {"train", "val"} and all(c["per_kind"][k] > 0 for k in sb.REFUSAL_KINDS)
    assert c["n_distinct_train_passages"] == 28 and c["n_distinct_val_passages"] == 10
    assert all(f"{s}/{k}" in c["per_split_script"] for s in ("train", "val") for k in sd.LANGUAGES)


def test_refusals_are_mostly_on_topic_and_every_split_has_each_refusal_kind(examples):
    c = sb.counts(examples)
    b = c["refusal_breakdown"]
    assert set(b) == set(sb.REFUSAL_KINDS)
    assert (b[sb.KIND_ON_TOPIC] + b[sb.KIND_GOLD_ABSENT]) / sum(b.values()) >= 0.5
    assert b[sb.KIND_ON_TOPIC] >= 0.3 * sum(b.values()) and b[sb.KIND_OFF_DOMAIN] >= 0.2 * sum(b.values())
    assert all(c["per_split_kind"].get(f"{s}/{k}", 0) > 0 for s in ("train", "val") for k in sb.REFUSAL_KINDS)
    for e in examples:
        if e["kind"] in (sb.KIND_ON_TOPIC, sb.KIND_GOLD_ABSENT):
            assert e["context_ids"], e["id"]  # a near miss, never an empty context


def test_split_plan_budget():
    p = sb.split_plan(100)
    assert p["gold_absent"] == 10 and p["answers"] == 90 and p["refusals"] == 30
    assert p["on_topic"] + p["off_domain"] == p["refusals"] - p["gold_absent"]
    assert sb.split_plan(0) == {"gold_absent": 0, "answers": 0, "refusals": 0, "on_topic": 0, "off_domain": 0}


def _pool_retrieval(old, split, question):
    """The eval's retrieval functions called directly on one split's passages (an independent path to the same ids)."""
    ids = tuple(sorted(i for i, s in old.passage_split.items() if s == split))
    ev = te.EvalSet(ids, {i: old.passages[i] for i in ids}, dict.fromkeys(ids, "dev"), (), te.SPLIT_ID, "n/a")
    retrieve = te.build_retriever(ev, te.greeklish_query_fn(ev))
    return [ids[i] for i in retrieve(question)]


def test_contexts_are_the_eval_retrieval_over_the_examples_own_split_pool(examples, old):
    kinds = {"natural", "natural_no_gold"}
    checked = set()
    for e in examples:
        assert all(old.passage_split[i] == e["split"] for i in e["context_ids"]), e["id"]
        if e["context_mode"] in kinds:
            assert e["context_ids"] == _pool_retrieval(old, e["split"], e["question"]), e["id"]
            checked.add(e["script"])
    assert checked == set(sd.LANGUAGES)  # Greek, informal, English and Greeklish queries were all compared


def test_gold_absent_contexts_hold_no_gold_and_scrubbed_ones_no_key_fact(examples, old):
    facts = {q["qid"]: q["key_facts"] for q in old.questions}
    facts.update({f"{q['qid']}-gl": q["key_facts"] for q in old.questions})
    gold = {q["qid"]: q["gold_id"] for q in old.questions} | {f"{q['qid']}-gl": q["gold_id"] for q in old.questions}
    for e in examples:
        if e["kind"] == sb.KIND_GOLD_ABSENT:
            assert gold[e["qid"]] not in e["context_ids"], e["id"]
            assert not any(all(fact_present(f, old.passages[i]) for f in facts[e["qid"]]) for i in e["context_ids"])
        if e["context_mode"] == "gold_removed_scrubbed":
            assert gold[e["qid"]] not in e["context_ids"]
            assert not any(fact_present(f, old.passages[i]) for i in e["context_ids"] for f in facts[e["qid"]]), e["id"]
        if e["kind"] == sb.KIND_ANSWER and e["context_mode"] == "natural":
            assert e["gold_id"] in e["context_ids"]


def test_every_example_has_a_base_qid_and_variants_share_it(examples, old):
    assert all(e["base_qid"] for e in examples)
    base_of = {q["qid"]: q["base_qid"] or q["qid"] for q in old.questions}
    for e in examples:
        if e["kind"] == "answer":
            assert e["base_qid"] == (base_of[e["qid"]] if e["qid"] in base_of else e["qid"].removesuffix("-gl")), e[
                "id"
            ]
    c = sb.counts(examples)
    rows = c["per_split"]
    for s in ("train", "val"):
        assert c["distinct_base_questions_per_split"][s] < rows[s]
        assert c["distinct_answers_per_split"][s] <= c["distinct_answered_base_questions_per_split"][s]
    by_base = {}
    for e in examples:
        if e["kind"] == "answer":
            by_base.setdefault(e["base_qid"], set()).add(e["split"])
    assert any(len([e for e in examples if e["base_qid"] == b and e["kind"] == "answer"]) >= 3 for b in by_base)


def test_no_base_qid_or_passage_crosses_the_train_val_boundary(examples, old):
    by_split = {s: {e["base_qid"] for e in examples if e["split"] == s} for s in ("train", "val")}
    assert by_split["train"] and by_split["val"] and not by_split["train"] & by_split["val"]
    own = {s: {i for i, sp in old.passage_split.items() if sp == s} for s in ("train", "val")}
    for e in examples:
        other = "val" if e["split"] == "train" else "train"
        assert not set(e["context_ids"]) & own[other], e["id"]  # no context passage of the other split's pool
        assert e["gold_id"] is None or e["gold_id"] in own[e["split"]], e["id"]
    q_split = {q["qid"]: q["split"] for q in old.questions}
    assert all(q_split[e["qid"]] == e["split"] for e in examples if e["qid"] in q_split)


def test_examples_are_deterministic_and_the_committed_file_is_the_rebuild(old, answers):
    a = sd.dump_jsonl(sb.build_examples(old, answers, greeklish_of)[0])
    b = sd.dump_jsonl(sb.build_examples(old, answers, greeklish_of)[0])
    assert sd.sha256_text(a) == sd.sha256_text(b)
    assert (TRAIN / "synthetic_sft.v0.jsonl").read_text(encoding="utf-8") == a
    manifest = json.loads((TRAIN / "synthetic_sft.v0.manifest.json").read_text(encoding="utf-8"))
    assert manifest["results"]["dataset_sha256"] == sd.sha256_text(a)
    assert manifest["results"]["counts"] == sb.counts([json.loads(x) for x in a.splitlines()])


_HASHSEED_SCRIPT = """
import sys
sys.path[:0] = [sys.argv[1] + "/src", sys.argv[1] + "/tools"]
from pathlib import Path
from make_eval_variants import greeklish_of
from edge_llm.train import sft_build as sb, sft_data as sd
root = Path(sys.argv[1])
ex = sb.build_examples(sd.load_old_dev(root), sd.load_answers(root), greeklish_of)[0]
print(sd.sha256_text(sd.dump_jsonl(ex)))
"""


def test_dataset_sha_is_identical_under_different_pythonhashseeds(tmp_path):
    import subprocess

    script = tmp_path / "build_sha.py"
    script.write_text(_HASHSEED_SCRIPT, encoding="utf-8")
    shas = set()
    for seed in ("0", "1", "12345"):
        out = subprocess.run(  # noqa: S603  (a minimal environment: only the hash seed is set)
            [sys.executable, str(script), str(ROOT)],
            env={"PYTHONHASHSEED": seed},
            capture_output=True,
            text=True,
            timeout=300,
            check=True,
        )
        shas.add(out.stdout.strip())
    committed = json.loads((TRAIN / "synthetic_sft.v0.manifest.json").read_text(encoding="utf-8"))
    assert shas == {committed["results"]["dataset_sha256"]}


def test_manifest_has_metadata_counts_caveats_and_the_review_state():
    m = json.loads((TRAIN / "synthetic_sft.v0.manifest.json").read_text(encoding="utf-8"))
    from edge_llm.common.report import validate_metadata

    validate_metadata(m["metadata"])
    assert m["label"].startswith("desktop proxy")
    res = m["results"]
    assert res["answers_review_status"] in ("unreviewed", "spot-checked")
    assert {"per_split", "per_script", "per_kind", "refusal_share"} <= set(res["counts"])
    text = " ".join(m["caveats"])
    assert "memorisation" in text and "TINY" in text and "INVENTED" in text
    assert res["tokens"]["status"].startswith(("NOT RUN", "run"))
    assert {"on_topic_share", *sb.REFUSAL_KINDS} <= set(res["refusal_breakdown"])
    assert res["counts"]["distinct_base_questions_per_split"] and "BM25" in res["context_construction"]
    assert "distinct answers" in " ".join(res["warnings"]) and "BM25 top-4" in text
    assert "distractors are random" not in text and f"status {res['answers_review_status']}" in text
    answers_manifest = json.loads((TRAIN / "sft_answers.v0.manifest.json").read_text(encoding="utf-8"))
    assert answers_manifest["results"]["answers_sha256"] == res["answers_sha256"]


# ------------------------------------------------------------ leak tests (these FAIL on a leak)


def _heldout(old) -> tuple[dict[str, str], dict[str, str]]:
    """Every passage and question that must never appear: all of v1, the old test side (all scripts)."""
    sides = sd.split_sides([p["id"] for p in _jsonl(OLD / "passages.jsonl")], [r["topic_group"] for r in _jsonl(OOC)])
    passages = {f"v1:{p['id']}": p["text"] for p in _jsonl(V1 / "passages.jsonl")}
    questions: dict[str, str] = {}
    for f in V1.glob("questions*.jsonl"):
        questions.update({f"v1:{q['qid']}": q["question"] for q in _jsonl(f)})
    questions.update({f"v1:{q['qid']}": q["question"] for q in _jsonl(V1 / "out_of_corpus" / "questions.jsonl")})
    for p in _jsonl(OLD / "passages.jsonl"):
        if sides["passages"][p["id"]] == "test":
            passages[f"old-test:{p['id']}"] = p["text"]
    for name in ("questions.jsonl", "questions_el_informal.jsonl", "questions_en.jsonl"):
        for i, q in enumerate(_jsonl(OLD / name)):
            if sides["passages"][q["gold"][0]] == "test":
                questions[f"old-test:{q['qid']}"] = q["question"]
                if name == "questions.jsonl":
                    questions[f"old-test:{q['qid']}-gl"] = greeklish_of(q["question"], q["qid"], i)
    for r in _jsonl(OOC):
        if sides["ooc"][r["topic_group"]] == "test":
            questions[f"old-test:{r['qid']}"] = r["question"]
    return passages, questions


def test_no_heldout_passage_question_or_qid_appears(old, examples):
    passages, questions = _heldout(old)
    assert len(passages) == 40 + 26 and len(questions) > 300
    assert sb.find_leaks(examples, passages, questions) == []
    ids = {k.split(":", 1)[1] for k in {*passages, *questions}}
    assert not ids & {e["qid"] for e in examples} and not ids & {e["gold_id"] for e in examples}


def test_leak_detector_catches_each_kind_of_leak(old, examples):
    passages, questions = _heldout(old)
    base = dict(examples[0])
    v1_passage = next(t for k, t in passages.items() if k.startswith("v1:"))
    leaky_prompt = {**base, "id": "x1", "prompt": base["prompt"] + "\n[5] " + v1_passage}
    assert any("contains passage" in f for f in sb.find_leaks([leaky_prompt], passages, questions))
    v1_question = next(t for k, t in questions.items() if k.startswith("v1:"))
    assert any(
        "question equals" in f
        for f in sb.find_leaks([{**base, "id": "x2", "question": v1_question}], passages, questions)
    )
    informal = {**base, "id": "x3", "question": v1_question.upper() + "  "}  # case / spacing do not hide a leak
    assert sb.find_leaks([informal], passages, questions)
    test_qid = next(k.split(":", 1)[1] for k in questions if k.startswith("old-test:"))
    assert any("held-out id" in f for f in sb.find_leaks([{**base, "id": "x4", "qid": test_qid}], passages, questions))
    test_pid = next(k.split(":", 1)[1] for k in passages if k.startswith("old-test:"))
    assert any(
        "held-out id" in f
        for f in sb.find_leaks([{**base, "id": "x5", "context_ids": [test_pid]}], passages, questions)
    )


def test_no_question_is_a_near_duplicate_of_a_v1_question(examples):
    v1 = [q["question"] for f in V1.glob("questions*.jsonl") for q in _jsonl(f)]
    v1 += [q["question"] for q in _jsonl(V1 / "out_of_corpus" / "questions.jsonl")]
    worst, mine, theirs = sb.jaccard_max([e["question"] for e in examples], v1)
    assert worst < sb.JACCARD_MAX, (round(worst, 2), mine, theirs)
    # self-test on Greek, English and Greeklish text
    for text in ("Πότε κλαδεύω την ελιά;", "When do I prune the olive?", "pote kladevo tin elia"):
        assert sb.jaccard_max([text], [text + " σήμερα"[:0]])[0] == 1.0
        assert sb.jaccard_max([text], ["τελείως άλλη ερώτηση για κάτι"])[0] < 0.2


def test_no_overlap_with_calibration_or_private_text_when_present(examples):
    texts = []
    for sub in ("corpora", "private"):
        base = ROOT / "data" / sub
        if base.is_dir():
            texts += [p for p in base.rglob("*") if p.is_file() and p.suffix in (".txt", ".jsonl", ".csv", ".md")]
    if not texts:
        pytest.skip("neither data/corpora nor data/private exists here (gitignored); the scan runs where they do")
    assert sb.corpus_overlap(examples, (p.read_text(encoding="utf-8", errors="ignore") for p in texts)) == 0


def test_corpus_overlap_scan_detects_a_copied_sentence_in_three_scripts(examples):
    e = examples[0]
    copied = " ".join(e["prompt"].split()[40:80])
    assert sb.corpus_overlap([e], ["unrelated text one two three"]) == 0
    assert sb.corpus_overlap([e], [copied]) > 0
    greeklish = "pote kladevo tin elia sto xorafi mou ligo prin ton xeimona"
    english = "when should the olive trees be pruned for light"
    for text in (greeklish, english):
        assert sb.corpus_overlap([{"prompt": text, "completion": ""}], [f"xxx {text} yyy"]) > 0


# ------------------------------------------------------------ token checks (fake tokenizer) and counts


def _fake_encode(text: str) -> list[int]:
    return [hash(w) % 1000 for w in text.replace("<|im_end|>", " <|im_end|>").split()]


def test_token_checks_drop_over_length_and_flag_boundary_mismatches():
    ex = [
        {"id": "a", "prompt": "Ερώτηση ελιά ", "completion": "Απάντηση [1]<|im_end|>"},
        {"id": "b", "prompt": "question about olives ", "completion": "answer [1]<|im_end|>"},
        {"id": "c", "prompt": "erotisi gia elies " * 10, "completion": "apantisi<|im_end|>"},
    ]
    kept, stats = sb.token_checks(ex, _fake_encode, max_seq=12)
    assert [e["id"] for e in kept] == ["a", "b"] and stats["dropped_over_length"] == 1
    assert stats["tokenisation_mismatches"] == 0 and stats["token_percentiles"]["max"] <= 12
    glued = {"id": "d", "prompt": "Ερώτηση", "completion": "Απάντηση<|im_end|>"}  # no space: the join merges a token
    _, stats = sb.token_checks([glued], _fake_encode, max_seq=50)
    assert stats["tokenisation_mismatches"] == 1 and stats["mismatch_ids"] == ["d"]


def test_percentiles_edge_cases():
    assert sb.percentiles([]) == dict.fromkeys(("min", "p50", "p90", "p99", "max"))
    assert sb.percentiles([5]) == {"min": 5, "p50": 5, "p90": 5, "p99": 5, "max": 5}
    p = sb.percentiles(list(range(1, 101)))
    assert (p["p50"], p["p90"], p["p99"], p["max"]) == (50, 90, 99, 100)
