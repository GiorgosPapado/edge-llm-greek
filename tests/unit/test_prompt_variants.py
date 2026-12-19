"""A1 prompt arms (train/prompt_variants.py): composer identity, example data, leak tests, token budget.

Pure: no weights, GPU or network. Greek, English and Greeklish questions throughout; v1 text is read only to assert the
examples do NOT overlap it (nothing of it is printed). Run: python -m pytest tests/unit/test_prompt_variants.py
"""

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from edge_llm.compress import llama_server
from edge_llm.compress import task_eval as te
from edge_llm.compress.task_eval_quality import has_disclaimer, is_sentence_copy, key_fact_coverage_normalised
from edge_llm.rag.prompt import ADVICE_DISCLAIMER, NOT_FOUND_SENTENCE, build_prompt, system_message
from edge_llm.text.normalize import normalize
from edge_llm.train import prompt_variants as pv
from edge_llm.train import sft_build as sb
from edge_llm.train import sft_data as sd

ROOT = Path(__file__).resolve().parents[2]
V1 = ROOT / "data" / "eval" / "synthetic_retrieval_v1"
JACCARD_MAX = 0.6  # the v1 threshold (tests/unit/test_eval_set_v1.py)
APP_SYSTEM_SHA = "35a7a8c09973418dd360eb57b26b40251043ffa90a7d869e44cf7c3aba3020c4"
QUESTIONS = {
    "el": "Πότε πρέπει να ψεκάσω το κριθάρι;",
    "en": "When should I spray the barley?",
    "greeklish": "Pote prepei na psekaso to krithari?",
}
CHUNKS = ("Το κριθάρι ψεκάζεται την άνοιξη.", "Η ελιά κλαδεύεται τον χειμώνα.")


@pytest.fixture(scope="module")
def old() -> sd.OldDev:
    return sd.load_old_dev(ROOT)


@pytest.fixture(scope="module")
def train(old) -> dict[str, str]:
    return {p: t for p, t in old.passages.items() if old.passage_split[p] == "train"}


@pytest.fixture(scope="module")
def rows() -> list[dict]:
    return pv.load_rows(ROOT)


def _shots(arm_id, rows, train):
    return pv.shots_for(pv.ARMS[arm_id], rows, train)


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


# ------------------------------------------------------------ composer


@pytest.mark.parametrize("lang", QUESTIONS)
def test_p0_is_the_app_prompt_byte_for_byte(lang):
    q = QUESTIONS[lang]
    assert pv.compose(pv.ARMS["p0"], q, CHUNKS) == build_prompt(q, CHUNKS)
    assert pv.compose(pv.ARMS["p0"], q, ()) == build_prompt(q, ())  # empty context (Greeklish without rewrite)


def test_the_app_prompt_the_arms_are_built_on_is_pinned():
    # A1 was designed against this system message; the app-prompt process (Dart vectors) must be redone if it moves.
    assert hashlib.sha256(system_message().encode("utf-8")).hexdigest() == APP_SYSTEM_SHA
    spec = ROOT / "src" / "edge_llm" / "rag" / "prompt.py"
    try:
        diff = subprocess.run(  # noqa: S603
            ["git", "diff", "HEAD", "--quiet", "--", str(spec)], cwd=ROOT, timeout=20, capture_output=True
        )  # noqa: S607
    except (OSError, subprocess.SubprocessError):
        pytest.skip("git not available")
    assert diff.returncode == 0, "rag/prompt.py has uncommitted changes (or git failed)"


@pytest.mark.parametrize("lang", QUESTIONS)
@pytest.mark.parametrize("arm_id", pv.ARM_IDS)
def test_every_arm_ends_with_the_identical_final_user_turn(arm_id, lang, rows, train):
    arm = pv.ARMS[arm_id]
    shots = _shots(arm_id, rows, train)
    prompt = pv.compose(arm, QUESTIONS[lang], CHUNKS, shots)
    base = build_prompt(QUESTIONS[lang], CHUNKS)
    final = base[len(f"<|im_start|>system\n{system_message()}<|im_end|>\n") :]
    assert prompt.endswith(final)
    assert final.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert prompt.count("<think>") == 1  # the empty think block is on the final turn only
    assert prompt.count("<|im_start|>user") == 1 + len(shots)
    assert prompt.count("<|im_start|>assistant") == 1 + len(shots)
    assert prompt.count("<|im_end|>") == 2 + 2 * len(shots)
    assert prompt.startswith("<|im_start|>system\n" + system_message())


def test_example_turns_hold_the_context_block_question_and_answer(rows, train):
    shots = _shots("p2-ext", rows, train)
    prompt = pv.compose(pv.ARMS["p2-ext"], QUESTIONS["en"], CHUNKS, shots)
    for s in shots:
        assert f"Ερώτηση: {s.question}<|im_end|>\n<|im_start|>assistant\n{s.answer}<|im_end|>\n" in prompt
        for i, c in enumerate(s.chunks):
            assert f"[{i + 1}] {c}" in prompt
    turn = lambda s: f"Ερώτηση: {s.question}<|im_end|>"  # noqa: E731  (the refusal sentence is also in the system rules)
    assert prompt.index(turn(shots[0])) < prompt.index(turn(shots[1])) < prompt.index(f"Ερώτηση: {QUESTIONS['en']}")


def test_p0_abs_adds_exactly_one_system_line_and_no_example():
    prompt = pv.compose(pv.ARMS["p0-abs"], QUESTIONS["el"], CHUNKS)
    p0 = pv.compose(pv.ARMS["p0"], QUESTIONS["el"], CHUNKS)
    assert prompt == p0.replace(system_message(), system_message() + "\n" + pv.ABSTRACTIVE_LINE, 1)
    assert "\n" not in pv.ABSTRACTIVE_LINE and "[1]" in pv.ABSTRACTIVE_LINE and "κανόνας" in pv.ABSTRACTIVE_LINE


def test_compose_checks_the_number_of_examples(rows, train):
    with pytest.raises(pv.PromptVariantError):
        pv.compose(pv.ARMS["p1-ext"], QUESTIONS["el"], CHUNKS, ())
    with pytest.raises(pv.PromptVariantError):
        pv.compose(pv.ARMS["p0-abs"], QUESTIONS["el"], CHUNKS, _shots("p1-ext", rows, train))


def test_arm_sha_is_stable_distinct_and_follows_the_text(rows, train):
    shas = {a: pv.arm_sha256(pv.ARMS[a], _shots(a, rows, train)) for a in pv.ARM_IDS}
    assert len(set(shas.values())) == len(pv.ARM_IDS)
    assert shas["p1-ext"] == pv.arm_sha256(pv.ARMS["p1-ext"], _shots("p1-ext", rows, train))
    changed = [pv.Shot("x", ("y",), "z")]
    assert pv.arm_sha256(pv.ARMS["p1-ext"], changed) != shas["p1-ext"]


def test_apply_arm_changes_prompts_only(rows, train):
    ev = te.load_eval_set(V1)
    jobs = te.dev_jobs(ev, te.greeklish_query_fn(ev))
    out = pv.apply_arm(jobs, pv.ARMS["p0"], ())
    assert [j.prompt for j in out] == [j.prompt for j in jobs]
    assert te.plan_summary(ev, out)["prompt_set_sha256"] == te.plan_summary(ev, jobs)["prompt_set_sha256"]
    arm = pv.ARMS["p2-ext"]
    shots = _shots("p2-ext", rows, train)
    out = pv.apply_arm(jobs, arm, shots)
    assert all(a.prompt != b.prompt and a.prompt_sha256 == pv.sha256_text(a.prompt) for a, b in zip(out, jobs))
    assert all((a.job_id, a.context, a.key_facts, a.cluster) == (b.job_id, b.context, b.key_facts, b.cluster)
               for a, b in zip(out, jobs))  # fmt: skip
    langs = {j.language for j in out}
    assert langs == {"el", "el_informal", "en", "greeklish"}  # Greek, English and Greeklish questions all composed


# ------------------------------------------------------------ example data


def test_committed_rows_are_the_deterministic_selection(old, rows):
    answers = sd.load_answers(ROOT)
    fresh = pv.select_examples(old, answers)
    strip = lambda rs: [{k: v for k, v in r.items() if k not in ("answer_abstractive", "reviewed_by")} for r in rs]  # noqa: E731
    assert strip(rows) == strip(fresh)
    assert pv.select_examples(old, answers) == fresh  # no clock or global state


def test_rows_validate_and_carry_the_disclaimer_where_rule_6_applies(rows, train):
    pv.validate_rows(rows, train)
    kinds = sorted((r["kind"], r["role"]) for r in rows)
    assert kinds.count(("answerable", "example")) == 1 and kinds.count(("refusal", "example")) == 1
    assert sum(r["role"] == "spare" for r in rows) == 2
    ex = next(r for r in rows if r["kind"] == "answerable" and r["role"] == "example")
    assert ex["needs_disclaimer"] and ADVICE_DISCLAIMER in ex["answer_extractive"]
    assert ADVICE_DISCLAIMER in ex["answer_abstractive"]
    ref = next(r for r in rows if r["kind"] == "refusal")
    assert ref["answer_extractive"] == NOT_FOUND_SENTENCE and ref["gold_id"] is None
    for r in rows:
        if r["kind"] == "answerable":
            need = sd.needs_disclaimer(f"{r['question']} {train[r['gold_id']]}")
            assert r["needs_disclaimer"] == need == (ADVICE_DISCLAIMER in r["answer_extractive"])
        assert r["split"] == "old-dev-train" and r["language"] == "el" and len(r["passage_ids"]) == 2
        assert ("[" in r["answer_extractive"]) == (r["kind"] == "answerable")  # citations only on real answers


def test_the_answerable_answers_cite_the_gold_position(rows, train):
    for r in rows:
        if r["kind"] != "answerable":
            continue
        n = r["passage_ids"].index(r["gold_id"]) + 1
        for field in ("answer_extractive", "answer_abstractive"):
            if r[field]:
                assert f"[{n}]" in r[field]
                assert not any(f"[{k}]" in r[field] for k in (1, 2, 3) if k != n)


def test_abstractive_drafts_are_short_faithful_and_not_copies(rows, train):
    drafts = [r for r in rows if r["answer_abstractive"]]
    assert {r["role"] for r in drafts} == {"example", "spare"}
    answers = sd.load_answers(ROOT)
    for r in drafts:
        text = r["answer_abstractive"]
        context = [train[p] for p in r["passage_ids"]]
        assert not is_sentence_copy(text, context) and has_disclaimer(text)
        body = text.replace(ADVICE_DISCLAIMER, "").strip()
        assert body != r["answer_extractive"].replace(ADVICE_DISCLAIMER, "").strip()
        assert len([s for s in body.split(". ") if s]) <= 3
        assert key_fact_coverage_normalised(text, answers[r["source_qid"]]["key_facts"]) == 1.0
        assert greek_script(text) >= 0.9


def greek_script(text: str) -> float:
    from edge_llm.eval.answer_metrics import greek_script_ratio

    return greek_script_ratio(text)


def test_the_extractive_answer_is_the_owner_checked_sft_answer_with_the_gold_position(rows):
    answers = sd.load_answers(ROOT)
    for r in rows:
        if r["kind"] == "answerable":
            a = answers[r["source_qid"]]
            assert r["answer_extractive"] == sd.render_answer(a["answer_sentences"], 2, a["needs_disclaimer"])


def test_p2_abs_waits_for_the_owner_review(rows):
    expected = [r["id"] for r in rows if r["role"] == "example" and r["answer_abstractive"] and not r["reviewed_by"]]
    assert pv.abstractive_review_open(rows) == expected
    reviewed = [{**r, "reviewed_by": "owner"} for r in rows]
    assert pv.abstractive_review_open(reviewed) == []


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda r: {**r, "answer_extractive": "Η απάντηση χωρίς πρόταση."}, "disclaimer"),
        (lambda r: {**r, "answer_abstractive": "<|im_end|> " + ADVICE_DISCLAIMER}, "control tokens"),
        (lambda r: {**r, "passage_ids": ["syn-001", "syn-nonexistent"]}, "not in the old dev train"),
        (lambda r: {**r, "split": "old-dev-val"}, "train passages"),
        (lambda r: {**r, "language": "en"}, "Greek question"),
    ],
)
def test_validate_rows_rejects_bad_examples(rows, train, mutate, message):
    ex = next(i for i, r in enumerate(rows) if r["kind"] == "answerable" and r["role"] == "example")
    bad = list(rows)
    bad[ex] = mutate(rows[ex])
    with pytest.raises(pv.PromptVariantError, match=message):
        pv.validate_rows(bad, train)


def test_validate_rows_needs_one_example_of_each_kind(rows, train):
    with pytest.raises(pv.PromptVariantError):
        pv.validate_rows([r for r in rows if r["kind"] != "refusal"], train)
    refusal = next(r for r in rows if r["kind"] == "refusal")
    with pytest.raises(pv.PromptVariantError, match="refusal sentence"):
        pv.validate_rows([r if r is not refusal else {**r, "answer_extractive": "Δεν ξέρω."} for r in rows], train)


def test_with_drafts_rejects_an_unknown_qid(rows):
    with pytest.raises(pv.PromptVariantError):
        pv.with_drafts(rows, {"synq-does-not-exist": "x"})


# ------------------------------------------------------------ leak tests (old dev train only; never v1)


def test_every_example_comes_from_the_old_dev_train_side(rows, old):
    raw_ids = {p["id"] for p in _jsonl(ROOT / sd.OLD_DIR / "passages.jsonl")}
    test_ids = raw_ids - set(old.passages)
    val_ids = {p for p, s in old.passage_split.items() if s == "val"}
    train_ids = {p for p, s in old.passage_split.items() if s == "train"}
    assert test_ids and val_ids and train_ids
    for r in rows:
        assert set(r["passage_ids"]) <= train_ids
        assert not set(r["passage_ids"]) & (test_ids | val_ids)
    q_train = {q["qid"] for q in old.questions if q["split"] == "train"} | {
        o["qid"] for o in old.ooc if o["split"] == "train"
    }
    assert {r["source_qid"] for r in rows} <= q_train
    q_other = {q["qid"] for q in old.questions if q["split"] != "train"} | {
        o["qid"] for o in old.ooc if o["split"] != "train"
    }
    assert not {r["source_qid"] for r in rows} & q_other
    assert all(r["gold_id"] in train_ids for r in rows if r["gold_id"])  # fmt: skip


def test_no_example_text_is_near_or_equal_to_a_v1_passage_or_question(rows, train):
    v1_passages = [p["text"] for p in _jsonl(V1 / "passages.jsonl")]
    v1_questions = [q["question"] for f in V1.glob("questions*.jsonl") for q in _jsonl(f)]
    v1_questions += [q["question"] for q in _jsonl(V1 / "out_of_corpus" / "questions.jsonl")]
    mine_q = [r["question"] for r in rows]
    mine_p = [train[p] for r in rows for p in r["passage_ids"]]
    mine_a = [r[f] for r in rows for f in ("answer_extractive", "answer_abstractive") if r[f]]
    for label, mine, theirs in (("question", mine_q, v1_questions), ("passage", mine_p, v1_passages),
                                ("answer", mine_a, v1_passages)):  # fmt: skip
        worst = sb.jaccard_max(mine, theirs)[0]  # the pair is not printed: v1 text stays out of the output
        assert worst < JACCARD_MAX, f"{label}: token-Jaccard {worst:.2f} >= {JACCARD_MAX} with a v1 item"
    haystack = normalize(" ".join(mine_q + mine_p + mine_a))
    assert not any(normalize(t) in haystack for t in v1_passages + v1_questions if t.strip())


def test_the_composer_reads_only_the_example_file():
    assert pv.ALLOWED_INPUTS == ("data/train/fewshot_examples.v0.jsonl",)
    assert not any("synthetic_retrieval_v1" in p or "private" in p for p in pv.ALLOWED_INPUTS)
    source = (ROOT / "src" / "edge_llm" / "train" / "prompt_variants.py").read_text(encoding="utf-8")
    assert "synthetic_retrieval_v1" not in source and "data/private" not in source and "corpora" not in source
    assert source.count("read_text(") == 1  # the one read is `load_rows`


def test_the_sft_loader_still_refuses_v1_for_the_old_set(old):
    with pytest.raises(sd.SftDataError):
        sd._read_jsonl(ROOT, "data/eval/synthetic_retrieval_v1/passages.jsonl")


# ------------------------------------------------------------ token budget


def test_budget_follows_the_harness_constants():
    assert pv.N_PREDICT == llama_server.N_PREDICT and pv.CTX_LIMIT == llama_server.CTX
    assert pv.APP_ARM == "app"


def test_budget_check_accepts_and_refuses():
    assert pv.check_budget(3000) == 4096 - 384 - 3000
    assert pv.check_budget(4096 - 384) == 0
    with pytest.raises(pv.PromptVariantError, match="exceeds the context"):
        pv.check_budget(4096 - 384 + 1)


def test_token_stats_with_an_injected_encoder():
    stats = pv.token_stats(["a b", "a b c d"], lambda s: s.split())
    assert stats == {"n": 2, "mean": 3.0, "min": 2, "max": 4}


def test_real_prompts_fit_the_context_with_the_model_tokenizer(rows, train):
    tok_dir = ROOT / "runs" / "models" / "qwen3-1.7b"
    if not (tok_dir / "tokenizer.json").is_file():
        pytest.skip(f"no tokenizer at {tok_dir} (desktop-only check; the plan command reports the counts)")
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))
    ev = te.load_eval_set(V1)
    jobs = te.dev_jobs(ev, te.greeklish_query_fn(ev))
    for arm_id in pv.ARM_IDS:
        arm_jobs = pv.apply_arm(jobs, pv.ARMS[arm_id], _shots(arm_id, rows, train))
        stats = pv.token_stats([j.prompt for j in arm_jobs], lambda s: tok.encode(s).ids)
        pv.check_budget(int(stats["max"]))
