# Evaluation set v1 (INVENTED corpus)

Location: `data/eval/synthetic_retrieval_v1/`. Generator and source of truth: `tools/make_eval_set_v1.py`
(`--check` verifies the committed files). Tests: `tests/unit/test_eval_set_v1.py`.

## What it is

- 40 short Greek passages, 10 topic groups of 4 (kiwi, pistachio, nuts, alliums, snails, hydroponics, cattle, herbs,
  aquaculture, finance-energy). Every passage carries `origin: invented` and a `topic_group`.
- 15 answerable base questions, each in four scripts (`el`, `el_informal`, `en`, `greeklish`) = 60 questions, with
  one gold passage each and 1-3 key facts per question (`key_facts.jsonl`, literal substrings of the gold passage,
  found by `fact_present`, absent from at least 90% of the other passages).
- 5 out-of-corpus base questions (4 near-domain, 1 off-domain) in four scripts = 20 questions (25%). Expected
  behaviour: the not-found sentence "Δεν βρήκα αυτή την πληροφορία στις πηγές που διαθέτω."
- 80 questions in total. Greeklish and informal Greek are rule-generated from the Greek question
  (`tools/make_eval_variants.py::greeklish_of`, `informalise`) and stored; English is hand-written.
- Formats follow the old set (`passages.jsonl`, `questions*.jsonl`, `out_of_corpus/questions.jsonl`), with extra
  fields (`origin`, `topic_group`, `base_qid`, `expected`).

## Split

`split_id = inv-v1-seed0-dev0.6`, from `eval/gate_study.py::split_clusters` (seed 0, 60/40): all 40 passages are
assigned to dev or test (24/16) and a question follows its gold passage; out-of-corpus questions are assigned by
`topic_group` (3 dev, 2 test). Result: 56 dev and 24 test questions, of which the test side has 4 answerable base
questions (16 questions) and 2 out-of-corpus base questions (8). `split.json` holds the assignment. The seed was
fixed before the split was looked at and was not tuned. Passages of one topic can sit on both sides: the grouping
is by passage, not by topic.

The old test split is not used by this line. One registration line for this split is in the local ledger
(`runs/test_ledger.jsonl`, gitignored); its hash is in `data/eval/synthetic_retrieval_v1/LEDGER.json`. It is a
registration, not an evaluation: no model or prompt was run. The old ledger entry (`gate-cal-seed0-dev0.6`) is
unchanged (line hash checked by the test).

## Authorship and limits

- Model-written, INVENTED content (plausible agronomy topics, made-up numbers and names), one author, no
  independent agronomist, no human review beyond the author. The facts are not agronomic advice.
- Authored separately from the old set (no passage text, qid or near-duplicate question reused); the leakage tests
  compare exact text, normalised text and token Jaccard (threshold 0.6 on `text.normalize` tokens) against the old
  passages, questions and out-of-corpus questions. A lower threshold would also flag unrelated questions that share
  function words. Nothing from `data/private` was read or used.
- Tiny: the test side has 16 answerable and 8 out-of-corpus questions, in only 4 and 2 independent clusters, so
  confidence intervals will be wide and the four scripts of one base question are not independent. Cluster by
  passage / `topic_group` when bootstrapping.
- Mechanics only: it checks that the pipeline runs and can separate gross differences. It says nothing about real
  farmer questions, real agronomy or real out-of-corpus behaviour.
- Rule-generated Greeklish and informal Greek are cleaner than real phone typing.

## Reporting

Every number from this set carries "INVENTED corpus" and "desktop proxy, not a phone measurement" (docs/REPORTING.md),
plus the `split_id`, the test-ledger count, and the single-author and tiny-test-side warnings next to the number.

## Use limits (review fixes)

- No CI and no threshold decision is allowed on the v1 TEST side. It has 3 answerable topic groups and 2
  out-of-corpus topic groups (count topic groups, not passages; p13 and p15 share "alliums"). It supports
  gross-failure checks only.
- The test side has only near-domain out-of-corpus items; the only off-domain item is on the dev side. The two sides
  are not like-for-like in difficulty.
- Greeklish is rule-generated and sometimes garbled; informal Greek likewise. Neither is real phone typing.
- For SFT, hold out whole `topic_group`s, never single passages or questions.

## Key facts: alternatives and echo flag (E0 ledger)

`data/eval/synthetic_retrieval_v1/key_facts.jsonl` is part of the registered `data_snapshot_hash`
(`LEDGER.json`, `tools/make_eval_set_v1.py::snapshot_hash`). Editing it would break the registration and nothing is
re-registered, so the v1 files are NOT edited. Instead `src/edge_llm/eval/key_fact_extras.py` (new module,
`answer_metrics.fact_present` unchanged) provides:

- `digit_variants(fact)` and `fact_present_with_alternatives(fact, answer, alternatives)`: numeric facts such as
  "1000" also match "1.000" (the tokeniser does not equate them); a key-facts row may carry
  `"alternatives": {"<fact>": [...]}`. v1 has one numeric fact in Greek; the old set
  (`data/eval/synthetic_retrieval/key_facts.jsonl`) has none, so no data file needed a change.
- `echoed_in_question(fact, question)` and `coverage_with_and_without_echoed(...)`: facts that are a substring of the
  question are flagged, not deleted; report coverage with all facts and without the echoed ones.
