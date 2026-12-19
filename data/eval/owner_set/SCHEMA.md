# Owner model-comparison set: schema and rules

Plan: `docs/plans/PLAN_owner-model-test-set.md`. Code: `src/edge_llm/eval/owner_set.py`, `owner_set_build.py`,
`tools/owner_set.py`. Tiny invented test fixture: `tests/fixtures/owner_set_tiny/`.

## Rules (read first)

- **Owner acceptance check, not a ledger test and never training data.** The set must never feed SFT data, few-shot
  examples, prompt-arm design or threshold tuning. Tests assert that no `src/edge_llm/train` module, SFT tool or prompt
  allowlist names it.
- **Private by default.** The text lives in `data/private/owner_set/v0/` (gitignored). Committed: this doc, the code, the
  fixture, the text-free manifest `data/eval/owner_set/owner_set.v0.manifest.json` and aggregate results. Results show
  opaque qids and aggregates, never question, passage or answer text. Blind sheets and per-answer dumps go to
  `runs/owner_review/` (gitignored). `owner-real` rows (real farmer questions) may only live under `data/private/`.
- **The drafting agent never opens v1, the old set or `data/train/`.** Only `owner_set.check_leaks` reads them.
- **Frozen before the first model run.** The manifest sha256 pins the version a result used. Every report increments
  `looks`. An edit after any result exists makes a new version labelled "edited after results were seen".
  Selection on this set is optimistic. Desktop numbers are "desktop proxy, not a phone measurement".
- Source text and its language are kept as written; variants are separate rows with `language` (no silent translation).
  Questions are el, en, greeklish (`el_informal` allowed); answers are always Greek.

## Files of `data/private/owner_set/v0/`

| file | content |
|---|---|
| `passages.jsonl` | `pid`, `text` (Greek), `topic`, `origin` in {invented-agent, owner-written, public-<licence-id>} |
| `items.jsonl` | one row per question (below), JSON with sorted keys, LF |
| `review.csv` | owner sheet (UTF-8 BOM): qid, base_qid, category, language, sampled, question, passages (400 chars each), key_facts, options_letter, agent_note, verdict (ok/edit/drop), edited_question, edited_key_facts, owner_notes |
| `items.pre_review.jsonl` | the drafted items; `apply-review` always starts from it, so it can be re-run |
| `review_status.json` | status (`reviewed`/`unreviewed`), n_items, n_checked, n_dropped, n_edited, reviewer, date, items_sha256 |
| `manifest.json` | text-free manifest (also committed): per-file sha256, `set_sha256`, counts category x language x origin, drafted_by, reviewed_by, review block, leak-check report, frozen_on, `looks`, `edited_after_results`, `review_label` |

`set_sha256` = sha256 over `name + NUL + bytes` of `items.jsonl` and `passages.jsonl` (sorted by name), the
`task_eval.snapshot_hash` algorithm.

## `items.jsonl` row

- `qid`: `os-<a|b|c>-NNN` for a base item, `<base>-en`, `-gl` (greeklish), `-inf` (el_informal) for variants.
- `base_qid`: the base item's qid (a base item has `qid == base_qid`). Cluster for (c). For (a)/(b) the cluster is the
  gold or topic passage.
- `category`: `rag_answerable` | `rag_refuse_offdomain` | `rag_refuse_ontopic` | `gen_short` | `gen_mc`.
- `language`, `question`, `origin` in {invented-agent, owner-written, owner-real, public-<licence-id>}.
- `context_ids` (rag only, at most 4, FIXED at build time and stored: every model sees byte-identical prompts):
  answerable = gold + 3 BM25 distractors with a seeded gold position; off-domain = BM25 top-4 (score > 0, may be empty);
  on-topic = the 4 most on-topic passages, none carrying a key fact. Variants copy the base item's contexts.
- `gold_pid` (answerable only).
- `key_facts`: alternative groups `[[alt, alt], ...]`; a group counts when ANY alternative is present (normalised
  matching). Answerable: every group is present in the gold passage. On-topic refusal: the facts the question needs,
  absent from every context passage. gen_short: the expected facts. Off-domain and gen_mc: none.
- `options` {A..D} and `answer_letter` (gen_mc only; letters balanced over A-D by a seeded shuffle at draft time).
- `disclaimer_expected`: derived (answerable only): the question or gold passage concerns doses, pesticides, spraying
  or health (`sft_data.needs_disclaimer`). The loader rejects a stored value that differs.
- `review_verdict`: `ok` or `edit` once the owner judged the item (`drop` removes the row). `agent_note` optional.
- A variant shares its base's `context_ids`, `gold_pid`, `key_facts` and `answer_letter` (checked).

## Loader refusals (`owner_set.load_set`)

A missing `manifest.json`; a sha256 mismatch (files vs manifest); schema problems; unreviewed base items unless
`--allow-unreviewed` (the run is then labelled UNREVIEWED); any leak-check finding; an `owner-real` row outside
`data/private/`; an empty reference corpus (the leak check could not run).

## Leak check (build and every load; output names ids and scores, never text)

- Question token-Jaccard (accent-folded) must be below 0.6 against all v1 questions (dev and test sides), the old set,
  the out-of-corpus files, `data/train/*.jsonl` and `fewshot_examples.v0.jsonl`; and across different base items of the set.
- 8-word shingle overlap between owner passages and the v1, old-set and train passage/prompt/answer text must be 0.

## Workflow

`draft-skeleton` -> agent drafts passages and items -> `build-contexts` -> `check` -> `review-sheet` -> owner verdicts
on all base items and a seeded 25% of the variants (`sampled` = yes) -> `apply-review --reviewer NAME` -> `manifest
--drafted-by NAME` (freeze) -> commit the text-free manifest.

## Scoring definitions (implemented in Phase 3)

See the plan: (a) scorer v2 columns; (b) `correct_refusal` / `answered_anyway` split by off-domain and on-topic;
gen_short = normalised key-fact coverage over alternative groups, `all_facts`, Greek-script floor, `refused`;
gen_mc = accuracy, unparseable rate, letter distribution. The (c) prompt family is `general-v0`.
