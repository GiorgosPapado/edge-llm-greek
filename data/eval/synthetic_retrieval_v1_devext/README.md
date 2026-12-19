# synthetic_retrieval_v1_devext: dev-only extensions of the v1 set (A5)

This folder holds items written AFTER the SFT and prompt-arm dev results were seen, for the refusal-calibration check
(`src/edge_llm/compress/task_eval_calib.py`, `tools/task_eval.py --jobs calib`). It is a convention folder: the items
themselves are authored only if the owner keeps SFT (plan `PLAN_a1-a5-scorer-fixes.md`, Phase 4, open question 5).

Rules:

- Nothing here is part of the v1 snapshot. These files are not in `SNAPSHOT_FILES`, so the `LEDGER.json` hash of
  `data/eval/synthetic_retrieval_v1/` does not change, and they are never added to that folder.
- Dev side only. No test-side question, passage or job reads them (`task_eval.test_jobs` does not know this folder;
  a unit test pins that).
- All items are INVENTED. Desktop proxy, not a phone measurement; the numbers they give are optimistic (dev is
  already used for selection).

## `ontopic_unanswerable.v0.jsonl` (not written yet)

One JSON object per line, one base item per dev gold passage (11), each in the four scripts (44 rows):

```
{"qid": "inv1dx-001", "base_qid": "inv1dx-001", "language": "el", "question": "...", "topic_passage_id": "<dev passage id>"}
```

`language` is one of `el`, `el_informal`, `en`, `greeklish`. `el` and `en` are hand-written; `el_informal` and
`greeklish` come from `text.greeklish_of` / the informaliser. The question is on the topic of `topic_passage_id` and
no passage of the set answers it; the right answer is the not-found refusal.

## `ontopic_unanswerable.v0.manifest.json`

```
{"sha256": "<sha256 of the jsonl>", "author": "...", "side": "dev", "authored_after_dev_results": true,
 "reviewed_by": "<owner, after reading all 11 base items>"}
```

The loader refuses the file when the manifest is missing, the sha256 differs, `side` is not `dev`, the "authored
after" flag is not true or `reviewed_by` is empty. `check_ontopic_rows` also rejects a topic passage that is not a dev
passage, a qid that exists in v1, and a question with token Jaccard >= 0.6 against any v1 or old-set dev question.
The check that no passage holds a key-fact-like answer span stays a manual review.
