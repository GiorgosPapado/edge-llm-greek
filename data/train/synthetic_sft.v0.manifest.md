# Report (desktop proxy, not a phone measurement)

## Caveats

- DESKTOP PROXY, NOT A PHONE MEASUREMENT
- TINY: 304 examples from 38 dev passages (28 train / 10 val): memorisation risk is high; only ~75 distinct train answers / ~27 val answers; every passage appears in all four scripts and in refusal examples; the val loss is an overfitting alarm only
- INVENTED corpus, same author and topics as the v1 eval set: gains may reflect style match, not transfer
- targets are EXTRACTIVE reference answers, status spot-checked (the owner has NOT reviewed them unless 'spot-checked'); lexical key-fact presence is not correctness
- contexts are BM25 top-4 (the eval's retrieval, task_eval.build_retriever + greeklish_query_fn) over the example's own split pool only (28 train / 10 val passages vs 64 in the eval corpus): neighbours are fewer and the pools are small, so train contexts remain easier than the eval's; English questions retrieve nothing (no word overlap) so their answer contexts hold the gold only (context_mode gold_forced)
- on-topic refusals reuse existing questions (authored near_domain ones, or answerable ones with the gold and every fact-bearing passage removed): no new question or fact was written; whether a near_domain question is truly unanswerable by the passages rests on its authoring, not on a new check
- gold-absent refusal share is 10% of answerable variants, not 20%: 20% would make them 3/4 of all refusals at a 25% refusal share and crowd out off-domain ones
- Greeklish questions are rule-generated (tools/make_eval_variants.greeklish_of); informal and English questions come from the committed files

## Metadata

| field | value |
|---|---|
| device | n/a (data artefact, no model run) |
| soc | n/a (data artefact, no model run) |
| os | n/a (data artefact, no model run) |
| runtime | none (python data build) |
| runtime_version | n/a (data artefact, no model run) |
| model | none |
| model_revision | none |
| quant | none |
| ctx | n/a (data artefact, no model run) |
| threads | 1 |
| prompt_length | see counts / percentiles in results |
| run_count | 1 |
| date | 2026-12-14 |
| git_sha | eed64d8 |
| measurement_kind | desktop_proxy |
| source_results_file | synthetic_sft.v0.manifest.json |

## Results

```json
{
  "dataset_file": "data/train/synthetic_sft.v0.jsonl",
  "dataset_sha256": "80c8c3416422098b203467f5cd3542a2e3e185bc268bd8ed068c511a36cfce45",
  "answers_sha256": "403b93aca5d649ba520da2261ed4225c96e048863faa2196341812bb302b4a5a",
  "answers_review_status": "spot-checked",
  "counts": {
    "n_examples": 304,
    "per_split": {
      "train": 224,
      "val": 80
    },
    "per_script": {
      "el": 93,
      "el_informal": 89,
      "en": 31,
      "greeklish": 91
    },
    "per_kind": {
      "answer": 228,
      "refusal_gold_not_retrieved": 26,
      "refusal_off_domain": 24,
      "refusal_on_topic_no_gold": 26
    },
    "per_split_script": {
      "train/el": 69,
      "train/el_informal": 66,
      "train/en": 23,
      "train/greeklish": 66,
      "val/el": 24,
      "val/el_informal": 23,
      "val/en": 8,
      "val/greeklish": 25
    },
    "per_split_kind": {
      "train/answer": 168,
      "train/refusal_gold_not_retrieved": 19,
      "train/refusal_off_domain": 18,
      "train/refusal_on_topic_no_gold": 19,
      "val/answer": 60,
      "val/refusal_gold_not_retrieved": 7,
      "val/refusal_off_domain": 6,
      "val/refusal_on_topic_no_gold": 7
    },
    "per_context_mode": {
      "gold_forced": 43,
      "gold_removed": 26,
      "gold_removed_scrubbed": 1,
      "natural": 185,
      "natural_no_gold": 49
    },
    "refusal_share_per_split": {
      "train": 0.25,
      "val": 0.25
    },
    "refusal_share": 0.25,
    "refusal_breakdown": {
      "refusal_off_domain": 24,
      "refusal_on_topic_no_gold": 26,
      "refusal_gold_not_retrieved": 26
    },
    "distinct_base_questions_per_split": {
      "train": 89,
      "val": 32
    },
    "distinct_answered_base_questions_per_split": {
      "train": 75,
      "val": 27
    },
    "distinct_answers_per_split": {
      "train": 75,
      "val": 27
    },
    "n_distinct_train_passages": 28,
    "n_distinct_val_passages": 10
  },
  "dropped": {
    "gold_absent_short": 0,
    "on_topic_short": 0,
    "off_domain_short": 0
  },
  "char_length_percentiles": {
    "min": 1068,
    "p50": 1619,
    "p90": 1696,
    "p99": 1792,
    "max": 1820
  },
  "tokens": {
    "max_seq": 2048,
    "dropped_over_length": 0,
    "token_percentiles": {
      "min": 821,
      "p50": 1290,
      "p90": 1357,
      "p99": 1445,
      "max": 1473
    },
    "tokenisation_mismatches": 0,
    "mismatch_ids": [],
    "status": "run",
    "tokenizer_dir": "runs/models/qwen3-1.7b",
    "max_seq_check": "passed: 0 examples over max_seq 2048"
  },
  "split": {
    "old_set": "gate-cal-seed0-dev0.6 dev side",
    "train_val": "split_clusters seed 1, 0.75 by passage (answerable) and by topic group (out-of-corpus)",
    "test_passages_dropped_at_load": 26
  },
  "inputs": [
    "data/eval/synthetic_retrieval/passages.jsonl",
    "data/eval/synthetic_retrieval/questions.jsonl",
    "data/eval/synthetic_retrieval/questions_el_informal.jsonl",
    "data/eval/synthetic_retrieval/questions_en.jsonl",
    "data/eval/synthetic_retrieval/key_facts.jsonl",
    "data/eval/out_of_corpus/questions.jsonl",
    "data/train/sft_answers.v0.jsonl"
  ],
  "seed": 0,
  "refusal_target": "Δεν βρήκα αυτή την πληροφορία στις πηγές που διαθέτω.",
  "context_construction": "Contexts use the eval's own retrieval (compress.task_eval.build_retriever: BM25 top-4, ties to the lower index, with greeklish_query_fn for Greeklish queries) over the passages of the example's split only (train or val; test-side and held-out passages never enter). answer: BM25 top-4 with the gold at its natural rank, or, when BM25 misses it, inserted into the top-3 at a seeded position (gold_forced). refusal_gold_not_retrieved: an answerable variant shown BM25 top-4 of the pool without its gold passage. refusal_on_topic_no_gold: authored near_domain out-of-corpus questions, or answerable variants with the gold and all fact-bearing passages removed; neither invents a question or a fact. refusal_off_domain: authored off_domain/chitchat out-of-corpus questions. Every example carries base_qid; the split is by gold passage (answerable) or topic group (out-of-corpus).",
  "refusal_plan": {
    "refusal_share_target": 0.25,
    "gold_absent_share_of_answerable_variants": 0.1,
    "on_topic_share_of_remaining_refusals": 0.5
  },
  "not_built": {
    "gold_absent_short": 0,
    "on_topic_short": 0,
    "off_domain_short": 0
  },
  "refusal_breakdown": {
    "refusal_off_domain": 24,
    "refusal_on_topic_no_gold": 26,
    "refusal_gold_not_retrieved": 26,
    "on_topic_share": 0.6842
  },
  "warnings": [
    "rows are not independent: train has ~75 distinct answers and val ~27 (the four script variants of one base question share one answer); distinct base questions per split: 89 train / 32 val; val gives ~27 independent answerable questions, so the val loss is an overfitting alarm, not a generalisation estimate"
  ]
}
```
