# Not-found gate: which score decides that a question has no answer

*Desktop proxy, not a phone measurement. Invented questions and passages unless stated.*

## Summary

**What was tested.** Before a model answers, a gate looks at the retrieval scores and refuses if nothing relevant was found.
Four scores were compared. The score and its threshold were chosen on a dev split (at most 5% of answerable questions
refused) and evaluated on a held-out test split: 170 answerable questions (26 passages) and 52 unanswerable ones (13 topic
groups), in Greek, informal Greek, English and Greeklish.

| Score | Threshold | Unanswerable let through (n=52) | Answerable refused (n=170) | AUC (95% CI) |
|---|---|---|---|---|
| S1 with the uncalibrated placeholder | 0.3 | 100.0% (100 to 100) | 0.0% (0 to 0) | as S1 |
| S1: best cosine | 0.7833 | 67.3% (56 to 77) | 4.7% (2 to 7) | 0.942 (0.919 to 0.964) |
| S2: best cosine minus mean of the next ones (chosen on dev) | 0.0235 | 26.9% (13 to 42) | 4.1% (2 to 7) | 0.965 (0.939 to 0.985) |
| S3: z-score of the best cosine | 2.3951 | 32.7% (17 to 48) | 5.3% (3 to 8) | 0.945 (0.916 to 0.971) |
| S4: logistic regression on dense and BM25 scores | -1.1532 | 71.2% (62 to 79) | 4.7% (2 to 7) | 0.940 (0.919 to 0.961) |

The chosen score by language of the question:

| Language | Unanswerable let through | Answerable refused |
|---|---|---|
| el | 53.8% (31 to 77), n=13 | 0.0% (0 to 0), n=52 |
| el_informal | 15.4% (0 to 38), n=13 | 3.9% (0 to 10), n=52 |
| en | 23.1% (0 to 46), n=13 | 28.6% (7 to 57), n=14 |
| greeklish | 15.4% (0 to 38), n=13 | 1.9% (0 to 6), n=52 |

**Conclusion.** With both thresholds set on dev, moving from the best-cosine score to the margin score cut the unanswerable
questions let through from 67.3% to 26.9%, at about the same cost in refused answerable questions (4.7% and 4.1%). The
original placeholder threshold refused nothing.

**Read it with care.** The AUC gain of S2 over S1 on test is +0.023 with a 95% CI of -0.001 to +0.048, which includes 0.
English is weak: 4 of 14 answerable English questions were refused. The threshold fits this embedder and this invented
corpus only.

## Caveats

- DESKTOP PROXY, NOT A PHONE MEASUREMENT
- desktop proxy, not a phone measurement; INVENTED corpus; provisional threshold
- Passages and both question sets are invented by one author (data/eval/synthetic_retrieval, data/eval/out_of_corpus): optimistic, not real farmer language; 64 passages, 32 topic groups, so every interval is wide and the dev/test split has only ~26 test passages and ~13 test topic groups.
- Threshold and score are chosen on dev only; the test split evaluation is ledger-guarded (the ledger runs/test_ledger.jsonl is local and gitignored; its line hash is committed in results/rag/gate_calibration_ledger.txt). Distributions and descriptive AUCs use all items and nothing is chosen from them. Dev numbers are optimistic.
- In-corpus clusters are split by gold passage, so a topic pair can straddle dev/test (known limitation; a fix needs a new test split).
- Multiple comparisons: S2, S3 and S4 are each compared with S1 using an unadjusted 95% CI; with three comparisons the chance that at least one CI excludes 0 by luck is higher than 5%.
- FRR/FAR are descriptive of THIS invented test; real farmer questions are probably harder.
- The threshold is specific to this embedder, quantisation, corpus and query transform; it must not be reused for other corpora. Status stays 'provisional_synthetic' at best, never 'calibrated'.
- Single run, single seed (0), single desktop CPU; the phone's Dart tokenizer and ONNX build differ slightly from this run (int8 vs fp32 cosine parity 0.98-0.99 in embedder_study).
- Greeklish in-corpus questions are rule-generated (tools/make_greeklish_fixtures.py), informal Greek is rule-derived (tools/make_eval_variants.py); the four variants of one out-of-corpus question share a topic group.

## Metadata

| field | value |
|---|---|
| device | Windows laptop (Intel Core i5-11400H, NVIDIA RTX 3060 Laptop 6 GB, 24 GB RAM) |
| soc | Intel64 Family 6 Model 141 Stepping 1, GenuineIntel |
| os | Windows 11 (10.0.26200) |
| ram_gb | 23.77 |
| runtime | onnxruntime (CPUExecutionProvider) query encoder; torch fp32 passage index and reference |
| runtime_version | torch 2.15.0+cpu, onnxruntime 1.32.0, transformers 5.22.2, python 3.12.10 |
| model | intfloat/multilingual-e5-small |
| model_revision | multilingual-e5-small@614241f622f53c4eeff9890bdc4f31cfecc418b3 |
| quant | queries: onnx int8 (ORT dynamic QInt8); passages: torch fp32, fp32 index (as build_app_assets.py) |
| ctx | max_length 512 |
| threads | 4 |
| prompt_length | queries of 1-20 words, no generation |
| run_count | 1 run, seed 0, dev fraction 0.6, n_boot 2000 |
| date | 2026-12-04 |
| git_sha | 691489d-dirty |
| measurement_kind | desktop_proxy |
| corpus | data/eval/synthetic_retrieval passages (64, INVENTED) + data/eval/out_of_corpus (128, INVENTED) |
| n_questions | 552 |
| max_frr_target | 0.05 |
| n_boot | 2000 |
| licence_status | unverified |
| label | desktop proxy, not a phone measurement; INVENTED corpus; provisional threshold |
| data_snapshot_hash | de20bfe84d6f75901ce090a81471e367a2d8934fd24a8b04258bc0209e4b93f8 |
| source_results_file | gate_calibration.json |
| descriptive_sections_refreshed | 2026-12-04 |
| refresh_git_sha | 691489d-dirty |
| refresh_note | added false_accept_by_kind, at_shipped_threshold_all_items, recommendation, caveats; test section and all other numbers unchanged (no test evaluation) |

## Results

Full results: [`gate_calibration.json`](gate_calibration.json) (key `results`). Regenerate with
`python -m edge_llm.cli gate-calibration`. It needs model files that are not in git. A rerun overwrites this page, including the summary.
