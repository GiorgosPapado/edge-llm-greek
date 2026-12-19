# Report (desktop proxy, not a phone measurement)

## Caveats

- DESKTOP PROXY, NOT A PHONE MEASUREMENT
- INVENTED passages and EXTRACTIVE answers: pipeline validity, not agronomic quality
- answers are 'unreviewed' until the owner spot-check (>= 20%) is recorded; never report as verified
- needs_disclaimer is a stem/dose heuristic (system rule 6), visible per row in the review sheet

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
| date | 2026-12-13 |
| git_sha | ceb7212-dirty |
| measurement_kind | desktop_proxy |
| source_results_file | sft_answers.v0.manifest.json |

## Results

```json
{
  "answers_file": "data/train/sft_answers.v0.jsonl",
  "answers_sha256": "403b93aca5d649ba520da2261ed4225c96e048863faa2196341812bb302b4a5a",
  "n_answers": 102,
  "per_language": {
    "el": 76,
    "en": 26
  },
  "per_split": {
    "train": 75,
    "val": 27
  },
  "extraction": {
    "sentences": 102,
    "whole_passage": 0
  },
  "needs_disclaimer": 16,
  "dev_passages": 38,
  "test_passages_dropped_at_load": 26,
  "review": {
    "status": "unreviewed",
    "sample_share": 0.25,
    "n_sampled": 26,
    "min_checked_share": 0.2,
    "sheet": "sft_answers.v0.review.csv"
  },
  "refusal_target": "Δεν βρήκα αυτή την πληροφορία στις πηγές που διαθέτω.",
  "refusal_target_sha256": "6a59679305b198743df1eb9c0c8f3742054260008c94876d0fb6a6befbab83b0",
  "origin": "invented-extractive"
}
```
