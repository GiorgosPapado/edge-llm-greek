# Report (desktop proxy, not a phone measurement)

## Caveats

- DESKTOP PROXY, NOT A PHONE MEASUREMENT
- DESKTOP PROXY, NOT A PHONE MEASUREMENT
- INVENTED passages; text from the old set's dev TRAIN side only; never v1 dev/test
- abstractive answers are agent-authored and 'unreviewed' until the owner sets reviewed_by on those rows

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
| prompt_length | 2 passages per example context |
| run_count | 1 |
| date | 2026-12-18 |
| git_sha | a3bef42 |
| measurement_kind | desktop_proxy |
| source_results_file | fewshot_examples.v0.manifest.json |

## Results

```json
{
  "examples_file": "data/train/fewshot_examples.v0.jsonl",
  "examples_sha256": "1f6fae2aa33295a4a887d23e826185d4182b2b8f942815ef2973de063b7f0ab5",
  "n_rows": 4,
  "roles": {
    "fewshot-synq-074": "answerable/example",
    "fewshot-synq-056": "answerable/spare",
    "fewshot-synq-049": "answerable/spare",
    "fewshot-ooc-019-el": "refusal/example"
  },
  "passages_used": [
    "syn-001",
    "syn-024",
    "syn-025",
    "syn-028",
    "syn-037",
    "syn-054",
    "syn-062"
  ],
  "split": "old-dev-train",
  "origin": "invented-old-dev-train",
  "selection": "sha256 rank, salt 'fewshot-v0'",
  "abstractive_review": {
    "rows": [
      "fewshot-synq-074",
      "fewshot-synq-056"
    ],
    "status": "unreviewed"
  },
  "arms": {
    "p0": 0,
    "p0-abs": 1,
    "p1-ext": 2,
    "p2-ext": 3,
    "p2-abs": 4
  }
}
```
