# edge-llm

- **Goal:** Measure how far a Greek question-answering assistant can go offline on a phone.
- **What I did:** Built the measurement tools and an Android test app, and compared small models, search and compression.
- **Result:** Unanswerable questions let through fell from 67% to 27%; Greeklish search rose from 1% to 96%.
- **Not included:** Real user questions, long phone runs.
- **Finished:** 26 December 2026
- **Data availability:** The model files for this project are archived on external storage and not included in this repository.

How far can a Greek question-answering assistant go when it runs entirely offline on a phone? This repository measures
it: a small language model plus document search, tested on a laptop or desktop first and then in an Android app.

## Main findings

| Finding | Result | Measured on | Source |
|---|---|---|---|
| A better "is the answer in the documents?" score lets fewer unanswerable questions through | from 67% to 27% | Laptop, 52 unanswerable test questions | [gate calibration](results/rag/gate_calibration.md) |
| Converting Greeklish (Greek typed in Latin letters) to Greek script makes keyword search work | right passage in the top 4: from 1% to 96% | Desktop CPU, 128 questions | [Greeklish retrieval](results/greeklish_retrieval.md) |
| Small models answer at usable speed on a phone | 98 tokens/s (Qwen3-0.6B), 25 tokens/s (Gemma 4 E2B) | Phone, one short run each | [phone results](results/phone/README.md) |
| The 0.6B model refuses too much, even when given the right passage | 73% of answerable questions refused, against 11% for the 1.7B model | Laptop, 110 questions | [refusal study](results/rag/refusal_study.md) |
| An 8-bit KV cache saves 47% of the cache memory | perplexity changes by less than 0.2% | Desktop, Greek Wikipedia text | [KV-cache grid](results/compression/kv_grid.md) |

![Two before-and-after bar pairs. Unanswerable questions let through: 67% with the best-cosine score, 27% with the margin score. Greeklish questions with the right passage in the top 4: 1% as typed, 96% after conversion to Greek script.](docs/readme_chart.svg)

All questions and passages are invented, so these numbers compare methods; they do not predict accuracy for real users.

## Run it

Needs Python 3.11 or newer. The tests need no model weights, network or phone.

```
git clone https://github.com/GiorgosPapado/edge-llm-greek.git
cd edge-llm-greek
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest -q
python -m ruff check .
python tools/greeklish_retrieval.py --out-dir runs/greeklish   # reproduces the Greeklish result, no model needed
python -m edge_llm.cli smoke     # whole harness on a FAKE model; output in runs/smoke, not a measurement
```

The `Makefile` wraps the common commands if you have `make`. Running real models needs extra dependencies (see
`pyproject.toml`), weights you download yourself and, for some studies, llama.cpp. Building the phone app is described
in `docs/APP_TEST_BUILD.md`.

## The findings in detail

**Refusing when the documents have no answer.** A gate looks at the retrieval scores before the model answers. The first
version used the similarity of the best passage; the second uses its margin over the next ones. Both thresholds were set
on separate questions so that at most 5% of answerable questions are refused. On the test questions the margin score let
27% of unanswerable questions through (95% CI 13% to 42%) instead of 67% (56% to 77%), and refused about 4% of the 170
answerable ones. The original, uncalibrated threshold let all 52 through.

**Greeklish.** The 1% and 96% are for BM25 keyword search over 64 passages; the original Greek questions score 92%. An
embedding model already finds 38% to 52% of the Greeklish questions unconverted, and 95% to 98% after conversion
([embedder study](results/rag/embedder_study.md)).

**On the phone.** Samsung SM-S931B, Android 16, llamadart 0.25.0 (llama.cpp), Q4_K_M weights, 4 threads, context 4096,
2026-12-05.

| Model | Decode speed | Model load |
|---|---|---|
| Qwen3-0.6B (revision `50968a4`) | 97.6 tokens/s | 0.8 s |
| Gemma 4 E2B-it (revision `0314792`) | 24.9 tokens/s | 3.9 s |

One run each, no warm-up, an 82-character Greek prompt and at most 48 generated tokens. In an offline test of ten
questions, Gemma 4 E2B answered all 5 answerable Greek and Greeklish questions and refused all 3 that the documents could
not answer, but it got both English questions wrong. "Answered" does not mean answered correctly: at least one answer was
about the wrong topic.

**Compression and fine-tuning** (desktop):

- [Quantisation ladder](results/compression/ladder_intrinsic.md): 4-bit files are about a third of the full size and cost
  5% to 10% in perplexity; quality falls fast below 4 bits.
- [Task evaluation](results/compression/task_eval_dev.md): the 1.7B model stays usable at 4 bits; the 0.6B model is not a
  usable baseline.
- [Fine-tuning](results/adaptation/sft_dev_compare.md): raised the key-fact score mostly by copying passages, so it is not
  evidence of better answers.

Each page starts with a summary, followed by caveats, metadata and tables. The full data is in the JSON file beside it.

## Layout

| Path | Contents |
|---|---|
| `src/edge_llm/` | common, text, eval, rag, bench, predictor, compress, train and licence code |
| `app/` | Flutter Android test app |
| `tools/` | study and build scripts |
| `results/` | committed results with metadata |
| `data/` | evaluation and training sets (invented), source lists, registries |
| `contracts/`, `docs/` | project rules and reporting rules |

Model weights, run output and `data/private/` are not in git.

## Limits

- This is an early study, not a finished assistant. Do not use it for farming decisions.
- One author wrote the passages and the questions, and the Greeklish was generated by rule. Real questions are probably
  harder.
- Samples are small and the intervals are wide. The margin score's gain in overall ranking quality (AUC) on the test
  questions is +0.023, with a 95% interval that includes zero.
- English questions are weak: the gate refused 4 of 14 answerable ones.
- Phone speeds come from runs too short to show thermal throttling. The other results come from a laptop or desktop.

## Licences

The code is © 2026 George, all rights reserved (see `LICENSE`): no licence to use or copy it is granted.

Models, tokenizers, runtimes and text sources keep their own licences. They are listed in `docs/LICENCE_REGISTER.md`.
**None has been verified by a person yet**, so treat every entry there as a lead, not a fact. Model weights are not
included in this repository.

## Finished

Finished on 26 December 2026. No further work is planned.
Known limits: see [Limits](#limits).
