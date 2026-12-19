# edge-llm

How far can a Greek question-answering assistant (a small LLM plus document retrieval) go when it runs entirely offline
on a phone? This repository holds the measurement tooling (Python), the retrieval components, an Android test app
(Flutter, `app/`) and the results so far.

**Status: early.** Most results are desktop proxies. The phone has only had short functional runs, on an invented
corpus. Nothing here is a finished assistant and none of it should be used for farming decisions.

## First phone results

Samsung SM-S931B (SoC QTI SM8750, 11.7 GB RAM as read by the app, not verified), Android 16, llamadart 0.25.0
(llama.cpp), Q4_K_M weights, 4 threads, ctx 4096, 2026-12-05.

| Model | Decode speed | Model load |
|---|---|---|
| Qwen3-0.6B (revision `50968a4`) | 97.6 tokens/s | 0.8 s |
| Gemma 4 E2B-it (revision `0314792`) | 24.9 tokens/s | 3.9 s |

One run each, no warm-up, a fixed 82-character Greek prompt, at most 48 generated tokens. These are **not** sustained
speeds: thermal throttling would not show in runs this short. The app build does not record a git commit. Source files:
`results/phone/speed_probe_20261205T174707Z.json` and `speed_probe_20261205T175234Z.json`.

In an offline smoke run (every network reading was `none`), Gemma 4 E2B answered all 5 answerable Greek and Greeklish
questions and refused all 3 whose answer was not in the documents. It got both English questions wrong: it refused the
answerable one and answered the unanswerable one. "Answered" does not mean answered correctly; at least one answer was
about the wrong topic because retrieval missed the right passage. These are counts from one run over 64 invented
passages, not an accuracy measure. Details: `results/phone/README.md`.

Larger desktop studies (quantisation levels, embedders, the not-found threshold, refusal behaviour) are in `results/`,
each with its own metadata and caveats.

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
python -m edge_llm.cli smoke     # whole harness on a FAKE model; output in runs/smoke, not a measurement
python -m edge_llm.cli licences  # validate the licence register
```

The `Makefile` wraps the same commands if you have `make`. Running real models needs extra dependencies (see
`pyproject.toml`), weights you download yourself and, for some studies, llama.cpp. Building the phone app is described
in `docs/APP_TEST_BUILD.md`.

## Layout

| Path | Contents |
|---|---|
| `src/edge_llm/` | common, text, eval, rag, bench, predictor, compress, train and licence code |
| `app/` | Flutter Android test app |
| `tools/` | study and build scripts |
| `results/` | committed results with metadata |
| `data/` | evaluation and training sets (invented), source lists, registries |
| `contracts/`, `docs/` | project rules, plans and reporting rules |

Model weights, run output and `data/private/` are not in git.
Some code comments, results and contracts cite plans and working notes that are not part of this repository, and
commit IDs recorded in results do not resolve here: this history starts from a snapshot.

## Licences

The code is © 2026 George, all rights reserved (see `LICENSE`): no licence to use or copy it is granted.

Models, tokenizers, runtimes and text sources keep their own licences. They are listed in `docs/LICENCE_REGISTER.md`.
**None has been verified by a person yet**, so treat every entry there as a lead, not a fact. Model weights are not
included in this repository.
