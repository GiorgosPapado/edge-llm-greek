PYTHON ?= python
CLI = $(PYTHON) -m edge_llm.cli
# make.exe is not required on Windows: every target is a single `python -m ...` line you can paste.

.PHONY: setup lint test test-integration licences fertility bench-desktop smoke sustained predictor export-catalog retrieval-eval eval build-index embedder-study gate-calibration gate-calibration-dev refusal-study

setup:
	$(PYTHON) -m pip install -e ".[dev]"

lint:
	$(PYTHON) -m ruff check .

# No weights, network or phone needed.
test:
	$(PYTHON) -m pytest -q -rs

# Opt-in: needs a real llama.cpp binary and GGUF (see tests/integration).
test-integration:
	$(PYTHON) -m pytest -q -rs -m model tests/integration

# Validates data/registry/licences.yaml (non-zero exit on error) and renders docs/LICENCE_REGISTER.md.
licences:
	$(CLI) licences

# Needs the `hf` extra and network. Usage: make fertility TOKENIZER=<hf repo> REVISION=<commit sha>
fertility:
	$(CLI) fertility --tokenizer "$(TOKENIZER)" --revision "$(REVISION)"

# Desktop PROXY run with llama-bench. Usage: make bench-desktop MODEL=models/x.gguf LLAMA_BENCH=path RELEASE=<tag>
bench-desktop:
	$(CLI) bench-desktop --backend llamacpp --model "$(MODEL)" --llama-bench "$(LLAMA_BENCH)" --release "$(RELEASE)"

# Whole harness on the FAKE backend (no model). Output goes to runs/smoke, never to results/.
smoke:
	$(CLI) smoke

# Sustained 10-min run. FAKE backend only for now (simulated clock, labelled stub, writes to runs/sustained).
sustained:
	$(CLI) sustained --backend fake

# Fit + select from a measurements JSON with full metadata. Usage: make predictor MEASUREMENTS=path.json
predictor:
	$(CLI) predictor --measurements "$(MEASUREMENTS)"

# Export the app catalog JSON. Usage: make export-catalog MEASUREMENTS=path.json
export-catalog:
	$(CLI) export-catalog --measurements "$(MEASUREMENTS)"

# Placeholders: exit non-zero with 'not implemented'; they produce no result.
retrieval-eval:
	$(CLI) retrieval-eval

eval:
	$(CLI) eval

# Corpus dir -> retrieval bundle. Needs the `embed` extra and a local model in models/embed/<EMBEDDER>.
# Usage: make build-index CORPUS=dir OUT=dir [EMBEDDER=multilingual-e5-small]
EMBEDDER ?= multilingual-e5-small
build-index:
	$(CLI) build-index --corpus "$(CORPUS)" --out "$(OUT)" --embedder "$(EMBEDDER)"

# Synthetic-corpus embedder study (desktop proxy); slow, needs the `embed` extra and models in models/embed/.
embedder-study:
	$(CLI) embedder-study

# Not-found gate score study on the INVENTED corpus (desktop proxy). Test split is ledger-guarded (runs/test_ledger.jsonl is local and gitignored; line hash in results/rag/gate_calibration_ledger.txt).
gate-calibration:
	$(CLI) gate-calibration

# Same study without touching the test split; writes only under runs/gate_calibration/.
gate-calibration-dev:
	$(CLI) gate-calibration --dev-only

# P3 refusal study (desktop proxy). Needs the `llm` extra and models/llm/*.gguf; resumable. Then: python tools/refusal_study.py report
refusal-study:
	$(PYTHON) tools/refusal_study.py run
