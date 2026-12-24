# Refusal study: do small models refuse when they should

*Desktop proxy, not a phone measurement. Invented questions and passages unless stated.*

## Summary

**What was tested.** Qwen3-0.6B and Qwen3-1.7B (Q4_K_M) answered 110 answerable and 40 unanswerable invented questions, with
the not-found gate switched off, under the app's prompt ("current") and a softer wording. "Refused" means the exact
not-found sentence. Shares with 95% CI:

| Model | Context given | Prompt | Answerable questions refused (n=110) | Unanswerable questions refused (n=40) |
|---|---|---|---|---|
| qwen3-0.6b | the right passage | current | 72.7% (64 to 81) | not applicable |
| qwen3-0.6b | the right passage | softened | 95.5% (91 to 99) | not applicable |
| qwen3-0.6b | top 4 retrieved | current | 30.0% (23 to 36) | 37.5% (23 to 55) |
| qwen3-0.6b | top 4 retrieved | softened | 52.7% (43 to 62) | 55.0% (43 to 68) |
| qwen3-1.7b | the right passage | current | 10.9% (6 to 17) | not applicable |
| qwen3-1.7b | the right passage | softened | 4.5% (1 to 9) | not applicable |
| qwen3-1.7b | top 4 retrieved | current | 8.2% (2 to 16) | 27.5% (15 to 42) |
| qwen3-1.7b | top 4 retrieved | softened | 1.8% (0 to 6) | 22.5% (9 to 39) |

**Conclusion.** Model size mattered more than prompt wording. Given the right passage, the 0.6B model still refused 72.7% of
answerable questions and the 1.7B model 10.9%. The 1.7B model refused only 27.5% of the unanswerable ones, so it cannot be
relied on to refuse by itself: a retrieval gate is needed (`results/rag/gate_calibration.md`). Softening the prompt made the
0.6B model refuse more, not less.

**Read it with care.** Dev split only, one greedy run. A broader match for refusals gives higher rates, mostly for the 0.6B
model (`refused_broad` in the JSON). The JSON also holds the contrasts and all 1,040 scored answers.

## Caveats

- DESKTOP PROXY, NOT A PHONE MEASUREMENT
- desktop proxy, not a phone measurement; INVENTED corpus; single run, single seed, single device; greedy decoding.
- Dev split only and one author wrote passages and questions: optimistic, not real farmer language. n per cell is small (about 110 answerable and 40 out-of-corpus items, passage-clustered), so intervals are wide.
- The gate is bypassed on purpose: these are model behaviours, not app behaviours. The app's sampler settings (top_p, top_k, seed) are not set by the app; greedy here is our choice, not a measured app match.
- Desktop llama.cpp (llama-cpp-python CUDA wheel, GPU offload) is not llamadart's bundled llama.cpp; GPU float arithmetic can differ from the phone CPU, so token-level outputs may differ even with the same prompt.
- Refusal = the exact not-found sentence (strict); a broad Greek/English marker rate is also reported. Citation validity checks that [n] is the gold passage's position, not that the claim is supported. No LLM judge.
- Out-of-corpus items have no gold passage, so only the top-4 context exists for them; the 'gold' context row is answerable-only. Multiple metrics and cells are compared with unadjusted 95% intervals.
- The softened variant was written and its sha256 recorded before any generation; whether it was committed is in metadata (variant_file_tracked_in_git). Any change to the app prompt is a separate follow-up.

## Metadata

| field | value |
|---|---|
| device | Windows laptop, Intel Core i5-11400H, 24 GB RAM + NVIDIA GeForce RTX 3060 Laptop GPU 6 GB (full GPU offload) |
| soc | Intel64 Family 6 Model 141 Stepping 1, GenuineIntel |
| os | Windows 11 (10.0.26200) |
| ram_gb | 23.77 |
| runtime | llama-cpp-python (llama.cpp CUDA build, wheel cu124), in-process, greedy |
| runtime_version | llama-cpp-python 0.3.37; bundled llama.cpp commit unknown; python 3.12.10 |
| model | unsloth/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q4_K_M.gguf vs unsloth/Qwen3-1.7B-GGUF/Qwen3-1.7B-Q4_K_M.gguf |
| model_revision | qwen3-0.6b@50968a4468ef4233ed78cd7c3de230dd1d61a56b sha256 ac2d97712095; qwen3-1.7b@d7f544eead698dbd1f15126ef60b45a1e1933222 sha256 b139949c5bd7 |
| quant | Q4_K_M (both) |
| ctx | 4096 |
| threads | 4 CPU threads (all layers on GPU) |
| prompt_length | 873-1340 tokens (mean 1124) |
| run_count | 1 greedy run per cell (temperature 0, seed 0), max 160 new tokens, n_boot 2000 |
| generation_outcomes | finish_reason counts over all generations: length=182, stop=857, timeout=1 |
| thinking_mode | off: the qwen3 template pre-fills an empty <think></think> block in the assistant turn (edge_llm.rag.prompt) |
| date | 2026-12-05 |
| git_sha | ce0c666-dirty |
| measurement_kind | desktop_proxy |
| label | desktop proxy, not a phone measurement; INVENTED corpus |
| corpus | data/eval/synthetic_retrieval (64 passages, INVENTED) + data/eval/out_of_corpus (INVENTED) |
| sample | {'dev_answerable_available': {'el': 76, 'el_informal': 76, 'en': 26, 'greeklish': 76}, 'answerable_taken': {'el': 30, 'el_informal': 30, 'en': 20, 'greeklish': 30}, 'ooc_taken': {'el': 10, 'el_informal': 10, 'en': 10, 'greeklish': 10}, 'watch_items': ['synq-003', 'synq-004', 'synq-003-inf', 'synq-004-inf', 'synq-en-002', 'synq-003-gl', 'synq-004-gl']} |
| split | DEV only (seed 0, dev fraction 0.6); test split and ledger untouched |
| variant_file | data\prompts\refusal_variant_softened.txt |
| variant_sha256 | 6691a9fe69e87187aa36d65b4517733c1971d1cda07c713e4934c5b96e088e8b |
| variant_file_tracked_in_git | True |
| variant_file_uncommitted_changes | False |
| prompt_source | edge_llm.rag.prompt (qwen3 template); Dart parity: tests/fixtures/conformance/prompt.json |
| data_snapshot_hash | 2014c32a68d18ad5260319d862db472136f7af875e2adf3f0b1a974fe548cc86 |
| run_dir | runs/refusal_study/full |
| licence_status | unverified |
| source_results_file | refusal_study.json |

## Results

Full results: [`refusal_study.json`](refusal_study.json) (key `results`). Regenerate with
`python tools/refusal_study.py run, then python tools/refusal_study.py report`. It needs model files that are not in git. A rerun overwrites this page, including the summary.
