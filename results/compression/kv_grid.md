# KV-cache precision: f16, q8_0 and q4_0

*Desktop proxy, not a phone measurement. Invented questions and passages unless stated.*

## Summary

**What was tested.** Four model files (Qwen3-0.6B and 1.7B, each as Q8_0 and Q4_K_M) with the KV cache at three precisions:
perplexity on Greek text at 512, 2048 and 4096 tokens of context, and 100 invented dev questions at 4096.

| KV cache | Cache size at 4096 tokens | Perplexity change, 0.6B | Perplexity change, 1.7B |
|---|---|---|---|
| f16 (reference) | 448 MiB | 0 | 0 |
| q8_0 | 238 MiB | +0.01% to +0.19% | -0.03% to +0.16% |
| q4_0 | 126 MiB | +159% to +173% | +46% to +53% |

**Conclusion.** An 8-bit cache saves 47% of the cache memory with a perplexity change inside the noise. A 4-bit cache breaks
both models on perplexity, and the 0.6B model also fails the answer-quality floor with it.

**Read it with care.** In the task runs the 8-bit cache did move some rates (false refusals +0.057, CI 0.011 to 0.102, for
1.7B Q8_0), so "no change in perplexity" is not "no change in answers". Whether the phone runtime offers these cache types is
not established. The model revisions in the metadata are in sorted order, not in the order of the model names.

## Caveats

- DESKTOP PROXY, NOT A PHONE MEASUREMENT
- Every row is desktop only: llamadart KV-type support unknown. The KV types are llama.cpp's; whether the app's runtime offers them is not established, so no row is evidence about the phone.
- Flash attention is ON for every row (a quantised V cache is invalid without it); the f16 baseline also runs with it, so these f16 numbers need not equal the flash-off perplexity of the ladder tables.
- K and V use the same cache type in every row; mixed K/V types are not explored.
- KV buffer sizes are parsed from the llama.cpp load log (a desktop measurement). llama-perplexity allocates n_seq x ctx cells (4 sequences at ctx 512, batch 2048), the task server one sequence of 4096 cells, so compare buffers per cell or within one tool; the estimate column uses the same cell count as the log.
- Perplexity covers the leading slice of ONE Wikipedia shard; windows are sized to cover about the same text at every ctx, so longer ctx rows have fewer windows and a larger stderr. PPL deltas smaller than the stderr are noise.
- Task rows: dev split of the INVENTED set only, greedy decoding, key-fact coverage is lexical presence, not correctness; dev numbers are optimistic. Single run per cell; the intervals are paired clustered bootstraps against the f16 row, point estimates are otherwise not significance claims.

## Metadata

| field | value |
|---|---|
| device | <host>; computed on GPU NVIDIA GeForce RTX 3060 (CUDA0, -ngl 99) |
| soc | AMD64 Family 25 Model 97 Stepping 2, AuthenticAMD |
| os | Windows 11 (10.0.26300) |
| ram_gb | 63.12 |
| runtime | llama.cpp llama-perplexity + llama-server (desktop build; GPU NVIDIA GeForce RTX 3060 (CUDA0, -ngl 99)) |
| runtime_version | b13024 commit 2ed8d0971bdc7b488dd58d21fd6ce1a0dc2b5737; python 3.12.9 |
| model | Qwen/Qwen3-0.6B, Qwen/Qwen3-1.7B |
| model_revision | 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e, c1899de289a04d12100db370d81485cdf75e47ca |
| quant | Q8_0, Q4_K_M+imat-greek; KV f16, q8_0, q4_0 |
| ctx | 512, 2048, 4096 (perplexity); 4096 (task eval) |
| threads | 16 |
| prompt_length | held-out slice ~76800 tokens per ctx; task eval dev jobs |
| run_count | 1 |
| date | 2026-12-14 |
| git_sha | bca8ce9 |
| measurement_kind | desktop_proxy |
| heldout_sha256 | b5a28c3304f958ea10da6a63553136f389fe570c03aeaa60e208560cb08dcefb |
| flash_attn | on for every row |
| kv_types_note | desktop only: llamadart KV-type support unknown |
| licence_status | unverified |
| source_results_file | kv_grid.json |

## Tables

## Perplexity

| model | artefact | KV | ctx | PPL +/- stderr | delta vs f16 | scored tokens | KV buffer MiB (log) | cells | KV est MiB (same cells) | RAM est GB (ctx) | flash-attn |
|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen3-0.6b | qwen3-0.6b-Q8_0.gguf | f16 | 512 | 4.3444 +/- 0.0391 | +0.00% | 38250 | 224.00 | 512 | 56.00 | 1.36 | on |
| qwen3-0.6b | qwen3-0.6b-Q8_0.gguf | f16 | 2048 | 3.9400 +/- 0.0350 | +0.00% | 37851 | 224.00 | 2048 | 224.00 | 1.54 | on |
| qwen3-0.6b | qwen3-0.6b-Q8_0.gguf | f16 | 4096 | 3.8923 +/- 0.0352 | +0.00% | 36846 | 448.00 | 4096 | 448.00 | 1.77 | on |
| qwen3-0.6b | qwen3-0.6b-Q8_0.gguf | q8_0 | 512 | 4.3493 +/- 0.0391 | +0.11% | 38250 | 119.00 | 512 | 29.75 | 1.34 | on |
| qwen3-0.6b | qwen3-0.6b-Q8_0.gguf | q8_0 | 2048 | 3.9403 +/- 0.0350 | +0.01% | 37851 | 119.00 | 2048 | 119.00 | 1.43 | on |
| qwen3-0.6b | qwen3-0.6b-Q8_0.gguf | q8_0 | 4096 | 3.8998 +/- 0.0353 | +0.19% | 36846 | 238.00 | 4096 | 238.00 | 1.55 | on |
| qwen3-0.6b | qwen3-0.6b-Q8_0.gguf | q4_0 | 512 | 11.8721 +/- 0.1078 | +173.27% | 38250 | 63.00 | 512 | 15.75 | 1.32 | on |
| qwen3-0.6b | qwen3-0.6b-Q8_0.gguf | q4_0 | 2048 | 10.4173 +/- 0.0905 | +164.40% | 37851 | 63.00 | 2048 | 63.00 | 1.37 | on |
| qwen3-0.6b | qwen3-0.6b-Q8_0.gguf | q4_0 | 4096 | 10.3771 +/- 0.0913 | +166.61% | 36846 | 126.00 | 4096 | 126.00 | 1.44 | on |
| qwen3-0.6b | qwen3-0.6b-Q4_K_M-imat-greek.gguf | f16 | 512 | 4.6373 +/- 0.0422 | +0.00% | 38250 | 224.00 | 512 | 56.00 | 1.04 | on |
| qwen3-0.6b | qwen3-0.6b-Q4_K_M-imat-greek.gguf | f16 | 2048 | 4.1954 +/- 0.0379 | +0.00% | 37851 | 224.00 | 2048 | 224.00 | 1.22 | on |
| qwen3-0.6b | qwen3-0.6b-Q4_K_M-imat-greek.gguf | f16 | 4096 | 4.1412 +/- 0.0381 | +0.00% | 36846 | 448.00 | 4096 | 448.00 | 1.45 | on |
| qwen3-0.6b | qwen3-0.6b-Q4_K_M-imat-greek.gguf | q8_0 | 512 | 4.6394 +/- 0.0421 | +0.05% | 38250 | 119.00 | 512 | 29.75 | 1.01 | on |
| qwen3-0.6b | qwen3-0.6b-Q4_K_M-imat-greek.gguf | q8_0 | 2048 | 4.1999 +/- 0.0379 | +0.11% | 37851 | 119.00 | 2048 | 119.00 | 1.11 | on |
| qwen3-0.6b | qwen3-0.6b-Q4_K_M-imat-greek.gguf | q8_0 | 4096 | 4.1469 +/- 0.0382 | +0.14% | 36846 | 238.00 | 4096 | 238.00 | 1.23 | on |
| qwen3-0.6b | qwen3-0.6b-Q4_K_M-imat-greek.gguf | q4_0 | 512 | 12.2764 +/- 0.1081 | +164.73% | 38250 | 63.00 | 512 | 15.75 | 1.00 | on |
| qwen3-0.6b | qwen3-0.6b-Q4_K_M-imat-greek.gguf | q4_0 | 2048 | 10.9797 +/- 0.0960 | +161.71% | 37851 | 63.00 | 2048 | 63.00 | 1.05 | on |
| qwen3-0.6b | qwen3-0.6b-Q4_K_M-imat-greek.gguf | q4_0 | 4096 | 10.7112 +/- 0.0947 | +158.65% | 36846 | 126.00 | 4096 | 126.00 | 1.12 | on |
| qwen3-1.7b | qwen3-1.7b-Q8_0.gguf | f16 | 512 | 3.1903 +/- 0.0317 | +0.00% | 38250 | 224.00 | 512 | 56.00 | 2.72 | on |
| qwen3-1.7b | qwen3-1.7b-Q8_0.gguf | f16 | 2048 | 2.9881 +/- 0.0296 | +0.00% | 37851 | 224.00 | 2048 | 224.00 | 2.90 | on |
| qwen3-1.7b | qwen3-1.7b-Q8_0.gguf | f16 | 4096 | 2.9879 +/- 0.0304 | +0.00% | 36846 | 448.00 | 4096 | 448.00 | 3.13 | on |
| qwen3-1.7b | qwen3-1.7b-Q8_0.gguf | q8_0 | 512 | 3.1917 +/- 0.0318 | +0.04% | 38250 | 119.00 | 512 | 29.75 | 2.70 | on |
| qwen3-1.7b | qwen3-1.7b-Q8_0.gguf | q8_0 | 2048 | 2.9873 +/- 0.0296 | -0.03% | 37851 | 119.00 | 2048 | 119.00 | 2.79 | on |
| qwen3-1.7b | qwen3-1.7b-Q8_0.gguf | q8_0 | 4096 | 2.9926 +/- 0.0305 | +0.16% | 36846 | 238.00 | 4096 | 238.00 | 2.92 | on |
| qwen3-1.7b | qwen3-1.7b-Q8_0.gguf | q4_0 | 512 | 4.8930 +/- 0.0530 | +53.37% | 38250 | 63.00 | 512 | 15.75 | 2.68 | on |
| qwen3-1.7b | qwen3-1.7b-Q8_0.gguf | q4_0 | 2048 | 4.3543 +/- 0.0449 | +45.72% | 37851 | 63.00 | 2048 | 63.00 | 2.73 | on |
| qwen3-1.7b | qwen3-1.7b-Q8_0.gguf | q4_0 | 4096 | 4.3744 +/- 0.0457 | +46.40% | 36846 | 126.00 | 4096 | 126.00 | 2.80 | on |
| qwen3-1.7b | qwen3-1.7b-Q4_K_M-imat-greek.gguf | f16 | 512 | 3.2835 +/- 0.0331 | +0.00% | 38250 | 224.00 | 512 | 56.00 | 1.84 | on |
| qwen3-1.7b | qwen3-1.7b-Q4_K_M-imat-greek.gguf | f16 | 2048 | 3.0801 +/- 0.0310 | +0.00% | 37851 | 224.00 | 2048 | 224.00 | 2.02 | on |
| qwen3-1.7b | qwen3-1.7b-Q4_K_M-imat-greek.gguf | f16 | 4096 | 3.0871 +/- 0.0319 | +0.00% | 36846 | 448.00 | 4096 | 448.00 | 2.25 | on |
| qwen3-1.7b | qwen3-1.7b-Q4_K_M-imat-greek.gguf | q8_0 | 512 | 3.2861 +/- 0.0331 | +0.08% | 38250 | 119.00 | 512 | 29.75 | 1.81 | on |
| qwen3-1.7b | qwen3-1.7b-Q4_K_M-imat-greek.gguf | q8_0 | 2048 | 3.0797 +/- 0.0310 | -0.01% | 37851 | 119.00 | 2048 | 119.00 | 1.91 | on |
| qwen3-1.7b | qwen3-1.7b-Q4_K_M-imat-greek.gguf | q8_0 | 4096 | 3.0903 +/- 0.0319 | +0.10% | 36846 | 238.00 | 4096 | 238.00 | 2.03 | on |
| qwen3-1.7b | qwen3-1.7b-Q4_K_M-imat-greek.gguf | q4_0 | 512 | 5.0268 +/- 0.0527 | +53.09% | 38250 | 63.00 | 512 | 15.75 | 1.80 | on |
| qwen3-1.7b | qwen3-1.7b-Q4_K_M-imat-greek.gguf | q4_0 | 2048 | 4.4963 +/- 0.0459 | +45.98% | 37851 | 63.00 | 2048 | 63.00 | 1.85 | on |
| qwen3-1.7b | qwen3-1.7b-Q4_K_M-imat-greek.gguf | q4_0 | 4096 | 4.5266 +/- 0.0469 | +46.63% | 36846 | 126.00 | 4096 | 126.00 | 1.92 | on |

## Task eval (dev, ctx 4096)

| model | artefact | KV | n jobs | false refusal | key-fact coverage | Greek ratio | floor | d false-refusal vs f16 [CI] | d key-fact vs f16 [CI] | KV buffer MiB (log) | flash-attn |
|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen3-0.6b | qwen3-0.6b-Q8_0.gguf | f16 | 100 | 0.773 | 0.080 | 0.982 | pass | reference | reference | 448.00 | on |
| qwen3-0.6b | qwen3-0.6b-Q8_0.gguf | q8_0 | 100 | 0.727 | 0.159 | 0.989 | pass | -0.045 [-0.091, +0.000] | +0.080 [+0.034, +0.125] | 238.00 | on |
| qwen3-0.6b | qwen3-0.6b-Q8_0.gguf | q4_0 | 100 | 0.000 | 0.000 | 0.544 | FAIL | -0.773 [-0.841, -0.705] | -0.080 [-0.108, -0.045] | 126.00 | on |
| qwen3-0.6b | qwen3-0.6b-Q4_K_M-imat-greek.gguf | f16 | 100 | 0.534 | 0.182 | 1.000 | pass | reference | reference | 448.00 | on |
| qwen3-0.6b | qwen3-0.6b-Q4_K_M-imat-greek.gguf | q8_0 | 100 | 0.614 | 0.171 | 1.000 | pass | +0.080 [+0.034, +0.125] | -0.011 [-0.034, +0.000] | 238.00 | on |
| qwen3-0.6b | qwen3-0.6b-Q4_K_M-imat-greek.gguf | q4_0 | 100 | 0.011 | 0.000 | 0.593 | FAIL | -0.523 [-0.580, -0.443] | -0.182 [-0.227, -0.131] | 126.00 | on |
| qwen3-1.7b | qwen3-1.7b-Q8_0.gguf | f16 | 100 | 0.182 | 0.528 | 0.999 | pass | reference | reference | 448.00 | on |
| qwen3-1.7b | qwen3-1.7b-Q8_0.gguf | q8_0 | 100 | 0.239 | 0.494 | 0.999 | pass | +0.057 [+0.011, +0.102] | -0.034 [-0.080, +0.011] | 238.00 | on |
| qwen3-1.7b | qwen3-1.7b-Q8_0.gguf | q4_0 | 100 | 0.034 | 0.551 | 0.992 | pass | -0.148 [-0.250, -0.057] | +0.023 [-0.142, +0.193] | 126.00 | on |
| qwen3-1.7b | qwen3-1.7b-Q4_K_M-imat-greek.gguf | f16 | 100 | 0.171 | 0.506 | 1.000 | pass | reference | reference | 448.00 | on |
| qwen3-1.7b | qwen3-1.7b-Q4_K_M-imat-greek.gguf | q8_0 | 100 | 0.171 | 0.483 | 1.000 | pass | +0.000 [-0.045, +0.045] | -0.023 [-0.074, +0.028] | 238.00 | on |
| qwen3-1.7b | qwen3-1.7b-Q4_K_M-imat-greek.gguf | q4_0 | 100 | 0.125 | 0.489 | 0.985 | pass | -0.045 [-0.103, +0.023] | -0.017 [-0.142, +0.102] | 126.00 | on |

## Results

Full results: [`kv_grid.json`](kv_grid.json) (key `results`). Regenerate with
`python tools/kv_grid.py run, then python tools/kv_grid.py report`. It needs model files that are not in git. A rerun overwrites this page, including the summary.
