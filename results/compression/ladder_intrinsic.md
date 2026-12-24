# Quantisation ladder: perplexity on Greek text

*Desktop proxy, not a phone measurement. Invented questions and passages unless stated.*

## Summary

**What was tested.** Qwen3-0.6B and Qwen3-1.7B in ten versions each, from BF16 down to 2 bits, scored on 109,395 tokens of
held-out Greek Wikipedia. Lower perplexity is better. Plain quantisations only (all rows are under Tables):

| Version | 0.6B size, MB | 0.6B perplexity | 1.7B size, MB | 1.7B perplexity |
|---|---|---|---|---|
| BF16 (reference) | 1509 | 4.387 | 4070 | 3.206 |
| Q8_0 | 805 | 4.392 | 2165 | 3.205 |
| Q6_K | 623 | 4.434 | 1673 | 3.201 |
| Q5_K_M | 551 | 4.496 | 1472 | 3.249 |
| Q4_K_M | 484 | 4.843 | 1282 | 3.357 |
| Q3_K_M | 414 | 6.247 | 1073 | 4.416 |
| Q2_K | 347 | 23.742 | 880 | 19.944 |

**Conclusion.** Q8_0 matches BF16 at about half the size. Q4_K_M costs 10% perplexity on the 0.6B model and 5% on the 1.7B
model for about a third of the size. Below 4 bits quality falls fast, and Q2_K is unusable.

**Read it with care.** Perplexity is not answer quality (`results/compression/task_eval_dev.md`). Rows marked imatrix were
calibrated on the same kind of text, so their gain is an upper bound.

## Caveats

- DESKTOP PROXY, NOT A PHONE MEASUREMENT
- The held-out set is ONE Wikipedia shard (no agri held-out set exists). Absolute perplexity may be inflated because Qwen3 probably saw Wikipedia in pretraining (probable, unmeasured); the same-distribution overlap between held-out and imatrix calibration text matters for imatrix rows: imat-greek rows (marked [imatrix*]) were calibrated on Greek Wikipedia, the same distribution as the held-out shard, so their gain is an upper bound and is not evidence of domain gain; do not quote imatrix gains as quality.
- Perplexity and KLD are comparable only within one model (tokenizers differ); bits-per-char is the cross-model number.
- Scored tokens are real llama-perplexity counts: the second half of each non-overlapping 512-token window (255 targets per chunk), not the 2.5 chars/token proxy of the corpus manifest.
- KLD is against the BF16 GGUF logits of the same model on a capped number of tokens; BF16 itself is the reference (KLD 0 by definition).
- Single run per artefact. The +/- values are an iid-token standard error from llama-perplexity, not a confidence interval and not paired; for deltas rely on the KLD columns (a Q8_0 vs BF16 perplexity difference of +0.1% is inside noise).
- KLD tail columns (p99, p999, max) rest on very few tokens of one leading slice (p99 about 200 tokens, p999 about 20, max 1) and are noise; quote only kld_mean, top-p agreement and PPL deltas.
- PPL differences between Q8_0/Q6_K and BF16 that are below the stderr (including slightly negative ones) are noise and must not be read as 'quantised is better'.
- The RAM columns are estimates (weights + KV cache + a fixed 0.5 GB), not measurements.
- qwen3-0.6b - PPL: first 429 windows (109,395 scored tokens, the leading slice of the held-out file, not a random sample); KLD/top-p/p99: first 79 windows (20,145 tokens). ppl_on_kld_tokens differs from the table PPL because it is the perplexity on the KLD windows only (fewer, different tokens); compare it only with ppl_base_on_kld_tokens (BF16 on the same windows).
- qwen3-1.7b - PPL: first 429 windows (109,395 scored tokens, the leading slice of the held-out file, not a random sample); KLD/top-p/p99: first 79 windows (20,145 tokens). ppl_on_kld_tokens differs from the table PPL because it is the perplexity on the KLD windows only (fewer, different tokens); compare it only with ppl_base_on_kld_tokens (BF16 on the same windows).

## Metadata

| field | value |
|---|---|
| device | <host>; computed on GPU NVIDIA GeForce RTX 3060 (-ngl 99) |
| soc | AMD64 Family 25 Model 97 Stepping 2, AuthenticAMD |
| os | Windows 11 (10.0.26300) |
| ram_gb | 63.12 |
| runtime | llama.cpp llama-perplexity (CUDA build b13024-cuda binary; GPU NVIDIA GeForce RTX 3060 (-ngl 99)) |
| runtime_version | b13024 commit 2ed8d0971bdc7b488dd58d21fd6ce1a0dc2b5737; python 3.12.9 |
| model | qwen3-0.6b, qwen3-1.7b |
| model_revision | mixed: see results.models |
| quant | BF16, Q8_0, Q6_K, Q5_K_M, Q4_K_M, Q4_K_M+imat-greek, Q3_K_M, Q3_K_M+imat-greek, Q2_K, Q2_K+imat-greek |
| ctx | 512 |
| threads | 16 |
| prompt_length | held-out text 219821 tokens (heldout_wikipedia_shard2.txt); 109395 scored; KLD on 20145 scored |
| run_count | 1 |
| date | 2026-12-12 |
| git_sha | ede032b |
| measurement_kind | desktop_proxy |
| llamacpp_commit | 2ed8d0971bdc7b488dd58d21fd6ce1a0dc2b5737 |
| llamacpp_tag | b13024 |
| base_revision | mixed: see results.models |
| split_id | src-elwiki-20231101 |
| split_manifest | greek_wikipedia_splits.manifest.json |
| split_manifest_sha256 | 766afcb0b6af95de1ec30e9de48bac89b4d6ee9467825cdf9baa6af6a805ca1e |
| heldout_file | heldout_wikipedia_shard2.txt |
| heldout_sha256 | b5a28c3304f958ea10da6a63553136f389fe570c03aeaa60e208560cb08dcefb |
| manifest_revision_verified | True |
| licence_status | unverified |
| provenance_per_model | {'qwen3-0.6b': {'tool_version': 2, 'git_sha': 'ede032b', 'perplexity_sha256': 'e9686ef6e617b4898e075cdc3f55499b14aa7953890725e51b9375e7d463eb15', 'compute_device': 'NVIDIA GeForce RTX 3060'}, 'qwen3-1.7b': {'tool_version': 2, 'git_sha': 'ede032b', 'perplexity_sha256': 'e9686ef6e617b4898e075cdc3f55499b14aa7953890725e51b9375e7d463eb15', 'compute_device': 'NVIDIA GeForce RTX 3060'}} |
| source_results_file | ladder_intrinsic.json |

## Tables

## qwen3-0.6b

Artefacts evaluated: qwen3-0.6b-BF16.gguf, qwen3-0.6b-Q8_0.gguf, qwen3-0.6b-Q6_K.gguf, qwen3-0.6b-Q5_K_M.gguf, qwen3-0.6b-Q4_K_M.gguf, qwen3-0.6b-Q4_K_M-imat-greek.gguf, qwen3-0.6b-Q3_K_M.gguf, qwen3-0.6b-Q3_K_M-imat-greek.gguf, qwen3-0.6b-Q2_K.gguf, qwen3-0.6b-Q2_K-imat-greek.gguf. Not evaluated (not in the manifest at run time): none of the planned ladder rungs known to the registry

| artefact | size MB | PPL (leading windows, see ppl_chunks) | bits/char | KLD mean | KLD p99 | same top-p % | RAM est GB ctx2k | ctx4k |
|---|---|---|---|---|---|---|---|---|
| qwen3-0.6b-BF16.gguf | 1509 | 4.3873 +/- 0.0238 | 1.8451 | reference | - | - | 2.24 | 2.48 |
| qwen3-0.6b-Q8_0.gguf | 805 | 4.3916 +/- 0.0238 | 1.8463 | 0.0030 | 0.0290 | 97.20 | 1.54 | 1.77 |
| qwen3-0.6b-Q6_K.gguf | 623 | 4.4336 +/- 0.0242 | 1.8582 | 0.0156 | 0.1563 | 93.35 | 1.36 | 1.59 |
| qwen3-0.6b-Q5_K_M.gguf | 551 | 4.4955 +/- 0.0245 | 1.8755 | 0.0367 | 0.3616 | 90.34 | 1.29 | 1.52 |
| qwen3-0.6b-Q4_K_M.gguf | 484 | 4.8433 +/- 0.0270 | 1.9684 | 0.1237 | 1.1679 | 82.35 | 1.22 | 1.45 |
| qwen3-0.6b-Q4_K_M-imat-greek.gguf [imatrix*] | 484 | 4.6963 +/- 0.0257 | 1.9300 | 0.0953 | 1.0014 | 84.69 | 1.22 | 1.45 |
| qwen3-0.6b-Q3_K_M.gguf | 414 | 6.2473 +/- 0.0361 | 2.2861 | 0.4199 | 3.1574 | 66.76 | 1.15 | 1.38 |
| qwen3-0.6b-Q3_K_M-imat-greek.gguf [imatrix*] | 414 | 5.6360 +/- 0.0313 | 2.1576 | 0.3023 | 2.6025 | 72.61 | 1.15 | 1.38 |
| qwen3-0.6b-Q2_K.gguf | 347 | 23.7416 +/- 0.1573 | 3.9519 | 1.7671 | 6.3352 | 30.76 | 1.08 | 1.32 |
| qwen3-0.6b-Q2_K-imat-greek.gguf [imatrix*] | 347 | 11.2434 +/- 0.0659 | 3.0193 | 1.0291 | 4.5790 | 46.92 | 1.08 | 1.32 |

[imatrix*] calibrated on the same distribution as the held-out text: an upper bound, not evidence of domain gain.

## qwen3-1.7b

Artefacts evaluated: qwen3-1.7b-BF16.gguf, qwen3-1.7b-Q8_0.gguf, qwen3-1.7b-Q6_K.gguf, qwen3-1.7b-Q5_K_M.gguf, qwen3-1.7b-Q4_K_M.gguf, qwen3-1.7b-Q4_K_M-imat-greek.gguf, qwen3-1.7b-Q3_K_M.gguf, qwen3-1.7b-Q3_K_M-imat-greek.gguf, qwen3-1.7b-Q2_K.gguf, qwen3-1.7b-Q2_K-imat-greek.gguf. Not evaluated (not in the manifest at run time): none of the planned ladder rungs known to the registry

| artefact | size MB | PPL (leading windows, see ppl_chunks) | bits/char | KLD mean | KLD p99 | same top-p % | RAM est GB ctx2k | ctx4k |
|---|---|---|---|---|---|---|---|---|
| qwen3-1.7b-BF16.gguf | 4070 | 3.2061 +/- 0.0191 | 1.4537 | reference | - | - | 4.80 | 5.04 |
| qwen3-1.7b-Q8_0.gguf | 2165 | 3.2053 +/- 0.0191 | 1.4534 | 0.0030 | 0.0376 | 98.11 | 2.90 | 3.13 |
| qwen3-1.7b-Q6_K.gguf | 1673 | 3.2010 +/- 0.0189 | 1.4517 | 0.0115 | 0.1480 | 96.07 | 2.41 | 2.64 |
| qwen3-1.7b-Q5_K_M.gguf | 1472 | 3.2489 +/- 0.0194 | 1.4702 | 0.0299 | 0.3620 | 93.68 | 2.21 | 2.44 |
| qwen3-1.7b-Q4_K_M.gguf | 1282 | 3.3570 +/- 0.0201 | 1.5111 | 0.0910 | 1.0777 | 88.82 | 2.02 | 2.25 |
| qwen3-1.7b-Q4_K_M-imat-greek.gguf [imatrix*] | 1282 | 3.3005 +/- 0.0198 | 1.4899 | 0.0585 | 0.7357 | 91.22 | 2.02 | 2.25 |
| qwen3-1.7b-Q3_K_M.gguf | 1073 | 4.4161 +/- 0.0284 | 1.8532 | 0.4612 | 4.8815 | 74.23 | 1.81 | 2.04 |
| qwen3-1.7b-Q3_K_M-imat-greek.gguf [imatrix*] | 1073 | 3.5816 +/- 0.0215 | 1.5919 | 0.2051 | 2.5575 | 83.24 | 1.81 | 2.04 |
| qwen3-1.7b-Q2_K.gguf | 880 | 19.9443 +/- 0.2002 | 3.7344 | 2.0039 | 11.2089 | 44.69 | 1.61 | 1.85 |
| qwen3-1.7b-Q2_K-imat-greek.gguf [imatrix*] | 880 | 5.0025 +/- 0.0300 | 2.0088 | 0.6554 | 5.3765 | 67.16 | 1.61 | 1.85 |

[imatrix*] calibrated on the same distribution as the held-out text: an upper bound, not evidence of domain gain.

## Results

Full results: [`ladder_intrinsic.json`](ladder_intrinsic.json) (key `results`). Regenerate with
`python tools/ladder_eval.py --intrinsic (options: --help)`. It needs model files that are not in git. A rerun overwrites this page, including the summary.
