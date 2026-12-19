# Report (desktop proxy, not a phone measurement)

## Caveats

- DESKTOP PROXY, NOT A PHONE MEASUREMENT
- The held-out set is ONE Wikipedia shard (no agri held-out set exists). Absolute perplexity may be inflated because Qwen3 probably saw Wikipedia in pretraining (probable, unmeasured); the same-distribution overlap between held-out and imatrix calibration text matters for imatrix rows: imat-greek rows (marked [imatrix*]) were calibrated on Greek Wikipedia, the same distribution as the held-out shard, so their gain is an upper bound and is not evidence of domain gain; do not quote imatrix gains as quality.
- Scope: 34 windows of one 20k-character slice, perplexity-level agreement only, no per-token check; it says nothing directly about the quantised paths. The 1% threshold is conventional. The gate scores about 8.7k tokens (PPL stderr about 2%), so it cannot detect small real errors: it checks implementation agreement only. Not a quality result.

## Metadata

| field | value |
|---|---|
| device | <host>; computed on GPU NVIDIA GeForce RTX 3060 (-ngl 99) and CPU (-ngl 0): both were run |
| soc | AMD64 Family 25 Model 97 Stepping 2, AuthenticAMD |
| os | Windows 11 (10.0.26300) |
| ram_gb | 63.12 |
| runtime | llama.cpp llama-perplexity (CUDA build b13024-cuda binary; GPU NVIDIA GeForce RTX 3060 (-ngl 99) and CPU (-ngl 0): both were run) |
| runtime_version | b13024 commit 2ed8d0971bdc7b488dd58d21fd6ce1a0dc2b5737; python 3.12.9 |
| model | Qwen/Qwen3-0.6B |
| model_revision | c1899de289a04d12100db370d81485cdf75e47ca |
| quant | BF16 (reference) vs transformers fp32/bf16 |
| ctx | 512 |
| threads | 16 |
| prompt_length | 20142-character slice, 17500 tokens, 34 chunks |
| run_count | 1 |
| date | 2026-12-13 |
| git_sha | bd96957 |
| measurement_kind | desktop_proxy |
| llamacpp_commit | 2ed8d0971bdc7b488dd58d21fd6ce1a0dc2b5737 |
| llamacpp_tag | b13024 |
| base_revision | c1899de289a04d12100db370d81485cdf75e47ca |
| split_id | src-elwiki-20231101 |
| split_manifest | greek_wikipedia_splits.manifest.json |
| split_manifest_sha256 | 766afcb0b6af95de1ec30e9de48bac89b4d6ee9467825cdf9baa6af6a805ca1e |
| heldout_file | heldout_wikipedia_shard2.txt |
| heldout_sha256 | b5a28c3304f958ea10da6a63553136f389fe570c03aeaa60e208560cb08dcefb |
| manifest_revision_verified | True |
| licence_status | unverified |
| source_results_file | bf16_sanity_qwen3-0.6b.json |

## Tables


## Results

```json
{
  "slice": {
    "chars": 20142,
    "source": "heldout_wikipedia_shard2.txt",
    "tokens_total": 17500,
    "chunks": 34,
    "scored_chars": 10006,
    "ctx": 512,
    "tokenization_identical_llama_vs_hf": true
  },
  "alignment": "same ~20k-character slice (whole lines from the start of the held-out file); tokens: identical ids from tokenizer.json and llama-tokenize (checked), no BOS on either side (Qwen3 adds none); consecutive non-overlapping 512-token windows, each evaluated alone; the second half of each window is scored: logits at window positions 256..510 predict tokens 257..511 (255 targets), llama-perplexity's rule; transformers: fp32 and bf16 weights on the GPU, log-softmax in fp32, same number of windows as llama.cpp.",
  "llama_perplexity_bf16_gguf": {
    "cuda_ngl": {
      "ppl": 4.3539,
      "ppl_stderr": 0.08019,
      "scored_tokens": 8670,
      "chunks": 34,
      "ngl": 99
    },
    "cpu_ngl0": {
      "ppl": 4.3552,
      "ppl_stderr": 0.08023,
      "scored_tokens": 8670,
      "chunks": 34,
      "ngl": 0
    }
  },
  "rope_freq_base_from_gguf": {
    "qwen3-0.6b-BF16.gguf": 1000000.0,
    "qwen3-0.6b-Q8_0.gguf": 1000000.0,
    "qwen3-0.6b-Q6_K.gguf": 1000000.0,
    "qwen3-0.6b-Q5_K_M.gguf": 1000000.0,
    "qwen3-0.6b-Q4_K_M.gguf": 1000000.0,
    "qwen3-0.6b-Q4_K_M-imat-greek.gguf": 1000000.0,
    "qwen3-0.6b-Q3_K_M.gguf": 1000000.0,
    "qwen3-0.6b-Q3_K_M-imat-greek.gguf": 1000000.0,
    "qwen3-0.6b-Q2_K.gguf": 1000000.0,
    "qwen3-0.6b-Q2_K-imat-greek.gguf": 1000000.0
  },
  "rope_theta_hf_config": 1000000,
  "transformers": {
    "fp32": {
      "ppl": 4.354612417523125,
      "scored_tokens": 8670,
      "chunks": 34,
      "device": "cuda",
      "dtype": "fp32"
    },
    "bf16": {
      "ppl": 4.358930412048845,
      "scored_tokens": 8670,
      "chunks": 34,
      "device": "cuda",
      "dtype": "bf16"
    }
  },
  "relative_difference": {
    "llama_cuda_vs_hf_fp32": -0.000163600673221298,
    "llama_cuda_vs_hf_bf16": -0.001154047340361175,
    "llama_cpu_vs_hf_fp32": 0.00013493335813552498,
    "llama_cpu_vs_hf_bf16": -0.000855809039422506,
    "llama_cuda_vs_llama_cpu": -0.0002984937545921218
  },
  "verdict_vs_hf_fp32": "AGREE within 1%: |relative difference| = 0.0164%",
  "verdict_vs_hf_bf16": "AGREE within 1%: |relative difference| = 0.1154%"
}
```
