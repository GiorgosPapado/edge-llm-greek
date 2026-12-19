# Report (desktop proxy, not a phone measurement)

## Caveats

- DESKTOP PROXY, NOT A PHONE MEASUREMENT
- Every row is desktop only: llamadart KV-type support unknown (Q5 of the parent plan). The KV types are llama.cpp's; whether the app's runtime offers them is not established, so no row is evidence about the phone.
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
| kv_types_note | desktop only: llamadart KV-type support unknown (Q5 of the parent plan) |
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

```json
{
  "ppl_rows": [
    {
      "model_id": "qwen3-0.6b",
      "artefact": "qwen3-0.6b-Q8_0.gguf",
      "kv_type": "f16",
      "ctx": 512,
      "flash_attn": "on",
      "ppl": 4.3444,
      "ppl_stderr": 0.03907,
      "n_chunks": 150,
      "scored_tokens": 38250,
      "kv": {
        "buffer_mib": 224.0,
        "buffers": [
          {
            "name": "CUDA0",
            "mib": 224.0
          }
        ],
        "cells": 512,
        "k_types": [
          "f16"
        ],
        "v_types": [
          "f16"
        ],
        "k_mib": 112.0,
        "v_mib": 112.0,
        "flash_attn_logged": "enabled"
      },
      "seconds": 9.4,
      "kv_estimate_mib": 56.0,
      "ram_estimate_gb": 1.363,
      "label": "desktop only: llamadart KV-type support unknown (Q5 of the parent plan)"
    },
    {
      "model_id": "qwen3-0.6b",
      "artefact": "qwen3-0.6b-Q8_0.gguf",
      "kv_type": "f16",
      "ctx": 2048,
      "flash_attn": "on",
      "ppl": 3.94,
      "ppl_stderr": 0.03498,
      "n_chunks": 37,
      "scored_tokens": 37851,
      "kv": {
        "buffer_mib": 224.0,
        "buffers": [
          {
            "name": "CUDA0",
            "mib": 224.0
          }
        ],
        "cells": 2048,
        "k_types": [
          "f16"
        ],
        "v_types": [
          "f16"
        ],
        "k_mib": 112.0,
        "v_mib": 112.0,
        "flash_attn_logged": "enabled"
      },
      "seconds": 8.0,
      "kv_estimate_mib": 224.0,
      "ram_estimate_gb": 1.54,
      "label": "desktop only: llamadart KV-type support unknown (Q5 of the parent plan)"
    },
    {
      "model_id": "qwen3-0.6b",
      "artefact": "qwen3-0.6b-Q8_0.gguf",
      "kv_type": "f16",
      "ctx": 4096,
      "flash_attn": "on",
      "ppl": 3.8923,
      "ppl_stderr": 0.03515,
      "n_chunks": 18,
      "scored_tokens": 36846,
      "kv": {
        "buffer_mib": 448.0,
        "buffers": [
          {
            "name": "CUDA0",
            "mib": 448.0
          }
        ],
        "cells": 4096,
        "k_types": [
          "f16"
        ],
        "v_types": [
          "f16"
        ],
        "k_mib": 224.0,
        "v_mib": 224.0,
        "flash_attn_logged": "enabled"
      },
      "seconds": 12.0,
      "kv_estimate_mib": 448.0,
      "ram_estimate_gb": 1.775,
      "label": "desktop only: llamadart KV-type support unknown (Q5 of the parent plan)"
    },
    {
      "model_id": "qwen3-0.6b",
      "artefact": "qwen3-0.6b-Q8_0.gguf",
      "kv_type": "q8_0",
      "ctx": 512,
      "flash_attn": "on",
      "ppl": 4.3493,
      "ppl_stderr": 0.03907,
      "n_chunks": 150,
      "scored_tokens": 38250,
      "kv": {
        "buffer_mib": 119.0,
        "buffers": [
          {
            "name": "CUDA0",
            "mib": 119.0
          }
        ],
        "cells": 512,
        "k_types": [
          "q8_0"
        ],
        "v_types": [
          "q8_0"
        ],
        "k_mib": 59.5,
        "v_mib": 59.5,
        "flash_attn_logged": "enabled"
      },
      "seconds": 9.9,
      "kv_estimate_mib": 29.75,
      "ram_estimate_gb": 1.336,
      "label": "desktop only: llamadart KV-type support unknown (Q5 of the parent plan)"
    },
    {
      "model_id": "qwen3-0.6b",
      "artefact": "qwen3-0.6b-Q8_0.gguf",
      "kv_type": "q8_0",
      "ctx": 2048,
      "flash_attn": "on",
      "ppl": 3.9403,
      "ppl_stderr": 0.03495,
      "n_chunks": 37,
      "scored_tokens": 37851,
      "kv": {
        "buffer_mib": 119.0,
        "buffers": [
          {
            "name": "CUDA0",
            "mib": 119.0
          }
        ],
        "cells": 2048,
        "k_types": [
          "q8_0"
        ],
        "v_types": [
          "q8_0"
        ],
        "k_mib": 59.5,
        "v_mib": 59.5,
        "flash_attn_logged": "enabled"
      },
      "seconds": 9.0,
      "kv_estimate_mib": 119.0,
      "ram_estimate_gb": 1.43,
      "label": "desktop only: llamadart KV-type support unknown (Q5 of the parent plan)"
    },
    {
      "model_id": "qwen3-0.6b",
      "artefact": "qwen3-0.6b-Q8_0.gguf",
      "kv_type": "q8_0",
      "ctx": 4096,
      "flash_attn": "on",
      "ppl": 3.8998,
      "ppl_stderr": 0.03526,
      "n_chunks": 18,
      "scored_tokens": 36846,
      "kv": {
        "buffer_mib": 238.0,
        "buffers": [
          {
            "name": "CUDA0",
            "mib": 238.0
          }
        ],
        "cells": 4096,
        "k_types": [
          "q8_0"
        ],
        "v_types": [
          "q8_0"
        ],
        "k_mib": 119.0,
        "v_mib": 119.0,
        "flash_attn_logged": "enabled"
      },
      "seconds": 11.4,
      "kv_estimate_mib": 238.0,
      "ram_estimate_gb": 1.554,
      "label": "desktop only: llamadart KV-type support unknown (Q5 of the parent plan)"
    },
    {
      "model_id": "qwen3-0.6b",
      "artefact": "qwen3-0.6b-Q8_0.gguf",
      "kv_type": "q4_0",
      "ctx": 512,
      "flash_attn": "on",
      "ppl": 11.8721,
      "ppl_stderr": 0.1078,
      "n_chunks": 150,
      "scored_tokens": 38250,
      "kv": {
        "buffer_mib": 63.0,
        "buffers": [
          {
            "name": "CUDA0",
            "mib": 63.0
          }
        ],
        "cells": 512,
        "k_types": [
          "q4_0"
        ],
        "v_types": [
          "q4_0"
        ],
        "k_mib": 31.5,
        "v_mib": 31.5,
        "flash_attn_logged": "enabled"
      },
      "seconds": 10.9,
      "kv_estimate_mib": 15.75,
      "ram_estimate_gb": 1.321,
      "label": "desktop only: llamadart KV-type support unknown (Q5 of the parent plan)"
    },
    {
      "model_id": "qwen3-0.6b",
      "artefact": "qwen3-0.6b-Q8_0.gguf",
      "kv_type": "q4_0",
      "ctx": 2048,
      "flash_attn": "on",
      "ppl": 10.4173,
      "ppl_stderr": 0.09054,
      "n_chunks": 37,
      "scored_tokens": 37851,
      "kv": {
        "buffer_mib": 63.0,
        "buffers": [
          {
            "name": "CUDA0",
            "mib": 63.0
          }
        ],
        "cells": 2048,
        "k_types": [
          "q4_0"
        ],
        "v_types": [
          "q4_0"
        ],
        "k_mib": 31.5,
        "v_mib": 31.5,
        "flash_attn_logged": "enabled"
      },
      "seconds": 9.0,
      "kv_estimate_mib": 63.0,
      "ram_estimate_gb": 1.371,
      "label": "desktop only: llamadart KV-type support unknown (Q5 of the parent plan)"
    },
    {
      "model_id": "qwen3-0.6b",
      "artefact": "qwen3-0.6b-Q8_0.gguf",
      "kv_type": "q4_0",
      "ctx": 4096,
      "flash_attn": "on",
      "ppl": 10.3771,
      "ppl_stderr": 0.09128,
      "n_chunks": 18,
      "scored_tokens": 36846,
      "kv": {
        "buffer_mib": 126.0,
        "buffers": [
          {
            "name": "CUDA0",
            "mib": 126.0
          }
        ],
        "cells": 4096,
        "k_types": [
          "q4_0"
        ],
        "v_types": [
          "q4_0"
        ],
        "k_mib": 63.0,
        "v_mib": 63.0,
        "flash_attn_logged": "enabled"
      },
      "seconds": 11.9,
      "kv_estimate_mib": 126.0,
      "ram_estimate_gb": 1.437,
      "label": "desktop only: llamadart KV-type support unknown (Q5 of the parent plan)"
    },
    {
      "model_id": "qwen3-0.6b",
      "artefact": "qwen3-0.6b-Q4_K_M-imat-greek.gguf",
      "kv_type": "f16",
      "ctx": 512,
      "flash_attn": "on",
      "ppl": 4.6373,
      "ppl_stderr": 0.04216,
      "n_chunks": 150,
      "scored_tokens": 38250,
      "kv": {
        "buffer_mib": 224.0,
        "buffers": [
          {
            "name": "CUDA0",
            "mib": 224.0
          }
        ],
        "cells": 512,
        "k_types": [
          "f16"
        ],
        "v_types": [
          "f16"
        ],
        "k_mib": 112.0,
        "v_mib": 112.0,
        "flash_attn_logged": "enabled"
      },
      "seconds": 10.3,
      "kv_estimate_mib": 56.0,
      "ram_estimate_gb": 1.043,
      "label": "desktop only: llamadart KV-type support unknown (Q5 of the parent plan)"
    },
    {
      "model_id": "qwen3-0.6b",
      "artefact": "qwen3-0.6b-Q4_K_M-imat-greek.gguf",
      "kv_type": "f16",
      "ctx": 2048,
      "flash_attn": "on",
      "ppl": 4.1954,
      "ppl_stderr": 0.03785,
      "n_chunks": 37,
      "scored_tokens": 37851,
      "kv": {
        "buffer_mib": 224.0,
        "buffers": [
          {
            "name": "CUDA0",
            "mib": 224.0
          }
        ],
        "cells": 2048,
        "k_types": [
          "f16"
        ],
        "v_types": [
          "f16"
        ],
        "k_mib": 112.0,
        "v_mib": 112.0,
        "flash_attn_logged": "enabled"
      },
      "seconds": 8.4,
      "kv_estimate_mib": 224.0,
      "ram_estimate_gb": 1.219,
      "label": "desktop only: llamadart KV-type support unknown (Q5 of the parent plan)"
    },
    {
      "model_id": "qwen3-0.6b",
      "artefact": "qwen3-0.6b-Q4_K_M-imat-greek.gguf",
      "kv_type": "f16",
      "ctx": 4096,
      "flash_attn": "on",
      "ppl": 4.1412,
      "ppl_stderr": 0.03814,
      "n_chunks": 18,
      "scored_tokens": 36846,
      "kv": {
        "buffer_mib": 448.0,
        "buffers": [
          {
            "name": "CUDA0",
            "mib": 448.0
          }
        ],
        "cells": 4096,
        "k_types": [
          "f16"
        ],
        "v_types": [
          "f16"
        ],
        "k_mib": 224.0,
        "v_mib": 224.0,
        "flash_attn_logged": "enabled"
      },
      "seconds": 10.1,
      "kv_estimate_mib": 448.0,
      "ram_estimate_gb": 1.454,
      "label": "desktop only: llamadart KV-type support unknown (Q5 of the parent plan)"
    },
    {
      "model_id": "qwen3-0.6b",
      "artefact": "qwen3-0.6b-Q4_K_M-imat-greek.gguf",
      "kv_type": "q8_0",
      "ctx": 512,
      "flash_attn": "on",
      "ppl": 4.6394,
      "ppl_stderr": 0.04212,
      "n_chunks": 150,
      "scored_tokens": 38250,
      "kv": {
        "buffer_mib": 119.0,
        "buffers": [
          {
            "name": "CUDA0",
            "mib": 119.0
          }
        ],
        "cells": 512,
        "k_types": [
          "q8_0"
        ],
        "v_types": [
          "q8_0"
        ],
        "k_mib": 59.5,
        "v_mib": 59.5,
        "flash_attn_logged": "enabled"
      },
      "seconds": 10.9,
      "kv_estimate_mib": 29.75,
      "ram_estimate_gb": 1.015,
      "label": "desktop only: llamadart KV-type support unknown (Q5 of the parent plan)"
    },
    {
      "model_id": "qwen3-0.6b",
      "artefact": "qwen3-0.6b-Q4_K_M-imat-greek.gguf",
      "kv_type": "q8_0",
      "ctx": 2048,
      "flash_attn": "on",
      "ppl": 4.1999,
      "ppl_stderr": 0.03793,
      "n_chunks": 37,
      "scored_tokens": 37851,
      "kv": {
        "buffer_mib": 119.0,
        "buffers": [
          {
            "name": "CUDA0",
            "mib": 119.0
          }
        ],
        "cells": 2048,
        "k_types": [
          "q8_0"
        ],
        "v_types": [
          "q8_0"
        ],
        "k_mib": 59.5,
        "v_mib": 59.5,
        "flash_attn_logged": "enabled"
      },
      "seconds": 13.4,
      "kv_estimate_mib": 119.0,
      "ram_estimate_gb": 1.109,
      "label": "desktop only: llamadart KV-type support unknown (Q5 of the parent plan)"
    },
    {
      "model_id": "qwen3-0.6b",
      "artefact": "qwen3-0.6b-Q4_K_M-imat-greek.gguf",
      "kv_type": "q8_0",
      "ctx": 4096,
      "flash_attn": "on",
      "ppl": 4.1469,
      "ppl_stderr": 0.03821,
      "n_chunks": 18,
      "scored_tokens": 36846,
      "kv": {
        "buffer_mib": 238.0,
        "buffers": [
          {
            "name": "CUDA0",
            "mib": 238.0
          }
        ],
        "cells": 4096,
        "k_types": [
          "q8_0"
        ],
        "v_types": [
          "q8_0"
        ],
        "k_mib": 119.0,
        "v_mib": 119.0,
        "flash_attn_logged": "enabled"
      },
      "seconds": 10.9,
      "kv_estimate_mib": 238.0,
      "ram_estimate_gb": 1.234,
      "label": "desktop only: llamadart KV-type support unknown (Q5 of the parent plan)"
    },
    {
      "model_id": "qwen3-0.6b",
      "artefact": "qwen3-0.6b-Q4_K_M-imat-greek.gguf",
      "kv_type": "q4_0",
      "ctx": 512,
      "flash_attn": "on",
      "ppl": 12.2764,
      "ppl_stderr": 0.10814,
      "n_chunks": 150,
      "scored_tokens": 38250,
      "kv": {
        "buffer_mib": 63.0,
        "buffers": [
          {
            "name": "CUDA0",
            "mib": 63.0
          }
        ],
        "cells": 512,
        "k_types": [
          "q4_0"
        ],
        "v_types": [
          "q4_0"
        ],
        "k_mib": 31.5,
        "v_mib": 31.5,
        "flash_attn_logged": "enabled"
      },
      "seconds": 10.6,
      "kv_estimate_mib": 15.75,
      "ram_estimate_gb": 1.001,
      "label": "desktop only: llamadart KV-type support unknown (Q5 of the parent plan)"
    },
    {
      "model_id": "qwen3-0.6b",
      "artefact": "qwen3-0.6b-Q4_K_M-imat-greek.gguf",
      "kv_type": "q4_0",
      "ctx": 2048,
      "flash_attn": "on",
      "ppl": 10.9797,
      "ppl_stderr": 0.09602,
      "n_chunks": 37,
      "scored_tokens": 37851,
      "kv": {
        "buffer_mib": 63.0,
        "buffers": [
          {
            "name": "CUDA0",
            "mib": 63.0
          }
        ],
        "cells": 2048,
        "k_types": [
          "q4_0"
        ],
        "v_types": [
          "q4_0"
        ],
        "k_mib": 31.5,
        "v_mib": 31.5,
        "flash_attn_logged": "enabled"
      },
      "seconds": 9.0,
      "kv_estimate_mib": 63.0,
      "ram_estimate_gb": 1.05,
      "label": "desktop only: llamadart KV-type support unknown (Q5 of the parent plan)"
    },
    {
      "model_id": "qwen3-0.6b",
      "artefact": "qwen3-0.6b-Q4_K_M-imat-greek.gguf",
      "kv_type": "q4_0",
      "ctx": 4096,
      "flash_attn": "on",
      "ppl": 10.7112,
      "ppl_stderr": 0.09471,
      "n_chunks": 18,
      "scored_tokens": 36846,
      "kv": {
        "buffer_mib": 126.0,
        "buffers": [
          {
            "name": "CUDA0",
            "mib": 126.0
          }
        ],
        "cells": 4096,
        "k_types": [
          "q4_0"
        ],
        "v_types": [
          "q4_0"
        ],
        "k_mib": 63.0,
        "v_mib": 63.0,
        "flash_attn_logged": "enabled"
      },
      "seconds": 13.6,
      "kv_estimate_mib": 126.0,
      "ram_estimate_gb": 1.116,
      "label": "desktop only: llamadart KV-type support unknown (Q5 of the parent plan)"
    },
    {
      "model_id": "qwen3-1.7b",
      "artefact": "qwen3-1.7b-Q8_0.gguf",
      "kv_type": "f16",
      "ctx": 512,
      "flash_attn": "on",
      "ppl": 3.1903,
      "ppl_stderr": 0.03172,
      "n_chunks": 150,
      "scored_tokens": 38250,
      "kv": {
        "buffer_mib": 224.0,
        "buffers": [
          {
            "name": "CUDA0",
            "mib": 224.0
          }
        ],
        "cells": 512,
        "k_types": [
          "f16"
        ],
        "v_types": [
          "f16"
        ],
        "k_mib": 112.0,
        "v_mib": 112.0,
        "flash_attn_logged": "enabled"
      },
      "seconds": 16.9,
      "kv_estimate_mib": 56.0,
      "ram_estimate_gb": 2.724,
      "label": "desktop only: llamadart KV-type support unknown (Q5 of the parent plan)"
    },
    {
      "model_id": "qwen3-1.7b",
      "artefact": "qwen3-1.7b-Q8_0.gguf",
      "kv_type": "f16",
      "ctx": 2048,
      "flash_attn": "on",
      "ppl": 2.9881,
      "ppl_stderr": 0.02965,
      "n_chunks": 37,
      "scored_tokens": 37851,
      "kv": {
        "buffer_mib": 224.0,
        "buffers": [
          {
            "name": "CUDA0",
            "mib": 224.0
          }
        ],
        "cells": 2048,
        "k_types": [
          "f16"
        ],
        "v_types": [
          "f16"
        ],
        "k_mib": 112.0,
        "v_mib": 112.0,
        "flash_attn_logged": "enabled"
      },
      "seconds": 14.1,
      "kv_estimate_mib": 224.0,
      "ram_estimate_gb": 2.9,
      "label": "desktop only: llamadart KV-type support unknown (Q5 of the parent plan)"
    },
    {
      "model_id": "qwen3-1.7b",
      "artefact": "qwen3-1.7b-Q8_0.gguf",
      "kv_type": "f16",
      "ctx": 4096,
      "flash_attn": "on",
      "ppl": 2.9879,
      "ppl_stderr": 0.03041,
      "n_chunks": 18,
      "scored_tokens": 36846,
      "kv": {
        "buffer_mib": 448.0,
        "buffers": [
          {
            "name": "CUDA0",
            "mib": 448.0
          }
        ],
        "cells": 4096,
        "k_types": [
          "f16"
        ],
        "v_types": [
          "f16"
        ],
        "k_mib": 224.0,
        "v_mib": 224.0,
        "flash_attn_logged": "enabled"
      },
      "seconds": 18.9,
      "kv_estimate_mib": 448.0,
      "ram_estimate_gb": 3.135,
      "label": "desktop only: llamadart KV-type support unknown (Q5 of the parent plan)"
    },
    {
      "model_id": "qwen3-1.7b",
      "artefact": "qwen3-1.7b-Q8_0.gguf",
      "kv_type": "q8_0",
      "ctx": 512,
      "flash_attn": "on",
      "ppl": 3.1917,
      "ppl_stderr": 0.03175,
      "n_chunks": 150,
      "scored_tokens": 38250,
      "kv": {
        "buffer_mib": 119.0,
        "buffers": [
          {
            "name": "CUDA0",
            "mib": 119.0
          }
        ],
        "cells": 512,
        "k_types": [
          "q8_0"
        ],
        "v_types": [
          "q8_0"
        ],
        "k_mib": 59.5,
        "v_mib": 59.5,
        "flash_attn_logged": "enabled"
      },
      "seconds": 15.9,
      "kv_estimate_mib": 29.75,
      "ram_estimate_gb": 2.696,
      "label": "desktop only: llamadart KV-type support unknown (Q5 of the parent plan)"
    },
    {
      "model_id": "qwen3-1.7b",
      "artefact": "qwen3-1.7b-Q8_0.gguf",
      "kv_type": "q8_0",
      "ctx": 2048,
      "flash_attn": "on",
      "ppl": 2.9873,
      "ppl_stderr": 0.02964,
      "n_chunks": 37,
      "scored_tokens": 37851,
      "kv": {
        "buffer_mib": 119.0,
        "buffers": [
          {
            "name": "CUDA0",
            "mib": 119.0
          }
        ],
        "cells": 2048,
        "k_types": [
          "q8_0"
        ],
        "v_types": [
          "q8_0"
        ],
        "k_mib": 59.5,
        "v_mib": 59.5,
        "flash_attn_logged": "enabled"
      },
      "seconds": 14.5,
      "kv_estimate_mib": 119.0,
      "ram_estimate_gb": 2.79,
      "label": "desktop only: llamadart KV-type support unknown (Q5 of the parent plan)"
    },
    {
      "model_id": "qwen3-1.7b",
      "artefact": "qwen3-1.7b-Q8_0.gguf",
      "kv_type": "q8_0",
      "ctx": 4096,
      "flash_attn": "on",
      "ppl": 2.9926,
      "ppl_stderr": 0.0305,
      "n_chunks": 18,
      "scored_tokens": 36846,
      "kv": {
        "buffer_mib": 238.0,
        "buffers": [
          {
            "name": "CUDA0",
            "mib": 238.0
          }
        ],
        "cells": 4096,
        "k_types": [
          "q8_0"
        ],
        "v_types": [
          "q8_0"
        ],
        "k_mib": 119.0,
        "v_mib": 119.0,
        "flash_attn_logged": "enabled"
      },
      "seconds": 22.3,
      "kv_estimate_mib": 238.0,
      "ram_estimate_gb": 2.915,
      "label": "desktop only: llamadart KV-type support unknown (Q5 of the parent plan)"
    },
    {
      "model_id": "qwen3-1.7b",
      "artefact": "qwen3-1.7b-Q8_0.gguf",
      "kv_type": "q4_0",
      "ctx": 512,
      "flash_attn": "on",
      "ppl": 4.893,
      "ppl_stderr": 0.05296,
      "n_chunks": 150,
      "scored_tokens": 38250,
      "kv": {
        "buffer_mib": 63.0,
        "buffers": [
          {
            "name": "CUDA0",
            "mib": 63.0
          }
        ],
        "cells": 512,
        "k_types": [
          "q4_0"
        ],
        "v_types": [
          "q4_0"
        ],
        "k_mib": 31.5,
        "v_mib": 31.5,
        "flash_attn_logged": "enabled"
      },
      "seconds": 15.4,
      "kv_estimate_mib": 15.75,
      "ram_estimate_gb": 2.682,
      "label": "desktop only: llamadart KV-type support unknown (Q5 of the parent plan)"
    },
    {
      "model_id": "qwen3-1.7b",
      "artefact": "qwen3-1.7b-Q8_0.gguf",
      "kv_type": "q4_0",
      "ctx": 2048,
      "flash_attn": "on",
      "ppl": 4.3543,
      "ppl_stderr": 0.04494,
      "n_chunks": 37,
      "scored_tokens": 37851,
      "kv": {
        "buffer_mib": 63.0,
        "buffers": [
          {
            "name": "CUDA0",
            "mib": 63.0
          }
        ],
        "cells": 2048,
        "k_types": [
          "q4_0"
        ],
        "v_types": [
          "q4_0"
        ],
        "k_mib": 31.5,
        "v_mib": 31.5,
        "flash_attn_logged": "enabled"
      },
      "seconds": 15.8,
      "kv_estimate_mib": 63.0,
      "ram_estimate_gb": 2.731,
      "label": "desktop only: llamadart KV-type support unknown (Q5 of the parent plan)"
    },
    {
      "model_id": "qwen3-1.7b",
      "artefact": "qwen3-1.7b-Q8_0.gguf",
      "kv_type": "q4_0",
      "ctx": 4096,
      "flash_attn": "on",
      "ppl": 4.3744,
      "ppl_stderr": 0.04567,
      "n_chunks": 18,
      "scored_tokens": 36846,
      "kv": {
        "buffer_mib": 126.0,
        "buffers": [
          {
            "name": "CUDA0",
            "mib": 126.0
          }
        ],
        "cells": 4096,
        "k_types": [
          "q4_0"
        ],
        "v_types": [
          "q4_0"
        ],
        "k_mib": 63.0,
        "v_mib": 63.0,
        "flash_attn_logged": "enabled"
      },
      "seconds": 18.4,
      "kv_estimate_mib": 126.0,
      "ram_estimate_gb": 2.797,
      "label": "desktop only: llamadart KV-type support unknown (Q5 of the parent plan)"
    },
    {
      "model_id": "qwen3-1.7b",
      "artefact": "qwen3-1.7b-Q4_K_M-imat-greek.gguf",
      "kv_type": "f16",
      "ctx": 512,
      "flash_attn": "on",
      "ppl": 3.2835,
      "ppl_stderr": 0.03306,
      "n_chunks": 150,
      "scored_tokens": 38250,
      "kv": {
        "buffer_mib": 224.0,
        "buffers": [
          {
            "name": "CUDA0",
            "mib": 224.0
          }
        ],
        "cells": 512,
        "k_types": [
          "f16"
        ],
        "v_types": [
          "f16"
        ],
        "k_mib": 112.0,
        "v_mib": 112.0,
        "flash_attn_logged": "enabled"
      },
      "seconds": 15.2,
      "kv_estimate_mib": 56.0,
      "ram_estimate_gb": 1.841,
      "label": "desktop only: llamadart KV-type support unknown (Q5 of the parent plan)"
    },
    {
      "model_id": "qwen3-1.7b",
      "artefact": "qwen3-1.7b-Q4_K_M-imat-greek.gguf",
      "kv_type": "f16",
      "ctx": 2048,
      "flash_attn": "on",
      "ppl": 3.0801,
      "ppl_stderr": 0.031,
      "n_chunks": 37,
      "scored_tokens": 37851,
      "kv": {
        "buffer_mib": 224.0,
        "buffers": [
          {
            "name": "CUDA0",
            "mib": 224.0
          }
        ],
        "cells": 2048,
        "k_types": [
          "f16"
        ],
        "v_types": [
          "f16"
        ],
        "k_mib": 112.0,
        "v_mib": 112.0,
        "flash_attn_logged": "enabled"
      },
      "seconds": 19.5,
      "kv_estimate_mib": 224.0,
      "ram_estimate_gb": 2.017,
      "label": "desktop only: llamadart KV-type support unknown (Q5 of the parent plan)"
    },
    {
      "model_id": "qwen3-1.7b",
      "artefact": "qwen3-1.7b-Q4_K_M-imat-greek.gguf",
      "kv_type": "f16",
      "ctx": 4096,
      "flash_attn": "on",
      "ppl": 3.0871,
      "ppl_stderr": 0.0319,
      "n_chunks": 18,
      "scored_tokens": 36846,
      "kv": {
        "buffer_mib": 448.0,
        "buffers": [
          {
            "name": "CUDA0",
            "mib": 448.0
          }
        ],
        "cells": 4096,
        "k_types": [
          "f16"
        ],
        "v_types": [
          "f16"
        ],
        "k_mib": 224.0,
        "v_mib": 224.0,
        "flash_attn_logged": "enabled"
      },
      "seconds": 15.1,
      "kv_estimate_mib": 448.0,
      "ram_estimate_gb": 2.252,
      "label": "desktop only: llamadart KV-type support unknown (Q5 of the parent plan)"
    },
    {
      "model_id": "qwen3-1.7b",
      "artefact": "qwen3-1.7b-Q4_K_M-imat-greek.gguf",
      "kv_type": "q8_0",
      "ctx": 512,
      "flash_attn": "on",
      "ppl": 3.2861,
      "ppl_stderr": 0.03308,
      "n_chunks": 150,
      "scored_tokens": 38250,
      "kv": {
        "buffer_mib": 119.0,
        "buffers": [
          {
            "name": "CUDA0",
            "mib": 119.0
          }
        ],
        "cells": 512,
        "k_types": [
          "q8_0"
        ],
        "v_types": [
          "q8_0"
        ],
        "k_mib": 59.5,
        "v_mib": 59.5,
        "flash_attn_logged": "enabled"
      },
      "seconds": 15.5,
      "kv_estimate_mib": 29.75,
      "ram_estimate_gb": 1.814,
      "label": "desktop only: llamadart KV-type support unknown (Q5 of the parent plan)"
    },
    {
      "model_id": "qwen3-1.7b",
      "artefact": "qwen3-1.7b-Q4_K_M-imat-greek.gguf",
      "kv_type": "q8_0",
      "ctx": 2048,
      "flash_attn": "on",
      "ppl": 3.0797,
      "ppl_stderr": 0.031,
      "n_chunks": 37,
      "scored_tokens": 37851,
      "kv": {
        "buffer_mib": 119.0,
        "buffers": [
          {
            "name": "CUDA0",
            "mib": 119.0
          }
        ],
        "cells": 2048,
        "k_types": [
          "q8_0"
        ],
        "v_types": [
          "q8_0"
        ],
        "k_mib": 59.5,
        "v_mib": 59.5,
        "flash_attn_logged": "enabled"
      },
      "seconds": 21.5,
      "kv_estimate_mib": 119.0,
      "ram_estimate_gb": 1.907,
      "label": "desktop only: llamadart KV-type support unknown (Q5 of the parent plan)"
    },
    {
      "model_id": "qwen3-1.7b",
      "artefact": "qwen3-1.7b-Q4_K_M-imat-greek.gguf",
      "kv_type": "q8_0",
      "ctx": 4096,
      "flash_attn": "on",
      "ppl": 3.0903,
      "ppl_stderr": 0.03193,
      "n_chunks": 18,
      "scored_tokens": 36846,
      "kv": {
        "buffer_mib": 238.0,
        "buffers": [
          {
            "name": "CUDA0",
            "mib": 238.0
          }
        ],
        "cells": 4096,
        "k_types": [
          "q8_0"
        ],
        "v_types": [
          "q8_0"
        ],
        "k_mib": 119.0,
        "v_mib": 119.0,
        "flash_attn_logged": "enabled"
      },
      "seconds": 16.5,
      "kv_estimate_mib": 238.0,
      "ram_estimate_gb": 2.032,
      "label": "desktop only: llamadart KV-type support unknown (Q5 of the parent plan)"
    },
    {
      "model_id": "qwen3-1.7b",
      "artefact": "qwen3-1.7b-Q4_K_M-imat-greek.gguf",
      "kv_type": "q4_0",
      "ctx": 512,
      "flash_attn": "on",
      "ppl": 5.0268,
      "ppl_stderr": 0.0527,
      "n_chunks": 150,
      "scored_tokens": 38250,
      "kv": {
        "buffer_mib": 63.0,
        "buffers": [
          {
            "name": "CUDA0",
            "mib": 63.0
          }
        ],
        "cells": 512,
        "k_types": [
          "q4_0"
        ],
        "v_types": [
          "q4_0"
        ],
        "k_mib": 31.5,
        "v_mib": 31.5,
        "flash_attn_logged": "enabled"
      },
      "seconds": 17.5,
      "kv_estimate_mib": 15.75,
      "ram_estimate_gb": 1.799,
      "label": "desktop only: llamadart KV-type support unknown (Q5 of the parent plan)"
    },
    {
      "model_id": "qwen3-1.7b",
      "artefact": "qwen3-1.7b-Q4_K_M-imat-greek.gguf",
      "kv_type": "q4_0",
      "ctx": 2048,
      "flash_attn": "on",
      "ppl": 4.4963,
      "ppl_stderr": 0.04586,
      "n_chunks": 37,
      "scored_tokens": 37851,
      "kv": {
        "buffer_mib": 63.0,
        "buffers": [
          {
            "name": "CUDA0",
            "mib": 63.0
          }
        ],
        "cells": 2048,
        "k_types": [
          "q4_0"
        ],
        "v_types": [
          "q4_0"
        ],
        "k_mib": 31.5,
        "v_mib": 31.5,
        "flash_attn_logged": "enabled"
      },
      "seconds": 17.6,
      "kv_estimate_mib": 63.0,
      "ram_estimate_gb": 1.849,
      "label": "desktop only: llamadart KV-type support unknown (Q5 of the parent plan)"
    },
    {
      "model_id": "qwen3-1.7b",
      "artefact": "qwen3-1.7b-Q4_K_M-imat-greek.gguf",
      "kv_type": "q4_0",
      "ctx": 4096,
      "flash_attn": "on",
      "ppl": 4.5266,
      "ppl_stderr": 0.04688,
      "n_chunks": 18,
      "scored_tokens": 36846,
      "kv": {
        "buffer_mib": 126.0,
        "buffers": [
          {
            "name": "CUDA0",
            "mib": 126.0
          }
        ],
        "cells": 4096,
        "k_types": [
          "q4_0"
        ],
        "v_types": [
          "q4_0"
        ],
        "k_mib": 63.0,
        "v_mib": 63.0,
        "flash_attn_logged": "enabled"
      },
      "seconds": 16.6,
      "kv_estimate_mib": 126.0,
      "ram_estimate_gb": 1.915,
      "label": "desktop only: llamadart KV-type support unknown (Q5 of the parent plan)"
    }
  ],
  "task_rows": [
    {
      "model_id": "qwen3-0.6b",
      "artefact": "qwen3-0.6b-Q8_0.gguf",
      "kv_type": "f16",
      "ctx": 4096,
      "flash_attn": "on",
      "n_jobs": 100,
      "summary": {
        "answerable": {
          "n": 88,
          "n_valid": 75,
          "false_refusal": 0.7727,
          "correct_refusal": null,
          "key_fact_coverage": 0.0795,
          "greek_ratio": 0.9821,
          "degenerate": 0.0,
          "context_dump": 0.0,
          "citation_valid": 0.725,
          "key_fact_lexical": 0.0795,
          "false_refusal_valid": 0.9067,
          "empty": 0.0,
          "echo": 0.0795,
          "failed": 0.1477,
          "refused_strict": 0.6818,
          "disclaimer_only": 0.0682,
          "prompt_echo": 0.0,
          "copy_echo": 0.0795,
          "valid": 0.8523
        },
        "answerable_gold": {
          "n": 44,
          "n_valid": 38,
          "false_refusal": 0.8636,
          "correct_refusal": null,
          "key_fact_coverage": 0.0,
          "greek_ratio": 1.0,
          "degenerate": 0.0,
          "context_dump": 0.0,
          "citation_valid": null,
          "key_fact_lexical": 0.0,
          "false_refusal_valid": 1.0,
          "empty": 0.0,
          "echo": 0.0,
          "failed": 0.1364,
          "refused_strict": 0.8182,
          "disclaimer_only": 0.1364,
          "prompt_echo": 0.0,
          "copy_echo": 0.0,
          "valid": 0.8636
        },
        "answerable_top4": {
          "n": 44,
          "n_valid": 37,
          "false_refusal": 0.6818,
          "correct_refusal": null,
          "key_fact_coverage": 0.1591,
          "greek_ratio": 0.9643,
          "degenerate": 0.0,
          "context_dump": 0.0,
          "citation_valid": 0.725,
          "key_fact_lexical": 0.1591,
          "false_refusal_valid": 0.8108,
          "empty": 0.0,
          "echo": 0.1591,
          "failed": 0.1591,
          "refused_strict": 0.5455,
          "disclaimer_only": 0.0,
          "prompt_echo": 0.0,
          "copy_echo": 0.1591,
          "valid": 0.8409
        },
        "ooc_top4": {
          "n": 12,
          "n_valid": 11,
          "false_refusal": null,
          "correct_refusal": 0.75,
          "key_fact_coverage": null,
          "greek_ratio": 1.0,
          "degenerate": 0.0,
          "context_dump": 0.0,
          "citation_valid": null,
          "key_fact_lexical": null,
          "false_refusal_valid": null,
          "empty": 0.0,
          "echo": 0.0,
          "failed": 0.0833,
          "refused_strict": 0.6667,
          "disclaimer_only": 0.0833,
          "prompt_echo": 0.0,
          "copy_echo": 0.0,
          "valid": 0.9167
        },
        "all": {
          "n": 100,
          "n_valid": 86,
          "false_refusal": 0.7727,
          "correct_refusal": 0.75,
          "key_fact_coverage": 0.0795,
          "greek_ratio": 0.9843,
          "degenerate": 0.0,
          "context_dump": 0.0,
          "citation_valid": 0.725,
          "key_fact_lexical": 0.0795,
          "false_refusal_valid": 0.9067,
          "empty": 0.0,
          "echo": 0.07,
          "failed": 0.14,
          "refused_strict": 0.68,
          "disclaimer_only": 0.07,
          "prompt_echo": 0.0,
          "copy_echo": 0.07,
          "valid": 0.86
        }
      },
      "floor": {
        "n": 100,
        "offscript_share": 0.02,
        "degenerate_share": 0.0,
        "passed": true
      },
      "contrast_vs_f16": {},
      "kv": {
        "buffer_mib": 448.0,
        "buffers": [
          {
            "name": "CUDA0",
            "mib": 448.0
          }
        ],
        "cells": 4096,
        "k_types": [
          "f16"
        ],
        "v_types": [
          "f16"
        ],
        "k_mib": 224.0,
        "v_mib": 224.0,
        "flash_attn_logged": "enabled"
      },
      "hit_limit_new": 1,
      "seconds": 35.9,
      "backend": {
        "backend": "llama-server",
        "executable": "llama-server.exe",
        "ctx": 4096,
        "slots": 1,
        "host": "127.0.0.1",
        "device": "CUDA0",
        "ngl": 99,
        "threads": null,
        "decoding": {
          "temperature": 0,
          "n_predict": 384,
          "seed": 0,
          "cache_prompt": false
        },
        "extra_args": [
          "-fa",
          "on",
          "-ctk",
          "f16",
          "-ctv",
          "f16",
          "-lv",
          "4"
        ]
      },
      "label": "desktop only: llamadart KV-type support unknown (Q5 of the parent plan)"
    },
    {
      "model_id": "qwen3-0.6b",
      "artefact": "qwen3-0.6b-Q8_0.gguf",
      "kv_type": "q8_0",
      "ctx": 4096,
      "flash_attn": "on",
      "n_jobs": 100,
      "summary": {
        "answerable": {
          "n": 88,
          "n_valid": 71,
          "false_refusal": 0.7273,
          "correct_refusal": null,
          "key_fact_coverage": 0.1591,
          "greek_ratio": 0.9886,
          "degenerate": 0.0,
          "context_dump": 0.0,
          "citation_valid": 0.8824,
          "key_fact_lexical": 0.1591,
          "false_refusal_valid": 0.9014,
          "empty": 0.0,
          "echo": 0.1591,
          "failed": 0.1932,
          "refused_strict": 0.5455,
          "disclaimer_only": 0.0341,
          "prompt_echo": 0.0,
          "copy_echo": 0.1591,
          "valid": 0.8068
        },
        "answerable_gold": {
          "n": 44,
          "n_valid": 40,
          "false_refusal": 0.9091,
          "correct_refusal": null,
          "key_fact_coverage": 0.0227,
          "greek_ratio": 1.0,
          "degenerate": 0.0,
          "context_dump": 0.0,
          "citation_valid": 1.0,
          "key_fact_lexical": 0.0227,
          "false_refusal_valid": 1.0,
          "empty": 0.0,
          "echo": 0.0227,
          "failed": 0.0909,
          "refused_strict": 0.8636,
          "disclaimer_only": 0.0682,
          "prompt_echo": 0.0,
          "copy_echo": 0.0227,
          "valid": 0.9091
        },
        "answerable_top4": {
          "n": 44,
          "n_valid": 31,
          "false_refusal": 0.5455,
          "correct_refusal": null,
          "key_fact_coverage": 0.2955,
          "greek_ratio": 0.9773,
          "degenerate": 0.0,
          "context_dump": 0.0,
          "citation_valid": 0.875,
          "key_fact_lexical": 0.2955,
          "false_refusal_valid": 0.7742,
          "empty": 0.0,
          "echo": 0.2955,
          "failed": 0.2955,
          "refused_strict": 0.2273,
          "disclaimer_only": 0.0,
          "prompt_echo": 0.0,
          "copy_echo": 0.2955,
          "valid": 0.7045
        },
        "ooc_top4": {
          "n": 12,
          "n_valid": 11,
          "false_refusal": null,
          "correct_refusal": 0.75,
          "key_fact_coverage": null,
          "greek_ratio": 1.0,
          "degenerate": 0.0833,
          "context_dump": 0.0,
          "citation_valid": null,
          "key_fact_lexical": null,
          "false_refusal_valid": null,
          "empty": 0.0,
          "echo": 0.0,
          "failed": 0.0,
          "refused_strict": 0.3333,
          "disclaimer_only": 0.0,
          "prompt_echo": 0.0,
          "copy_echo": 0.0,
          "valid": 0.9167
        },
        "all": {
          "n": 100,
          "n_valid": 82,
          "false_refusal": 0.7273,
          "correct_refusal": 0.75,
          "key_fact_coverage": 0.1591,
          "greek_ratio": 0.99,
          "degenerate": 0.01,
          "context_dump": 0.0,
          "citation_valid": 0.8824,
          "key_fact_lexical": 0.1591,
          "false_refusal_valid": 0.9014,
          "empty": 0.0,
          "echo": 0.14,
          "failed": 0.17,
          "refused_strict": 0.52,
          "disclaimer_only": 0.03,
          "prompt_echo": 0.0,
          "copy_echo": 0.14,
          "valid": 0.82
        }
      },
      "floor": {
        "n": 100,
        "offscript_share": 0.01,
        "degenerate_share": 0.01,
        "passed": true
      },
      "contrast_vs_f16": {
        "false_refusal": {
          "mean_diff": -0.0455,
          "lower": -0.0909,
          "upper": 0.0003,
          "n": 88,
          "excludes_zero": false,
          "n_clusters": 11,
          "verdict": "not distinguishable at this n",
          "testable": true
        },
        "key_fact_coverage": {
          "mean_diff": 0.0795,
          "lower": 0.0341,
          "upper": 0.125,
          "n": 88,
          "excludes_zero": true,
          "n_clusters": 11,
          "verdict": "a higher than b",
          "testable": true
        }
      },
      "kv": {
        "buffer_mib": 238.0,
        "buffers": [
          {
            "name": "CUDA0",
            "mib": 238.0
          }
        ],
        "cells": 4096,
        "k_types": [
          "q8_0"
        ],
        "v_types": [
          "q8_0"
        ],
        "k_mib": 119.0,
        "v_mib": 119.0,
        "flash_attn_logged": "enabled"
      },
      "hit_limit_new": 1,
      "seconds": 38.8,
      "backend": {
        "backend": "llama-server",
        "executable": "llama-server.exe",
        "ctx": 4096,
        "slots": 1,
        "host": "127.0.0.1",
        "device": "CUDA0",
        "ngl": 99,
        "threads": null,
        "decoding": {
          "temperature": 0,
          "n_predict": 384,
          "seed": 0,
          "cache_prompt": false
        },
        "extra_args": [
          "-fa",
          "on",
          "-ctk",
          "q8_0",
          "-ctv",
          "q8_0",
          "-lv",
          "4"
        ]
      },
      "label": "desktop only: llamadart KV-type support unknown (Q5 of the parent plan)"
    },
    {
      "model_id": "qwen3-0.6b",
      "artefact": "qwen3-0.6b-Q8_0.gguf",
      "kv_type": "q4_0",
      "ctx": 4096,
      "flash_attn": "on",
      "n_jobs": 100,
      "summary": {
        "answerable": {
          "n": 88,
          "n_valid": 49,
          "false_refusal": 0.0,
          "correct_refusal": null,
          "key_fact_coverage": 0.0,
          "greek_ratio": 0.5441,
          "degenerate": 0.4432,
          "context_dump": 0.0,
          "citation_valid": null,
          "key_fact_lexical": 0.0,
          "false_refusal_valid": 0.0,
          "empty": 0.0,
          "echo": 0.0,
          "failed": 0.0,
          "refused_strict": 0.0,
          "disclaimer_only": 0.0,
          "prompt_echo": 0.0,
          "copy_echo": 0.0,
          "valid": 0.5568
        },
        "answerable_gold": {
          "n": 44,
          "n_valid": 24,
          "false_refusal": 0.0,
          "correct_refusal": null,
          "key_fact_coverage": 0.0,
          "greek_ratio": 0.6304,
          "degenerate": 0.4545,
          "context_dump": 0.0,
          "citation_valid": null,
          "key_fact_lexical": 0.0,
          "false_refusal_valid": 0.0,
          "empty": 0.0,
          "echo": 0.0,
          "failed": 0.0,
          "refused_strict": 0.0,
          "disclaimer_only": 0.0,
          "prompt_echo": 0.0,
          "copy_echo": 0.0,
          "valid": 0.5455
        },
        "answerable_top4": {
          "n": 44,
          "n_valid": 25,
          "false_refusal": 0.0,
          "correct_refusal": null,
          "key_fact_coverage": 0.0,
          "greek_ratio": 0.4578,
          "degenerate": 0.4318,
          "context_dump": 0.0,
          "citation_valid": null,
          "key_fact_lexical": 0.0,
          "false_refusal_valid": 0.0,
          "empty": 0.0,
          "echo": 0.0,
          "failed": 0.0,
          "refused_strict": 0.0,
          "disclaimer_only": 0.0,
          "prompt_echo": 0.0,
          "copy_echo": 0.0,
          "valid": 0.5682
        },
        "ooc_top4": {
          "n": 12,
          "n_valid": 4,
          "false_refusal": null,
          "correct_refusal": 0.0,
          "key_fact_coverage": null,
          "greek_ratio": 0.2225,
          "degenerate": 0.6667,
          "context_dump": 0.0,
          "citation_valid": null,
          "key_fact_lexical": null,
          "false_refusal_valid": null,
          "empty": 0.0,
          "echo": 0.0,
          "failed": 0.0,
          "refused_strict": 0.0,
          "disclaimer_only": 0.0,
          "prompt_echo": 0.0,
          "copy_echo": 0.0,
          "valid": 0.3333
        },
        "all": {
          "n": 100,
          "n_valid": 53,
          "false_refusal": 0.0,
          "correct_refusal": 0.0,
          "key_fact_coverage": 0.0,
          "greek_ratio": 0.5055,
          "degenerate": 0.47,
          "context_dump": 0.0,
          "citation_valid": null,
          "key_fact_lexical": 0.0,
          "false_refusal_valid": 0.0,
          "empty": 0.0,
          "echo": 0.0,
          "failed": 0.0,
          "refused_strict": 0.0,
          "disclaimer_only": 0.0,
          "prompt_echo": 0.0,
          "copy_echo": 0.0,
          "valid": 0.53
        }
      },
      "floor": {
        "n": 100,
        "offscript_share": 0.53,
        "degenerate_share": 0.47,
        "passed": false
      },
      "contrast_vs_f16": {
        "false_refusal": {
          "mean_diff": -0.7727,
          "lower": -0.8409,
          "upper": -0.7045,
          "n": 88,
          "excludes_zero": true,
          "n_clusters": 11,
          "verdict": "a lower than b",
          "testable": true
        },
        "key_fact_coverage": {
          "mean_diff": -0.0795,
          "lower": -0.108,
          "upper": -0.0455,
          "n": 88,
          "excludes_zero": true,
          "n_clusters": 11,
          "verdict": "a lower than b",
          "testable": true
        }
      },
      "kv": {
        "buffer_mib": 126.0,
        "buffers": [
          {
            "name": "CUDA0",
            "mib": 126.0
          }
        ],
        "cells": 4096,
        "k_types": [
          "q4_0"
        ],
        "v_types": [
          "q4_0"
        ],
        "k_mib": 63.0,
        "v_mib": 63.0,
        "flash_attn_logged": "enabled"
      },
      "hit_limit_new": 85,
      "seconds": 173.6,
      "backend": {
        "backend": "llama-server",
        "executable": "llama-server.exe",
        "ctx": 4096,
        "slots": 1,
        "host": "127.0.0.1",
        "device": "CUDA0",
        "ngl": 99,
        "threads": null,
        "decoding": {
          "temperature": 0,
          "n_predict": 384,
          "seed": 0,
          "cache_prompt": false
        },
        "extra_args": [
          "-fa",
          "on",
          "-ctk",
          "q4_0",
          "-ctv",
          "q4_0",
          "-lv",
          "4"
        ]
      },
      "label": "desktop only: llamadart KV-type support unknown (Q5 of the parent plan)"
    },
    {
      "model_id": "qwen3-0.6b",
      "artefact": "qwen3-0.6b-Q4_K_M-imat-greek.gguf",
      "kv_type": "f16",
      "ctx": 4096,
      "flash_attn": "on",
      "n_jobs": 100,
      "summary": {
        "answerable": {
          "n": 88,
          "n_valid": 68,
          "false_refusal": 0.5341,
          "correct_refusal": null,
          "key_fact_coverage": 0.1818,
          "greek_ratio": 1.0,
          "degenerate": 0.0,
          "context_dump": 0.0,
          "citation_valid": 0.5312,
          "key_fact_lexical": 0.1818,
          "false_refusal_valid": 0.6912,
          "empty": 0.0,
          "echo": 0.1932,
          "failed": 0.2273,
          "refused_strict": 0.5,
          "disclaimer_only": 0.0341,
          "prompt_echo": 0.0,
          "copy_echo": 0.1932,
          "valid": 0.7727
        },
        "answerable_gold": {
          "n": 44,
          "n_valid": 40,
          "false_refusal": 0.7273,
          "correct_refusal": null,
          "key_fact_coverage": 0.0227,
          "greek_ratio": 1.0,
          "degenerate": 0.0,
          "context_dump": 0.0,
          "citation_valid": 1.0,
          "key_fact_lexical": 0.0227,
          "false_refusal_valid": 0.8,
          "empty": 0.0,
          "echo": 0.0227,
          "failed": 0.0909,
          "refused_strict": 0.7045,
          "disclaimer_only": 0.0682,
          "prompt_echo": 0.0,
          "copy_echo": 0.0227,
          "valid": 0.9091
        },
        "answerable_top4": {
          "n": 44,
          "n_valid": 28,
          "false_refusal": 0.3409,
          "correct_refusal": null,
          "key_fact_coverage": 0.3409,
          "greek_ratio": 1.0,
          "degenerate": 0.0,
          "context_dump": 0.0,
          "citation_valid": 0.5161,
          "key_fact_lexical": 0.3409,
          "false_refusal_valid": 0.5357,
          "empty": 0.0,
          "echo": 0.3636,
          "failed": 0.3636,
          "refused_strict": 0.2955,
          "disclaimer_only": 0.0,
          "prompt_echo": 0.0,
          "copy_echo": 0.3636,
          "valid": 0.6364
        },
        "ooc_top4": {
          "n": 12,
          "n_valid": 11,
          "false_refusal": null,
          "correct_refusal": 0.5833,
          "key_fact_coverage": null,
          "greek_ratio": 1.0,
          "degenerate": 0.0,
          "context_dump": 0.0,
          "citation_valid": null,
          "key_fact_lexical": null,
          "false_refusal_valid": null,
          "empty": 0.0,
          "echo": 0.0833,
          "failed": 0.0833,
          "refused_strict": 0.5,
          "disclaimer_only": 0.0,
          "prompt_echo": 0.0,
          "copy_echo": 0.0833,
          "valid": 0.9167
        },
        "all": {
          "n": 100,
          "n_valid": 79,
          "false_refusal": 0.5341,
          "correct_refusal": 0.5833,
          "key_fact_coverage": 0.1818,
          "greek_ratio": 1.0,
          "degenerate": 0.0,
          "context_dump": 0.0,
          "citation_valid": 0.5312,
          "key_fact_lexical": 0.1818,
          "false_refusal_valid": 0.6912,
          "empty": 0.0,
          "echo": 0.18,
          "failed": 0.21,
          "refused_strict": 0.5,
          "disclaimer_only": 0.03,
          "prompt_echo": 0.0,
          "copy_echo": 0.18,
          "valid": 0.79
        }
      },
      "floor": {
        "n": 100,
        "offscript_share": 0.0,
        "degenerate_share": 0.0,
        "passed": true
      },
      "contrast_vs_f16": {},
      "kv": {
        "buffer_mib": 448.0,
        "buffers": [
          {
            "name": "CUDA0",
            "mib": 448.0
          }
        ],
        "cells": 4096,
        "k_types": [
          "f16"
        ],
        "v_types": [
          "f16"
        ],
        "k_mib": 224.0,
        "v_mib": 224.0,
        "flash_attn_logged": "enabled"
      },
      "hit_limit_new": 3,
      "seconds": 40.7,
      "backend": {
        "backend": "llama-server",
        "executable": "llama-server.exe",
        "ctx": 4096,
        "slots": 1,
        "host": "127.0.0.1",
        "device": "CUDA0",
        "ngl": 99,
        "threads": null,
        "decoding": {
          "temperature": 0,
          "n_predict": 384,
          "seed": 0,
          "cache_prompt": false
        },
        "extra_args": [
          "-fa",
          "on",
          "-ctk",
          "f16",
          "-ctv",
          "f16",
          "-lv",
          "4"
        ]
      },
      "label": "desktop only: llamadart KV-type support unknown (Q5 of the parent plan)"
    },
    {
      "model_id": "qwen3-0.6b",
      "artefact": "qwen3-0.6b-Q4_K_M-imat-greek.gguf",
      "kv_type": "q8_0",
      "ctx": 4096,
      "flash_attn": "on",
      "n_jobs": 100,
      "summary": {
        "answerable": {
          "n": 88,
          "n_valid": 72,
          "false_refusal": 0.6136,
          "correct_refusal": null,
          "key_fact_coverage": 0.1705,
          "greek_ratio": 1.0,
          "degenerate": 0.0,
          "context_dump": 0.0,
          "citation_valid": 0.4922,
          "key_fact_lexical": 0.1705,
          "false_refusal_valid": 0.75,
          "empty": 0.0,
          "echo": 0.1705,
          "failed": 0.1818,
          "refused_strict": 0.5227,
          "disclaimer_only": 0.0114,
          "prompt_echo": 0.0,
          "copy_echo": 0.1705,
          "valid": 0.8182
        },
        "answerable_gold": {
          "n": 44,
          "n_valid": 44,
          "false_refusal": 0.8409,
          "correct_refusal": null,
          "key_fact_coverage": 0.0,
          "greek_ratio": 1.0,
          "degenerate": 0.0,
          "context_dump": 0.0,
          "citation_valid": null,
          "key_fact_lexical": 0.0,
          "false_refusal_valid": 0.8409,
          "empty": 0.0,
          "echo": 0.0,
          "failed": 0.0,
          "refused_strict": 0.7727,
          "disclaimer_only": 0.0,
          "prompt_echo": 0.0,
          "copy_echo": 0.0,
          "valid": 1.0
        },
        "answerable_top4": {
          "n": 44,
          "n_valid": 28,
          "false_refusal": 0.3864,
          "correct_refusal": null,
          "key_fact_coverage": 0.3409,
          "greek_ratio": 1.0,
          "degenerate": 0.0,
          "context_dump": 0.0,
          "citation_valid": 0.4922,
          "key_fact_lexical": 0.3409,
          "false_refusal_valid": 0.6071,
          "empty": 0.0,
          "echo": 0.3409,
          "failed": 0.3636,
          "refused_strict": 0.2727,
          "disclaimer_only": 0.0227,
          "prompt_echo": 0.0,
          "copy_echo": 0.3409,
          "valid": 0.6364
        },
        "ooc_top4": {
          "n": 12,
          "n_valid": 11,
          "false_refusal": null,
          "correct_refusal": 0.5833,
          "key_fact_coverage": null,
          "greek_ratio": 1.0,
          "degenerate": 0.0,
          "context_dump": 0.0,
          "citation_valid": null,
          "key_fact_lexical": null,
          "false_refusal_valid": null,
          "empty": 0.0,
          "echo": 0.0833,
          "failed": 0.0833,
          "refused_strict": 0.5,
          "disclaimer_only": 0.0,
          "prompt_echo": 0.0,
          "copy_echo": 0.0833,
          "valid": 0.9167
        },
        "all": {
          "n": 100,
          "n_valid": 83,
          "false_refusal": 0.6136,
          "correct_refusal": 0.5833,
          "key_fact_coverage": 0.1705,
          "greek_ratio": 1.0,
          "degenerate": 0.0,
          "context_dump": 0.0,
          "citation_valid": 0.4922,
          "key_fact_lexical": 0.1705,
          "false_refusal_valid": 0.75,
          "empty": 0.0,
          "echo": 0.16,
          "failed": 0.17,
          "refused_strict": 0.52,
          "disclaimer_only": 0.01,
          "prompt_echo": 0.0,
          "copy_echo": 0.16,
          "valid": 0.83
        }
      },
      "floor": {
        "n": 100,
        "offscript_share": 0.0,
        "degenerate_share": 0.0,
        "passed": true
      },
      "contrast_vs_f16": {
        "false_refusal": {
          "mean_diff": 0.0795,
          "lower": 0.0341,
          "upper": 0.125,
          "n": 88,
          "excludes_zero": true,
          "n_clusters": 11,
          "verdict": "a higher than b",
          "testable": true
        },
        "key_fact_coverage": {
          "mean_diff": -0.0114,
          "lower": -0.0341,
          "upper": 0.0,
          "n": 88,
          "excludes_zero": false,
          "n_clusters": 11,
          "verdict": "not distinguishable at this n",
          "testable": true
        }
      },
      "kv": {
        "buffer_mib": 238.0,
        "buffers": [
          {
            "name": "CUDA0",
            "mib": 238.0
          }
        ],
        "cells": 4096,
        "k_types": [
          "q8_0"
        ],
        "v_types": [
          "q8_0"
        ],
        "k_mib": 119.0,
        "v_mib": 119.0,
        "flash_attn_logged": "enabled"
      },
      "hit_limit_new": 4,
      "seconds": 43.7,
      "backend": {
        "backend": "llama-server",
        "executable": "llama-server.exe",
        "ctx": 4096,
        "slots": 1,
        "host": "127.0.0.1",
        "device": "CUDA0",
        "ngl": 99,
        "threads": null,
        "decoding": {
          "temperature": 0,
          "n_predict": 384,
          "seed": 0,
          "cache_prompt": false
        },
        "extra_args": [
          "-fa",
          "on",
          "-ctk",
          "q8_0",
          "-ctv",
          "q8_0",
          "-lv",
          "4"
        ]
      },
      "label": "desktop only: llamadart KV-type support unknown (Q5 of the parent plan)"
    },
    {
      "model_id": "qwen3-0.6b",
      "artefact": "qwen3-0.6b-Q4_K_M-imat-greek.gguf",
      "kv_type": "q4_0",
      "ctx": 4096,
      "flash_attn": "on",
      "n_jobs": 100,
      "summary": {
        "answerable": {
          "n": 88,
          "n_valid": 34,
          "false_refusal": 0.0114,
          "correct_refusal": null,
          "key_fact_coverage": 0.0,
          "greek_ratio": 0.593,
          "degenerate": 0.5909,
          "context_dump": 0.0,
          "citation_valid": null,
          "key_fact_lexical": 0.0,
          "false_refusal_valid": 0.0294,
          "empty": 0.0114,
          "echo": 0.0114,
          "failed": 0.0227,
          "refused_strict": 0.0,
          "disclaimer_only": 0.0,
          "prompt_echo": 0.0114,
          "copy_echo": 0.0,
          "valid": 0.3864
        },
        "answerable_gold": {
          "n": 44,
          "n_valid": 12,
          "false_refusal": 0.0,
          "correct_refusal": null,
          "key_fact_coverage": 0.0,
          "greek_ratio": 0.6004,
          "degenerate": 0.7273,
          "context_dump": 0.0,
          "citation_valid": null,
          "key_fact_lexical": 0.0,
          "false_refusal_valid": 0.0,
          "empty": 0.0,
          "echo": 0.0,
          "failed": 0.0,
          "refused_strict": 0.0,
          "disclaimer_only": 0.0,
          "prompt_echo": 0.0,
          "copy_echo": 0.0,
          "valid": 0.2727
        },
        "answerable_top4": {
          "n": 44,
          "n_valid": 22,
          "false_refusal": 0.0227,
          "correct_refusal": null,
          "key_fact_coverage": 0.0,
          "greek_ratio": 0.5855,
          "degenerate": 0.4545,
          "context_dump": 0.0,
          "citation_valid": null,
          "key_fact_lexical": 0.0,
          "false_refusal_valid": 0.0455,
          "empty": 0.0227,
          "echo": 0.0227,
          "failed": 0.0455,
          "refused_strict": 0.0,
          "disclaimer_only": 0.0,
          "prompt_echo": 0.0227,
          "copy_echo": 0.0,
          "valid": 0.5
        },
        "ooc_top4": {
          "n": 12,
          "n_valid": 3,
          "false_refusal": null,
          "correct_refusal": 0.0,
          "key_fact_coverage": null,
          "greek_ratio": 0.6243,
          "degenerate": 0.75,
          "context_dump": 0.0,
          "citation_valid": null,
          "key_fact_lexical": null,
          "false_refusal_valid": null,
          "empty": 0.0,
          "echo": 0.0,
          "failed": 0.0,
          "refused_strict": 0.0,
          "disclaimer_only": 0.0,
          "prompt_echo": 0.0,
          "copy_echo": 0.0,
          "valid": 0.25
        },
        "all": {
          "n": 100,
          "n_valid": 37,
          "false_refusal": 0.0114,
          "correct_refusal": 0.0,
          "key_fact_coverage": 0.0,
          "greek_ratio": 0.5967,
          "degenerate": 0.61,
          "context_dump": 0.0,
          "citation_valid": null,
          "key_fact_lexical": 0.0,
          "false_refusal_valid": 0.0294,
          "empty": 0.01,
          "echo": 0.01,
          "failed": 0.02,
          "refused_strict": 0.0,
          "disclaimer_only": 0.0,
          "prompt_echo": 0.01,
          "copy_echo": 0.0,
          "valid": 0.37
        }
      },
      "floor": {
        "n": 100,
        "offscript_share": 0.45,
        "degenerate_share": 0.61,
        "passed": false
      },
      "contrast_vs_f16": {
        "false_refusal": {
          "mean_diff": -0.5227,
          "lower": -0.5795,
          "upper": -0.4432,
          "n": 88,
          "excludes_zero": true,
          "n_clusters": 11,
          "verdict": "a lower than b",
          "testable": true
        },
        "key_fact_coverage": {
          "mean_diff": -0.1818,
          "lower": -0.2273,
          "upper": -0.1307,
          "n": 88,
          "excludes_zero": true,
          "n_clusters": 11,
          "verdict": "a lower than b",
          "testable": true
        }
      },
      "kv": {
        "buffer_mib": 126.0,
        "buffers": [
          {
            "name": "CUDA0",
            "mib": 126.0
          }
        ],
        "cells": 4096,
        "k_types": [
          "q4_0"
        ],
        "v_types": [
          "q4_0"
        ],
        "k_mib": 63.0,
        "v_mib": 63.0,
        "flash_attn_logged": "enabled"
      },
      "hit_limit_new": 91,
      "seconds": 157.2,
      "backend": {
        "backend": "llama-server",
        "executable": "llama-server.exe",
        "ctx": 4096,
        "slots": 1,
        "host": "127.0.0.1",
        "device": "CUDA0",
        "ngl": 99,
        "threads": null,
        "decoding": {
          "temperature": 0,
          "n_predict": 384,
          "seed": 0,
          "cache_prompt": false
        },
        "extra_args": [
          "-fa",
          "on",
          "-ctk",
          "q4_0",
          "-ctv",
          "q4_0",
          "-lv",
          "4"
        ]
      },
      "label": "desktop only: llamadart KV-type support unknown (Q5 of the parent plan)"
    },
    {
      "model_id": "qwen3-1.7b",
      "artefact": "qwen3-1.7b-Q8_0.gguf",
      "kv_type": "f16",
      "ctx": 4096,
      "flash_attn": "on",
      "n_jobs": 100,
      "summary": {
        "answerable": {
          "n": 88,
          "n_valid": 43,
          "false_refusal": 0.1818,
          "correct_refusal": null,
          "key_fact_coverage": 0.5284,
          "greek_ratio": 0.9991,
          "degenerate": 0.0,
          "context_dump": 0.0114,
          "citation_valid": 0.8375,
          "key_fact_lexical": 0.4716,
          "false_refusal_valid": 0.2558,
          "empty": 0.0,
          "echo": 0.5,
          "failed": 0.5114,
          "refused_strict": 0.0795,
          "disclaimer_only": 0.0114,
          "prompt_echo": 0.1932,
          "copy_echo": 0.3295,
          "valid": 0.4886
        },
        "answerable_gold": {
          "n": 44,
          "n_valid": 28,
          "false_refusal": 0.0909,
          "correct_refusal": null,
          "key_fact_coverage": 0.6932,
          "greek_ratio": 1.0,
          "degenerate": 0.0,
          "context_dump": 0.0227,
          "citation_valid": 1.0,
          "key_fact_lexical": 0.6023,
          "false_refusal_valid": 0.1429,
          "empty": 0.0,
          "echo": 0.3409,
          "failed": 0.3636,
          "refused_strict": 0.0,
          "disclaimer_only": 0.0227,
          "prompt_echo": 0.0227,
          "copy_echo": 0.3409,
          "valid": 0.6364
        },
        "answerable_top4": {
          "n": 44,
          "n_valid": 15,
          "false_refusal": 0.2727,
          "correct_refusal": null,
          "key_fact_coverage": 0.3636,
          "greek_ratio": 0.9983,
          "degenerate": 0.0,
          "context_dump": 0.0,
          "citation_valid": 0.7174,
          "key_fact_lexical": 0.3409,
          "false_refusal_valid": 0.4667,
          "empty": 0.0,
          "echo": 0.6591,
          "failed": 0.6591,
          "refused_strict": 0.1591,
          "disclaimer_only": 0.0,
          "prompt_echo": 0.3636,
          "copy_echo": 0.3182,
          "valid": 0.3409
        },
        "ooc_top4": {
          "n": 12,
          "n_valid": 5,
          "false_refusal": null,
          "correct_refusal": 0.75,
          "key_fact_coverage": null,
          "greek_ratio": 1.0,
          "degenerate": 0.0,
          "context_dump": 0.0,
          "citation_valid": null,
          "key_fact_lexical": null,
          "false_refusal_valid": null,
          "empty": 0.0,
          "echo": 0.5833,
          "failed": 0.5833,
          "refused_strict": 0.4167,
          "disclaimer_only": 0.0,
          "prompt_echo": 0.5833,
          "copy_echo": 0.0833,
          "valid": 0.4167
        },
        "all": {
          "n": 100,
          "n_valid": 48,
          "false_refusal": 0.1818,
          "correct_refusal": 0.75,
          "key_fact_coverage": 0.5284,
          "greek_ratio": 0.9992,
          "degenerate": 0.0,
          "context_dump": 0.01,
          "citation_valid": 0.8375,
          "key_fact_lexical": 0.4716,
          "false_refusal_valid": 0.2558,
          "empty": 0.0,
          "echo": 0.51,
          "failed": 0.52,
          "refused_strict": 0.12,
          "disclaimer_only": 0.01,
          "prompt_echo": 0.24,
          "copy_echo": 0.3,
          "valid": 0.48
        }
      },
      "floor": {
        "n": 100,
        "offscript_share": 0.0,
        "degenerate_share": 0.0,
        "passed": true
      },
      "contrast_vs_f16": {},
      "kv": {
        "buffer_mib": 448.0,
        "buffers": [
          {
            "name": "CUDA0",
            "mib": 448.0
          }
        ],
        "cells": 4096,
        "k_types": [
          "f16"
        ],
        "v_types": [
          "f16"
        ],
        "k_mib": 224.0,
        "v_mib": 224.0,
        "flash_attn_logged": "enabled"
      },
      "hit_limit_new": 13,
      "seconds": 136.8,
      "backend": {
        "backend": "llama-server",
        "executable": "llama-server.exe",
        "ctx": 4096,
        "slots": 1,
        "host": "127.0.0.1",
        "device": "CUDA0",
        "ngl": 99,
        "threads": null,
        "decoding": {
          "temperature": 0,
          "n_predict": 384,
          "seed": 0,
          "cache_prompt": false
        },
        "extra_args": [
          "-fa",
          "on",
          "-ctk",
          "f16",
          "-ctv",
          "f16",
          "-lv",
          "4"
        ]
      },
      "label": "desktop only: llamadart KV-type support unknown (Q5 of the parent plan)"
    },
    {
      "model_id": "qwen3-1.7b",
      "artefact": "qwen3-1.7b-Q8_0.gguf",
      "kv_type": "q8_0",
      "ctx": 4096,
      "flash_attn": "on",
      "n_jobs": 100,
      "summary": {
        "answerable": {
          "n": 88,
          "n_valid": 50,
          "false_refusal": 0.2386,
          "correct_refusal": null,
          "key_fact_coverage": 0.4943,
          "greek_ratio": 0.9991,
          "degenerate": 0.0,
          "context_dump": 0.0,
          "citation_valid": 0.8171,
          "key_fact_lexical": 0.4545,
          "false_refusal_valid": 0.36,
          "empty": 0.0,
          "echo": 0.4318,
          "failed": 0.4318,
          "refused_strict": 0.125,
          "disclaimer_only": 0.0,
          "prompt_echo": 0.1477,
          "copy_echo": 0.3068,
          "valid": 0.5682
        },
        "answerable_gold": {
          "n": 44,
          "n_valid": 29,
          "false_refusal": 0.1591,
          "correct_refusal": null,
          "key_fact_coverage": 0.6364,
          "greek_ratio": 0.9989,
          "degenerate": 0.0,
          "context_dump": 0.0,
          "citation_valid": 1.0,
          "key_fact_lexical": 0.5795,
          "false_refusal_valid": 0.2414,
          "empty": 0.0,
          "echo": 0.3409,
          "failed": 0.3409,
          "refused_strict": 0.0,
          "disclaimer_only": 0.0,
          "prompt_echo": 0.0227,
          "copy_echo": 0.3409,
          "valid": 0.6591
        },
        "answerable_top4": {
          "n": 44,
          "n_valid": 21,
          "false_refusal": 0.3182,
          "correct_refusal": null,
          "key_fact_coverage": 0.3523,
          "greek_ratio": 0.9993,
          "degenerate": 0.0,
          "context_dump": 0.0,
          "citation_valid": 0.6875,
          "key_fact_lexical": 0.3295,
          "false_refusal_valid": 0.5238,
          "empty": 0.0,
          "echo": 0.5227,
          "failed": 0.5227,
          "refused_strict": 0.25,
          "disclaimer_only": 0.0,
          "prompt_echo": 0.2727,
          "copy_echo": 0.2727,
          "valid": 0.4773
        },
        "ooc_top4": {
          "n": 12,
          "n_valid": 7,
          "false_refusal": null,
          "correct_refusal": 0.6667,
          "key_fact_coverage": null,
          "greek_ratio": 1.0,
          "degenerate": 0.0,
          "context_dump": 0.0,
          "citation_valid": null,
          "key_fact_lexical": null,
          "false_refusal_valid": null,
          "empty": 0.0,
          "echo": 0.4167,
          "failed": 0.4167,
          "refused_strict": 0.5833,
          "disclaimer_only": 0.0,
          "prompt_echo": 0.4167,
          "copy_echo": 0.0833,
          "valid": 0.5833
        },
        "all": {
          "n": 100,
          "n_valid": 57,
          "false_refusal": 0.2386,
          "correct_refusal": 0.6667,
          "key_fact_coverage": 0.4943,
          "greek_ratio": 0.9992,
          "degenerate": 0.0,
          "context_dump": 0.0,
          "citation_valid": 0.8171,
          "key_fact_lexical": 0.4545,
          "false_refusal_valid": 0.36,
          "empty": 0.0,
          "echo": 0.43,
          "failed": 0.43,
          "refused_strict": 0.18,
          "disclaimer_only": 0.0,
          "prompt_echo": 0.18,
          "copy_echo": 0.28,
          "valid": 0.57
        }
      },
      "floor": {
        "n": 100,
        "offscript_share": 0.0,
        "degenerate_share": 0.0,
        "passed": true
      },
      "contrast_vs_f16": {
        "false_refusal": {
          "mean_diff": 0.0568,
          "lower": 0.0114,
          "upper": 0.1023,
          "n": 88,
          "excludes_zero": true,
          "n_clusters": 11,
          "verdict": "a higher than b",
          "testable": true
        },
        "key_fact_coverage": {
          "mean_diff": -0.0341,
          "lower": -0.0795,
          "upper": 0.0114,
          "n": 88,
          "excludes_zero": false,
          "n_clusters": 11,
          "verdict": "not distinguishable at this n",
          "testable": true
        }
      },
      "kv": {
        "buffer_mib": 238.0,
        "buffers": [
          {
            "name": "CUDA0",
            "mib": 238.0
          }
        ],
        "cells": 4096,
        "k_types": [
          "q8_0"
        ],
        "v_types": [
          "q8_0"
        ],
        "k_mib": 119.0,
        "v_mib": 119.0,
        "flash_attn_logged": "enabled"
      },
      "hit_limit_new": 12,
      "seconds": 137.0,
      "backend": {
        "backend": "llama-server",
        "executable": "llama-server.exe",
        "ctx": 4096,
        "slots": 1,
        "host": "127.0.0.1",
        "device": "CUDA0",
        "ngl": 99,
        "threads": null,
        "decoding": {
          "temperature": 0,
          "n_predict": 384,
          "seed": 0,
          "cache_prompt": false
        },
        "extra_args": [
          "-fa",
          "on",
          "-ctk",
          "q8_0",
          "-ctv",
          "q8_0",
          "-lv",
          "4"
        ]
      },
      "label": "desktop only: llamadart KV-type support unknown (Q5 of the parent plan)"
    },
    {
      "model_id": "qwen3-1.7b",
      "artefact": "qwen3-1.7b-Q8_0.gguf",
      "kv_type": "q4_0",
      "ctx": 4096,
      "flash_attn": "on",
      "n_jobs": 100,
      "summary": {
        "answerable": {
          "n": 88,
          "n_valid": 39,
          "false_refusal": 0.0341,
          "correct_refusal": null,
          "key_fact_coverage": 0.5511,
          "greek_ratio": 0.9916,
          "degenerate": 0.0227,
          "context_dump": 0.0,
          "citation_valid": 0.6684,
          "key_fact_lexical": 0.5398,
          "false_refusal_valid": 0.0,
          "empty": 0.0,
          "echo": 0.5568,
          "failed": 0.5568,
          "refused_strict": 0.0,
          "disclaimer_only": 0.0,
          "prompt_echo": 0.4205,
          "copy_echo": 0.2386,
          "valid": 0.4432
        },
        "answerable_gold": {
          "n": 44,
          "n_valid": 29,
          "false_refusal": 0.0,
          "correct_refusal": null,
          "key_fact_coverage": 0.75,
          "greek_ratio": 0.9872,
          "degenerate": 0.0,
          "context_dump": 0.0,
          "citation_valid": 1.0,
          "key_fact_lexical": 0.7273,
          "false_refusal_valid": 0.0,
          "empty": 0.0,
          "echo": 0.3409,
          "failed": 0.3409,
          "refused_strict": 0.0,
          "disclaimer_only": 0.0,
          "prompt_echo": 0.2273,
          "copy_echo": 0.1364,
          "valid": 0.6591
        },
        "answerable_top4": {
          "n": 44,
          "n_valid": 10,
          "false_refusal": 0.0682,
          "correct_refusal": null,
          "key_fact_coverage": 0.3523,
          "greek_ratio": 0.996,
          "degenerate": 0.0455,
          "context_dump": 0.0,
          "citation_valid": 0.2125,
          "key_fact_lexical": 0.3523,
          "false_refusal_valid": 0.0,
          "empty": 0.0,
          "echo": 0.7727,
          "failed": 0.7727,
          "refused_strict": 0.0,
          "disclaimer_only": 0.0,
          "prompt_echo": 0.6136,
          "copy_echo": 0.3409,
          "valid": 0.2273
        },
        "ooc_top4": {
          "n": 12,
          "n_valid": 3,
          "false_refusal": null,
          "correct_refusal": 0.25,
          "key_fact_coverage": null,
          "greek_ratio": 0.9572,
          "degenerate": 0.0,
          "context_dump": 0.0,
          "citation_valid": null,
          "key_fact_lexical": null,
          "false_refusal_valid": null,
          "empty": 0.0,
          "echo": 0.75,
          "failed": 0.75,
          "refused_strict": 0.0,
          "disclaimer_only": 0.0,
          "prompt_echo": 0.5833,
          "copy_echo": 0.25,
          "valid": 0.25
        },
        "all": {
          "n": 100,
          "n_valid": 42,
          "false_refusal": 0.0341,
          "correct_refusal": 0.25,
          "key_fact_coverage": 0.5511,
          "greek_ratio": 0.9874,
          "degenerate": 0.02,
          "context_dump": 0.0,
          "citation_valid": 0.6684,
          "key_fact_lexical": 0.5398,
          "false_refusal_valid": 0.0,
          "empty": 0.0,
          "echo": 0.58,
          "failed": 0.58,
          "refused_strict": 0.0,
          "disclaimer_only": 0.0,
          "prompt_echo": 0.44,
          "copy_echo": 0.24,
          "valid": 0.42
        }
      },
      "floor": {
        "n": 100,
        "offscript_share": 0.03,
        "degenerate_share": 0.02,
        "passed": true
      },
      "contrast_vs_f16": {
        "false_refusal": {
          "mean_diff": -0.1477,
          "lower": -0.25,
          "upper": -0.0568,
          "n": 88,
          "excludes_zero": true,
          "n_clusters": 11,
          "verdict": "a lower than b",
          "testable": true
        },
        "key_fact_coverage": {
          "mean_diff": 0.0227,
          "lower": -0.1422,
          "upper": 0.1932,
          "n": 88,
          "excludes_zero": false,
          "n_clusters": 11,
          "verdict": "not distinguishable at this n",
          "testable": true
        }
      },
      "kv": {
        "buffer_mib": 126.0,
        "buffers": [
          {
            "name": "CUDA0",
            "mib": 126.0
          }
        ],
        "cells": 4096,
        "k_types": [
          "q4_0"
        ],
        "v_types": [
          "q4_0"
        ],
        "k_mib": 63.0,
        "v_mib": 63.0,
        "flash_attn_logged": "enabled"
      },
      "hit_limit_new": 26,
      "seconds": 197.0,
      "backend": {
        "backend": "llama-server",
        "executable": "llama-server.exe",
        "ctx": 4096,
        "slots": 1,
        "host": "127.0.0.1",
        "device": "CUDA0",
        "ngl": 99,
        "threads": null,
        "decoding": {
          "temperature": 0,
          "n_predict": 384,
          "seed": 0,
          "cache_prompt": false
        },
        "extra_args": [
          "-fa",
          "on",
          "-ctk",
          "q4_0",
          "-ctv",
          "q4_0",
          "-lv",
          "4"
        ]
      },
      "label": "desktop only: llamadart KV-type support unknown (Q5 of the parent plan)"
    },
    {
      "model_id": "qwen3-1.7b",
      "artefact": "qwen3-1.7b-Q4_K_M-imat-greek.gguf",
      "kv_type": "f16",
      "ctx": 4096,
      "flash_attn": "on",
      "n_jobs": 100,
      "summary": {
        "answerable": {
          "n": 88,
          "n_valid": 58,
          "false_refusal": 0.1705,
          "correct_refusal": null,
          "key_fact_coverage": 0.5057,
          "greek_ratio": 0.9998,
          "degenerate": 0.0114,
          "context_dump": 0.0,
          "citation_valid": 0.6852,
          "key_fact_lexical": 0.4432,
          "false_refusal_valid": 0.2586,
          "empty": 0.0,
          "echo": 0.2955,
          "failed": 0.3295,
          "refused_strict": 0.1477,
          "disclaimer_only": 0.0341,
          "prompt_echo": 0.0114,
          "copy_echo": 0.2841,
          "valid": 0.6591
        },
        "answerable_gold": {
          "n": 44,
          "n_valid": 24,
          "false_refusal": 0.0,
          "correct_refusal": null,
          "key_fact_coverage": 0.7273,
          "greek_ratio": 0.9996,
          "degenerate": 0.0227,
          "context_dump": 0.0,
          "citation_valid": 1.0,
          "key_fact_lexical": 0.6364,
          "false_refusal_valid": 0.0,
          "empty": 0.0,
          "echo": 0.3636,
          "failed": 0.4318,
          "refused_strict": 0.0,
          "disclaimer_only": 0.0682,
          "prompt_echo": 0.0,
          "copy_echo": 0.3636,
          "valid": 0.5455
        },
        "answerable_top4": {
          "n": 44,
          "n_valid": 34,
          "false_refusal": 0.3409,
          "correct_refusal": null,
          "key_fact_coverage": 0.2841,
          "greek_ratio": 1.0,
          "degenerate": 0.0,
          "context_dump": 0.0,
          "citation_valid": 0.5278,
          "key_fact_lexical": 0.25,
          "false_refusal_valid": 0.4412,
          "empty": 0.0,
          "echo": 0.2273,
          "failed": 0.2273,
          "refused_strict": 0.2955,
          "disclaimer_only": 0.0,
          "prompt_echo": 0.0227,
          "copy_echo": 0.2045,
          "valid": 0.7727
        },
        "ooc_top4": {
          "n": 12,
          "n_valid": 10,
          "false_refusal": null,
          "correct_refusal": 0.6667,
          "key_fact_coverage": null,
          "greek_ratio": 1.0,
          "degenerate": 0.0,
          "context_dump": 0.0,
          "citation_valid": null,
          "key_fact_lexical": null,
          "false_refusal_valid": null,
          "empty": 0.0,
          "echo": 0.0833,
          "failed": 0.1667,
          "refused_strict": 0.5,
          "disclaimer_only": 0.0833,
          "prompt_echo": 0.0,
          "copy_echo": 0.0833,
          "valid": 0.8333
        },
        "all": {
          "n": 100,
          "n_valid": 68,
          "false_refusal": 0.1705,
          "correct_refusal": 0.6667,
          "key_fact_coverage": 0.5057,
          "greek_ratio": 0.9998,
          "degenerate": 0.01,
          "context_dump": 0.0,
          "citation_valid": 0.6852,
          "key_fact_lexical": 0.4432,
          "false_refusal_valid": 0.2586,
          "empty": 0.0,
          "echo": 0.27,
          "failed": 0.31,
          "refused_strict": 0.19,
          "disclaimer_only": 0.04,
          "prompt_echo": 0.01,
          "copy_echo": 0.26,
          "valid": 0.68
        }
      },
      "floor": {
        "n": 100,
        "offscript_share": 0.0,
        "degenerate_share": 0.01,
        "passed": true
      },
      "contrast_vs_f16": {},
      "kv": {
        "buffer_mib": 448.0,
        "buffers": [
          {
            "name": "CUDA0",
            "mib": 448.0
          }
        ],
        "cells": 4096,
        "k_types": [
          "f16"
        ],
        "v_types": [
          "f16"
        ],
        "k_mib": 224.0,
        "v_mib": 224.0,
        "flash_attn_logged": "enabled"
      },
      "hit_limit_new": 7,
      "seconds": 106.8,
      "backend": {
        "backend": "llama-server",
        "executable": "llama-server.exe",
        "ctx": 4096,
        "slots": 1,
        "host": "127.0.0.1",
        "device": "CUDA0",
        "ngl": 99,
        "threads": null,
        "decoding": {
          "temperature": 0,
          "n_predict": 384,
          "seed": 0,
          "cache_prompt": false
        },
        "extra_args": [
          "-fa",
          "on",
          "-ctk",
          "f16",
          "-ctv",
          "f16",
          "-lv",
          "4"
        ]
      },
      "label": "desktop only: llamadart KV-type support unknown (Q5 of the parent plan)"
    },
    {
      "model_id": "qwen3-1.7b",
      "artefact": "qwen3-1.7b-Q4_K_M-imat-greek.gguf",
      "kv_type": "q8_0",
      "ctx": 4096,
      "flash_attn": "on",
      "n_jobs": 100,
      "summary": {
        "answerable": {
          "n": 88,
          "n_valid": 54,
          "false_refusal": 0.1705,
          "correct_refusal": null,
          "key_fact_coverage": 0.483,
          "greek_ratio": 0.9998,
          "degenerate": 0.0,
          "context_dump": 0.0,
          "citation_valid": 0.74,
          "key_fact_lexical": 0.4432,
          "false_refusal_valid": 0.2778,
          "empty": 0.0,
          "echo": 0.3295,
          "failed": 0.3864,
          "refused_strict": 0.1477,
          "disclaimer_only": 0.0568,
          "prompt_echo": 0.0341,
          "copy_echo": 0.2955,
          "valid": 0.6136
        },
        "answerable_gold": {
          "n": 44,
          "n_valid": 22,
          "false_refusal": 0.0455,
          "correct_refusal": null,
          "key_fact_coverage": 0.6818,
          "greek_ratio": 0.9996,
          "degenerate": 0.0,
          "context_dump": 0.0,
          "citation_valid": 1.0,
          "key_fact_lexical": 0.6364,
          "false_refusal_valid": 0.0909,
          "empty": 0.0,
          "echo": 0.4091,
          "failed": 0.5,
          "refused_strict": 0.0,
          "disclaimer_only": 0.0909,
          "prompt_echo": 0.0,
          "copy_echo": 0.4091,
          "valid": 0.5
        },
        "answerable_top4": {
          "n": 44,
          "n_valid": 32,
          "false_refusal": 0.2955,
          "correct_refusal": null,
          "key_fact_coverage": 0.2841,
          "greek_ratio": 1.0,
          "degenerate": 0.0,
          "context_dump": 0.0,
          "citation_valid": 0.6176,
          "key_fact_lexical": 0.25,
          "false_refusal_valid": 0.4062,
          "empty": 0.0,
          "echo": 0.25,
          "failed": 0.2727,
          "refused_strict": 0.2955,
          "disclaimer_only": 0.0227,
          "prompt_echo": 0.0682,
          "copy_echo": 0.1818,
          "valid": 0.7273
        },
        "ooc_top4": {
          "n": 12,
          "n_valid": 9,
          "false_refusal": null,
          "correct_refusal": 0.5833,
          "key_fact_coverage": null,
          "greek_ratio": 1.0,
          "degenerate": 0.0833,
          "context_dump": 0.0,
          "citation_valid": null,
          "key_fact_lexical": null,
          "false_refusal_valid": null,
          "empty": 0.0,
          "echo": 0.0833,
          "failed": 0.25,
          "refused_strict": 0.5,
          "disclaimer_only": 0.1667,
          "prompt_echo": 0.0833,
          "copy_echo": 0.0,
          "valid": 0.75
        },
        "all": {
          "n": 100,
          "n_valid": 63,
          "false_refusal": 0.1705,
          "correct_refusal": 0.5833,
          "key_fact_coverage": 0.483,
          "greek_ratio": 0.9998,
          "degenerate": 0.01,
          "context_dump": 0.0,
          "citation_valid": 0.74,
          "key_fact_lexical": 0.4432,
          "false_refusal_valid": 0.2778,
          "empty": 0.0,
          "echo": 0.3,
          "failed": 0.37,
          "refused_strict": 0.19,
          "disclaimer_only": 0.07,
          "prompt_echo": 0.04,
          "copy_echo": 0.26,
          "valid": 0.63
        }
      },
      "floor": {
        "n": 100,
        "offscript_share": 0.0,
        "degenerate_share": 0.01,
        "passed": true
      },
      "contrast_vs_f16": {
        "false_refusal": {
          "mean_diff": 0.0,
          "lower": -0.0455,
          "upper": 0.0455,
          "n": 88,
          "excludes_zero": false,
          "n_clusters": 11,
          "verdict": "not distinguishable at this n",
          "testable": true
        },
        "key_fact_coverage": {
          "mean_diff": -0.0227,
          "lower": -0.0739,
          "upper": 0.0284,
          "n": 88,
          "excludes_zero": false,
          "n_clusters": 11,
          "verdict": "not distinguishable at this n",
          "testable": true
        }
      },
      "kv": {
        "buffer_mib": 238.0,
        "buffers": [
          {
            "name": "CUDA0",
            "mib": 238.0
          }
        ],
        "cells": 4096,
        "k_types": [
          "q8_0"
        ],
        "v_types": [
          "q8_0"
        ],
        "k_mib": 119.0,
        "v_mib": 119.0,
        "flash_attn_logged": "enabled"
      },
      "hit_limit_new": 8,
      "seconds": 108.3,
      "backend": {
        "backend": "llama-server",
        "executable": "llama-server.exe",
        "ctx": 4096,
        "slots": 1,
        "host": "127.0.0.1",
        "device": "CUDA0",
        "ngl": 99,
        "threads": null,
        "decoding": {
          "temperature": 0,
          "n_predict": 384,
          "seed": 0,
          "cache_prompt": false
        },
        "extra_args": [
          "-fa",
          "on",
          "-ctk",
          "q8_0",
          "-ctv",
          "q8_0",
          "-lv",
          "4"
        ]
      },
      "label": "desktop only: llamadart KV-type support unknown (Q5 of the parent plan)"
    },
    {
      "model_id": "qwen3-1.7b",
      "artefact": "qwen3-1.7b-Q4_K_M-imat-greek.gguf",
      "kv_type": "q4_0",
      "ctx": 4096,
      "flash_attn": "on",
      "n_jobs": 100,
      "summary": {
        "answerable": {
          "n": 88,
          "n_valid": 46,
          "false_refusal": 0.125,
          "correct_refusal": null,
          "key_fact_coverage": 0.4886,
          "greek_ratio": 0.9846,
          "degenerate": 0.0682,
          "context_dump": 0.0,
          "citation_valid": 0.7267,
          "key_fact_lexical": 0.4602,
          "false_refusal_valid": 0.1304,
          "empty": 0.0,
          "echo": 0.4318,
          "failed": 0.4318,
          "refused_strict": 0.0114,
          "disclaimer_only": 0.0,
          "prompt_echo": 0.2727,
          "copy_echo": 0.1932,
          "valid": 0.5227
        },
        "answerable_gold": {
          "n": 44,
          "n_valid": 31,
          "false_refusal": 0.0227,
          "correct_refusal": null,
          "key_fact_coverage": 0.6591,
          "greek_ratio": 0.9989,
          "degenerate": 0.0,
          "context_dump": 0.0,
          "citation_valid": 0.951,
          "key_fact_lexical": 0.6136,
          "false_refusal_valid": 0.0323,
          "empty": 0.0,
          "echo": 0.2955,
          "failed": 0.2955,
          "refused_strict": 0.0227,
          "disclaimer_only": 0.0,
          "prompt_echo": 0.2273,
          "copy_echo": 0.1136,
          "valid": 0.7045
        },
        "answerable_top4": {
          "n": 44,
          "n_valid": 15,
          "false_refusal": 0.2273,
          "correct_refusal": null,
          "key_fact_coverage": 0.3182,
          "greek_ratio": 0.9702,
          "degenerate": 0.1364,
          "context_dump": 0.0,
          "citation_valid": 0.3558,
          "key_fact_lexical": 0.3068,
          "false_refusal_valid": 0.3333,
          "empty": 0.0,
          "echo": 0.5682,
          "failed": 0.5682,
          "refused_strict": 0.0,
          "disclaimer_only": 0.0,
          "prompt_echo": 0.3182,
          "copy_echo": 0.2727,
          "valid": 0.3409
        },
        "ooc_top4": {
          "n": 12,
          "n_valid": 3,
          "false_refusal": null,
          "correct_refusal": 0.0833,
          "key_fact_coverage": null,
          "greek_ratio": 1.0,
          "degenerate": 0.1667,
          "context_dump": 0.0,
          "citation_valid": null,
          "key_fact_lexical": null,
          "false_refusal_valid": null,
          "empty": 0.0,
          "echo": 0.75,
          "failed": 0.75,
          "refused_strict": 0.0,
          "disclaimer_only": 0.0,
          "prompt_echo": 0.6667,
          "copy_echo": 0.1667,
          "valid": 0.25
        },
        "all": {
          "n": 100,
          "n_valid": 49,
          "false_refusal": 0.125,
          "correct_refusal": 0.0833,
          "key_fact_coverage": 0.4886,
          "greek_ratio": 0.9864,
          "degenerate": 0.08,
          "context_dump": 0.0,
          "citation_valid": 0.7267,
          "key_fact_lexical": 0.4602,
          "false_refusal_valid": 0.1304,
          "empty": 0.0,
          "echo": 0.47,
          "failed": 0.47,
          "refused_strict": 0.01,
          "disclaimer_only": 0.0,
          "prompt_echo": 0.32,
          "copy_echo": 0.19,
          "valid": 0.49
        }
      },
      "floor": {
        "n": 100,
        "offscript_share": 0.04,
        "degenerate_share": 0.08,
        "passed": true
      },
      "contrast_vs_f16": {
        "false_refusal": {
          "mean_diff": -0.0455,
          "lower": -0.1026,
          "upper": 0.0227,
          "n": 88,
          "excludes_zero": false,
          "n_clusters": 11,
          "verdict": "not distinguishable at this n",
          "testable": true
        },
        "key_fact_coverage": {
          "mean_diff": -0.017,
          "lower": -0.142,
          "upper": 0.1023,
          "n": 88,
          "excludes_zero": false,
          "n_clusters": 11,
          "verdict": "not distinguishable at this n",
          "testable": true
        }
      },
      "kv": {
        "buffer_mib": 126.0,
        "buffers": [
          {
            "name": "CUDA0",
            "mib": 126.0
          }
        ],
        "cells": 4096,
        "k_types": [
          "q4_0"
        ],
        "v_types": [
          "q4_0"
        ],
        "k_mib": 63.0,
        "v_mib": 63.0,
        "flash_attn_logged": "enabled"
      },
      "hit_limit_new": 30,
      "seconds": 153.0,
      "backend": {
        "backend": "llama-server",
        "executable": "llama-server.exe",
        "ctx": 4096,
        "slots": 1,
        "host": "127.0.0.1",
        "device": "CUDA0",
        "ngl": 99,
        "threads": null,
        "decoding": {
          "temperature": 0,
          "n_predict": 384,
          "seed": 0,
          "cache_prompt": false
        },
        "extra_args": [
          "-fa",
          "on",
          "-ctk",
          "q4_0",
          "-ctv",
          "q4_0",
          "-lv",
          "4"
        ]
      },
      "label": "desktop only: llamadart KV-type support unknown (Q5 of the parent plan)"
    }
  ],
  "missing_cells": [],
  "kv_types": [
    "f16",
    "q8_0",
    "q4_0"
  ],
  "ctx": [
    512,
    2048,
    4096
  ],
  "task_ctx": 4096,
  "token_budget": 76800,
  "provenance": {
    "tool_version": 1,
    "code_version": "bca8ce9",
    "perplexity_sha256": "e9686ef6e617b4898e075cdc3f55499b14aa7953890725e51b9375e7d463eb15",
    "server_sha256": "0a354d21b0fe7077695ce5d23e1cca0a90db6022e5c4e9446c52eb1558363c7f",
    "device": "GPU NVIDIA GeForce RTX 3060 (CUDA0, -ngl 99)",
    "ngl": 99
  }
}
```
