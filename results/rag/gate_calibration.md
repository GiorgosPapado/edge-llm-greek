# Report (desktop proxy, not a phone measurement)

## Caveats

- DESKTOP PROXY, NOT A PHONE MEASUREMENT
- desktop proxy, not a phone measurement; INVENTED corpus; provisional threshold
- Passages and both question sets are invented by one author (data/eval/synthetic_retrieval, data/eval/out_of_corpus): optimistic, not real farmer language; 64 passages, 32 topic groups, so every interval is wide and the dev/test split has only ~26 test passages and ~13 test topic groups.
- Threshold and score are chosen on dev only; the test split evaluation is ledger-guarded (the ledger runs/test_ledger.jsonl is local and gitignored; its line hash is committed in results/rag/gate_calibration_ledger.txt). Distributions and descriptive AUCs use all items and nothing is chosen from them. Dev numbers are optimistic.
- In-corpus clusters are split by gold passage, so a topic pair can straddle dev/test (known limitation; a fix needs a new test split).
- Multiple comparisons: S2, S3 and S4 are each compared with S1 using an unadjusted 95% CI; with three comparisons the chance that at least one CI excludes 0 by luck is higher than 5%.
- FRR/FAR are descriptive of THIS invented test; real farmer questions are probably harder.
- The threshold is specific to this embedder, quantisation, corpus and query transform; it must not be reused for other corpora. Status stays 'provisional_synthetic' at best, never 'calibrated'.
- Single run, single seed (0), single desktop CPU; the phone's Dart tokenizer and ONNX build differ slightly from this run (int8 vs fp32 cosine parity 0.98-0.99 in embedder_study).
- Greeklish in-corpus questions are rule-generated (tools/make_greeklish_fixtures.py), informal Greek is rule-derived (tools/make_eval_variants.py); the four variants of one out-of-corpus question share a topic group.

## Metadata

| field | value |
|---|---|
| device | Windows laptop (Intel Core i5-11400H, NVIDIA RTX 3060 Laptop 6 GB, 24 GB RAM) |
| soc | Intel64 Family 6 Model 141 Stepping 1, GenuineIntel |
| os | Windows 11 (10.0.26200) |
| ram_gb | 23.77 |
| runtime | onnxruntime (CPUExecutionProvider) query encoder; torch fp32 passage index and reference |
| runtime_version | torch 2.15.0+cpu, onnxruntime 1.32.0, transformers 5.22.2, python 3.12.10 |
| model | intfloat/multilingual-e5-small |
| model_revision | multilingual-e5-small@614241f622f53c4eeff9890bdc4f31cfecc418b3 |
| quant | queries: onnx int8 (ORT dynamic QInt8); passages: torch fp32, fp32 index (as build_app_assets.py) |
| ctx | max_length 512 |
| threads | 4 |
| prompt_length | queries of 1-20 words, no generation |
| run_count | 1 run, seed 0, dev fraction 0.6, n_boot 2000 |
| date | 2026-12-04 |
| git_sha | 691489d-dirty |
| measurement_kind | desktop_proxy |
| corpus | data/eval/synthetic_retrieval passages (64, INVENTED) + data/eval/out_of_corpus (128, INVENTED) |
| n_questions | 552 |
| max_frr_target | 0.05 |
| n_boot | 2000 |
| licence_status | unverified |
| label | desktop proxy, not a phone measurement; INVENTED corpus; provisional threshold |
| data_snapshot_hash | de20bfe84d6f75901ce090a81471e367a2d8934fd24a8b04258bc0209e4b93f8 |
| source_results_file | gate_calibration.json |
| descriptive_sections_refreshed | 2026-12-04 |
| refresh_git_sha | 691489d-dirty |
| refresh_note | added false_accept_by_kind, at_shipped_threshold_all_items, recommendation, caveats; test section and all other numbers unchanged (no test evaluation) |

## Results

```json
{
  "pre_test": {
    "design": {
      "n_questions": 552,
      "n_dev": 330,
      "n_test": 222,
      "dev_fraction": 0.6,
      "seed": 0,
      "split": "dev/test by gold passage (answerable) and by topic group (out-of-corpus)",
      "n_dev_in": 254,
      "n_dev_out": 76,
      "max_frr_on_dev": 0.05,
      "operating_point_rule": "highest threshold with FRR <= max_frr on dev in-corpus (minimises dev FAR); PROVISIONAL, owner has not confirmed"
    },
    "distributions_all_items": {
      "S1": {
        "in": {
          "el": {
            "n": 128,
            "n_missing": 0,
            "min": 0.8189,
            "p5": 0.8443,
            "p25": 0.8633,
            "median": 0.88,
            "p75": 0.8963,
            "p95": 0.9116,
            "max": 0.9203
          },
          "el_informal": {
            "n": 128,
            "n_missing": 0,
            "min": 0.8022,
            "p5": 0.8236,
            "p25": 0.846,
            "median": 0.8598,
            "p75": 0.8767,
            "p95": 0.8943,
            "max": 0.9101
          },
          "en": {
            "n": 40,
            "n_missing": 0,
            "min": 0.7499,
            "p5": 0.7566,
            "p25": 0.773,
            "median": 0.7825,
            "p75": 0.7976,
            "p95": 0.8291,
            "max": 0.8396
          },
          "greeklish": {
            "n": 128,
            "n_missing": 0,
            "min": 0.8048,
            "p5": 0.8362,
            "p25": 0.8571,
            "median": 0.8764,
            "p75": 0.892,
            "p95": 0.9107,
            "max": 0.9194
          },
          "all": {
            "n": 424,
            "n_missing": 0,
            "min": 0.7499,
            "p5": 0.7836,
            "p25": 0.8486,
            "median": 0.8686,
            "p75": 0.8873,
            "p95": 0.9083,
            "max": 0.9203
          }
        },
        "out": {
          "el": {
            "n": 32,
            "n_missing": 0,
            "min": 0.7343,
            "p5": 0.7449,
            "p25": 0.7923,
            "median": 0.8048,
            "p75": 0.8157,
            "p95": 0.831,
            "max": 0.8411
          },
          "el_informal": {
            "n": 32,
            "n_missing": 0,
            "min": 0.7544,
            "p5": 0.7732,
            "p25": 0.8034,
            "median": 0.8133,
            "p75": 0.8227,
            "p95": 0.8342,
            "max": 0.8443
          },
          "en": {
            "n": 32,
            "n_missing": 0,
            "min": 0.6931,
            "p5": 0.6956,
            "p25": 0.7319,
            "median": 0.7546,
            "p75": 0.7665,
            "p95": 0.789,
            "max": 0.8276
          },
          "greeklish": {
            "n": 32,
            "n_missing": 0,
            "min": 0.7771,
            "p5": 0.7876,
            "p25": 0.7994,
            "median": 0.808,
            "p75": 0.8109,
            "p95": 0.8248,
            "max": 0.8402
          },
          "all": {
            "n": 128,
            "n_missing": 0,
            "min": 0.6931,
            "p5": 0.7252,
            "p25": 0.7703,
            "median": 0.8032,
            "p75": 0.8142,
            "p95": 0.8277,
            "max": 0.8443
          }
        }
      },
      "S2": {
        "in": {
          "el": {
            "n": 128,
            "n_missing": 0,
            "min": 0.0272,
            "p5": 0.0423,
            "p25": 0.062,
            "median": 0.0758,
            "p75": 0.0916,
            "p95": 0.1115,
            "max": 0.132
          },
          "el_informal": {
            "n": 128,
            "n_missing": 0,
            "min": 0.0138,
            "p5": 0.0229,
            "p25": 0.04,
            "median": 0.0521,
            "p75": 0.0681,
            "p95": 0.0846,
            "max": 0.1164
          },
          "en": {
            "n": 40,
            "n_missing": 0,
            "min": 0.0078,
            "p5": 0.015,
            "p25": 0.0261,
            "median": 0.0342,
            "p75": 0.0423,
            "p95": 0.0605,
            "max": 0.0737
          },
          "greeklish": {
            "n": 128,
            "n_missing": 0,
            "min": 0.0129,
            "p5": 0.0264,
            "p25": 0.0507,
            "median": 0.0687,
            "p75": 0.0842,
            "p95": 0.1032,
            "max": 0.1272
          },
          "all": {
            "n": 424,
            "n_missing": 0,
            "min": 0.0078,
            "p5": 0.0242,
            "p25": 0.043,
            "median": 0.0641,
            "p75": 0.079,
            "p95": 0.1035,
            "max": 0.132
          }
        },
        "out": {
          "el": {
            "n": 32,
            "n_missing": 0,
            "min": 0.0109,
            "p5": 0.0113,
            "p25": 0.017,
            "median": 0.021,
            "p75": 0.0264,
            "p95": 0.0389,
            "max": 0.045
          },
          "el_informal": {
            "n": 32,
            "n_missing": 0,
            "min": 0.0085,
            "p5": 0.0116,
            "p25": 0.0135,
            "median": 0.0167,
            "p75": 0.0213,
            "p95": 0.0293,
            "max": 0.036
          },
          "en": {
            "n": 32,
            "n_missing": 0,
            "min": 0.008,
            "p5": 0.0097,
            "p25": 0.0146,
            "median": 0.0197,
            "p75": 0.0228,
            "p95": 0.0312,
            "max": 0.0394
          },
          "greeklish": {
            "n": 32,
            "n_missing": 0,
            "min": 0.0105,
            "p5": 0.0116,
            "p25": 0.0138,
            "median": 0.0172,
            "p75": 0.0197,
            "p95": 0.0261,
            "max": 0.0347
          },
          "all": {
            "n": 128,
            "n_missing": 0,
            "min": 0.008,
            "p5": 0.0111,
            "p25": 0.0141,
            "median": 0.0188,
            "p75": 0.0228,
            "p95": 0.0354,
            "max": 0.045
          }
        }
      },
      "S3": {
        "in": {
          "el": {
            "n": 128,
            "n_missing": 0,
            "min": 2.5672,
            "p5": 2.9958,
            "p25": 3.7556,
            "median": 4.3013,
            "p75": 4.8659,
            "p95": 5.5852,
            "max": 6.2562
          },
          "el_informal": {
            "n": 128,
            "n_missing": 0,
            "min": 1.9275,
            "p5": 2.4292,
            "p25": 3.0879,
            "median": 3.6383,
            "p75": 4.2284,
            "p95": 5.1135,
            "max": 5.9503
          },
          "en": {
            "n": 40,
            "n_missing": 0,
            "min": 1.629,
            "p5": 1.8514,
            "p25": 2.2762,
            "median": 2.7385,
            "p75": 3.0623,
            "p95": 4.0039,
            "max": 4.3422
          },
          "greeklish": {
            "n": 128,
            "n_missing": 0,
            "min": 1.9038,
            "p5": 2.5949,
            "p25": 3.4338,
            "median": 4.2083,
            "p75": 4.718,
            "p95": 5.4018,
            "max": 6.0878
          },
          "all": {
            "n": 424,
            "n_missing": 0,
            "min": 1.629,
            "p5": 2.3972,
            "p25": 3.2594,
            "median": 3.9269,
            "p75": 4.592,
            "p95": 5.3658,
            "max": 6.2562
          }
        },
        "out": {
          "el": {
            "n": 32,
            "n_missing": 0,
            "min": 1.7055,
            "p5": 1.8485,
            "p25": 2.1416,
            "median": 2.2979,
            "p75": 2.6336,
            "p95": 3.2473,
            "max": 3.4348
          },
          "el_informal": {
            "n": 32,
            "n_missing": 0,
            "min": 1.7929,
            "p5": 1.8485,
            "p25": 2.0196,
            "median": 2.2144,
            "p75": 2.4735,
            "p95": 2.8977,
            "max": 3.1519
          },
          "en": {
            "n": 32,
            "n_missing": 0,
            "min": 1.5884,
            "p5": 1.7601,
            "p25": 1.9828,
            "median": 2.1824,
            "p75": 2.396,
            "p95": 2.7896,
            "max": 3.1417
          },
          "greeklish": {
            "n": 32,
            "n_missing": 0,
            "min": 1.7088,
            "p5": 1.9239,
            "p25": 2.0717,
            "median": 2.3213,
            "p75": 2.436,
            "p95": 2.7835,
            "max": 2.8335
          },
          "all": {
            "n": 128,
            "n_missing": 0,
            "min": 1.5884,
            "p5": 1.7945,
            "p25": 2.0536,
            "median": 2.2582,
            "p75": 2.5063,
            "p95": 2.9891,
            "max": 3.4348
          }
        }
      },
      "bm25": {
        "in": {
          "el": {
            "n": 128,
            "n_missing": 0,
            "min": 0.0,
            "p5": 4.0574,
            "p25": 7.5203,
            "median": 10.2534,
            "p75": 13.3089,
            "p95": 17.9232,
            "max": 23.7855
          },
          "el_informal": {
            "n": 128,
            "n_missing": 0,
            "min": 0.0,
            "p5": 4.0574,
            "p25": 7.5203,
            "median": 10.2534,
            "p75": 13.3089,
            "p95": 17.9232,
            "max": 23.7855
          },
          "en": {
            "n": 40,
            "n_missing": 0,
            "min": 0.0,
            "p5": 0.0,
            "p25": 0.0,
            "median": 0.0,
            "p75": 0.0,
            "p95": 0.0,
            "max": 0.0
          },
          "greeklish": {
            "n": 128,
            "n_missing": 0,
            "min": 0.0,
            "p5": 4.9592,
            "p25": 8.1942,
            "median": 11.0538,
            "p75": 13.7677,
            "p95": 17.9232,
            "max": 23.7855
          },
          "all": {
            "n": 424,
            "n_missing": 0,
            "min": 0.0,
            "p5": 0.0,
            "p25": 6.4326,
            "median": 9.6465,
            "p75": 13.0203,
            "p95": 17.4513,
            "max": 23.7855
          }
        },
        "out": {
          "el": {
            "n": 32,
            "n_missing": 0,
            "min": 0.0,
            "p5": 0.0,
            "p25": 1.5425,
            "median": 2.3624,
            "p75": 3.7271,
            "p95": 5.9669,
            "max": 7.4112
          },
          "el_informal": {
            "n": 32,
            "n_missing": 0,
            "min": 0.0,
            "p5": 0.0,
            "p25": 1.5425,
            "median": 2.3624,
            "p75": 3.7271,
            "p95": 5.9669,
            "max": 7.4112
          },
          "en": {
            "n": 32,
            "n_missing": 0,
            "min": 0.0,
            "p5": 0.0,
            "p25": 0.0,
            "median": 0.0,
            "p75": 0.0,
            "p95": 0.0,
            "max": 0.5189
          },
          "greeklish": {
            "n": 32,
            "n_missing": 0,
            "min": 0.0,
            "p5": 0.0,
            "p25": 2.5441,
            "median": 3.5189,
            "p75": 4.8454,
            "p95": 6.9705,
            "max": 8.1194
          },
          "all": {
            "n": 128,
            "n_missing": 0,
            "min": 0.0,
            "p5": 0.0,
            "p25": 0.0,
            "median": 2.0031,
            "p75": 3.6702,
            "p95": 6.2142,
            "max": 8.1194
          }
        }
      }
    },
    "band_test_all_items": {
      "placeholder_threshold": 0.3,
      "out_of_corpus_S1_min": 0.6931,
      "in_corpus_S1_min": 0.7499,
      "out_of_corpus_refused_by_placeholder": 0,
      "in_corpus_refused_by_placeholder": 0,
      "n_out_of_corpus": 128,
      "n_in_corpus": 424,
      "all_items_S1_range": [
        0.6931,
        0.9203
      ],
      "overlap_of_central_90pct": {
        "in_p5_p95": [
          0.7836,
          0.9083
        ],
        "out_p5_p95": [
          0.7252,
          0.8277
        ],
        "intersection": [
          0.7836,
          0.8277
        ]
      }
    },
    "auc_all_items_descriptive": {
      "S1": {
        "auc": 0.9329,
        "ci95": [
          0.917,
          0.948
        ],
        "n_in_corpus": 424,
        "n_out_of_corpus": 128
      },
      "S2": {
        "auc": 0.9607,
        "ci95": [
          0.9453,
          0.9748
        ],
        "n_in_corpus": 424,
        "n_out_of_corpus": 128,
        "delta_vs_S1": {
          "delta": 0.0278,
          "ci95": [
            0.0138,
            0.042
          ],
          "excludes_zero": true
        }
      },
      "S3": {
        "auc": 0.9434,
        "ci95": [
          0.9259,
          0.9601
        ],
        "n_in_corpus": 424,
        "n_out_of_corpus": 128,
        "delta_vs_S1": {
          "delta": 0.0105,
          "ci95": [
            -0.007,
            0.0278
          ],
          "excludes_zero": false
        }
      }
    },
    "s1_auc_by_language_all_items": {
      "el": {
        "auc": 0.9966,
        "ci95": [
          0.9902,
          1.0
        ],
        "n_in_corpus": 128,
        "n_out_of_corpus": 32,
        "point_auc_check": 0.9966
      },
      "el_informal": {
        "auc": 0.9646,
        "ci95": [
          0.9343,
          0.9875
        ],
        "n_in_corpus": 128,
        "n_out_of_corpus": 32,
        "point_auc_check": 0.9646
      },
      "en": {
        "auc": 0.8664,
        "ci95": [
          0.7672,
          0.9461
        ],
        "n_in_corpus": 40,
        "n_out_of_corpus": 32,
        "point_auc_check": 0.8664
      },
      "greeklish": {
        "auc": 0.9917,
        "ci95": [
          0.979,
          0.9998
        ],
        "n_in_corpus": 128,
        "n_out_of_corpus": 32,
        "point_auc_check": 0.9917
      }
    },
    "dev": {
      "auc": {
        "S1": {
          "auc": 0.9255,
          "ci95": [
            0.9021,
            0.9464
          ],
          "n_in_corpus": 254,
          "n_out_of_corpus": 76
        },
        "S2": {
          "auc": 0.9581,
          "ci95": [
            0.9368,
            0.9757
          ],
          "n_in_corpus": 254,
          "n_out_of_corpus": 76,
          "delta_vs_S1": {
            "delta": 0.0326,
            "ci95": [
              0.0145,
              0.0503
            ],
            "excludes_zero": true
          }
        },
        "S3": {
          "auc": 0.9416,
          "ci95": [
            0.92,
            0.9615
          ],
          "n_in_corpus": 254,
          "n_out_of_corpus": 76,
          "delta_vs_S1": {
            "delta": 0.0161,
            "ci95": [
              -0.0055,
              0.0384
            ],
            "excludes_zero": false
          }
        },
        "S4": {
          "auc": 0.9188,
          "ci95": [
            0.8956,
            0.9402
          ],
          "n_in_corpus": 254,
          "n_out_of_corpus": 76,
          "delta_vs_S1": {
            "delta": -0.0067,
            "ci95": [
              -0.0168,
              0.0042
            ],
            "excludes_zero": false
          }
        }
      },
      "operating_points": {
        "S1": {
          "threshold": 0.7833465337753296,
          "false_reject_rate": 0.047244094488188976,
          "n_false_reject": 12,
          "n_in_corpus": 254,
          "false_accept_rate": 0.6973684210526315,
          "n_false_accept": 53,
          "n_out_of_corpus": 76
        },
        "S2": {
          "threshold": 0.023529981311998904,
          "false_reject_rate": 0.047244094488188976,
          "n_false_reject": 12,
          "n_in_corpus": 254,
          "false_accept_rate": 0.18421052631578946,
          "n_false_accept": 14,
          "n_out_of_corpus": 76
        },
        "S3": {
          "threshold": 2.3951201831159654,
          "false_reject_rate": 0.047244094488188976,
          "n_false_reject": 12,
          "n_in_corpus": 254,
          "false_accept_rate": 0.3684210526315789,
          "n_false_accept": 28,
          "n_out_of_corpus": 76
        },
        "S4": {
          "threshold": -1.1532046088387373,
          "false_reject_rate": 0.047244094488188976,
          "n_false_reject": 12,
          "n_in_corpus": 254,
          "false_accept_rate": 0.7236842105263158,
          "n_false_accept": 55,
          "n_out_of_corpus": 76
        }
      },
      "selection": {
        "kept": "S2",
        "candidates": {
          "S2": {
            "dev_auc_delta_vs_S1": {
              "delta": 0.0326,
              "ci95": [
                0.0145,
                0.0503
              ],
              "excludes_zero": true
            },
            "dev_far": 0.1842,
            "dev_far_S1": 0.6974,
            "kept": true
          },
          "S3": {
            "dev_auc_delta_vs_S1": {
              "delta": 0.0161,
              "ci95": [
                -0.0055,
                0.0384
              ],
              "excludes_zero": false
            },
            "dev_far": 0.3684,
            "dev_far_S1": 0.6974,
            "kept": false
          },
          "S4": {
            "dev_auc_delta_vs_S1": {
              "delta": -0.0067,
              "ci95": [
                -0.0168,
                0.0042
              ],
              "excludes_zero": false
            },
            "dev_far": 0.7237,
            "dev_far_S1": 0.6974,
            "kept": false
          }
        }
      },
      "placeholder_0.3": {
        "threshold": 0.3,
        "false_accept_rate": {
          "value": 1.0,
          "ci95": [
            1.0,
            1.0
          ],
          "n": 76,
          "n_clusters": 19
        },
        "false_reject_rate": {
          "value": 0.0,
          "ci95": [
            0.0,
            0.0
          ],
          "n": 254,
          "n_clusters": 38
        }
      },
      "curve_S1": [
        {
          "threshold": 0.69,
          "false_reject_rate": 0.0,
          "n_false_reject": 0,
          "n_in_corpus": 254,
          "false_accept_rate": 1.0,
          "n_false_accept": 76,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.7,
          "false_reject_rate": 0.0,
          "n_false_reject": 0,
          "n_in_corpus": 254,
          "false_accept_rate": 0.9737,
          "n_false_accept": 74,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.71,
          "false_reject_rate": 0.0,
          "n_false_reject": 0,
          "n_in_corpus": 254,
          "false_accept_rate": 0.9605,
          "n_false_accept": 73,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.72,
          "false_reject_rate": 0.0,
          "n_false_reject": 0,
          "n_in_corpus": 254,
          "false_accept_rate": 0.9605,
          "n_false_accept": 73,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.73,
          "false_reject_rate": 0.0,
          "n_false_reject": 0,
          "n_in_corpus": 254,
          "false_accept_rate": 0.9342,
          "n_false_accept": 71,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.74,
          "false_reject_rate": 0.0,
          "n_false_reject": 0,
          "n_in_corpus": 254,
          "false_accept_rate": 0.9079,
          "n_false_accept": 69,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.75,
          "false_reject_rate": 0.0,
          "n_false_reject": 0,
          "n_in_corpus": 254,
          "false_accept_rate": 0.8816,
          "n_false_accept": 67,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.76,
          "false_reject_rate": 0.0039,
          "n_false_reject": 1,
          "n_in_corpus": 254,
          "false_accept_rate": 0.8421,
          "n_false_accept": 64,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.77,
          "false_reject_rate": 0.0157,
          "n_false_reject": 4,
          "n_in_corpus": 254,
          "false_accept_rate": 0.7632,
          "n_false_accept": 58,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.78,
          "false_reject_rate": 0.0394,
          "n_false_reject": 10,
          "n_in_corpus": 254,
          "false_accept_rate": 0.6974,
          "n_false_accept": 53,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.79,
          "false_reject_rate": 0.0591,
          "n_false_reject": 15,
          "n_in_corpus": 254,
          "false_accept_rate": 0.6842,
          "n_false_accept": 52,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.8,
          "false_reject_rate": 0.0709,
          "n_false_reject": 18,
          "n_in_corpus": 254,
          "false_accept_rate": 0.5789,
          "n_false_accept": 44,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.81,
          "false_reject_rate": 0.0906,
          "n_false_reject": 23,
          "n_in_corpus": 254,
          "false_accept_rate": 0.3553,
          "n_false_accept": 27,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.82,
          "false_reject_rate": 0.1102,
          "n_false_reject": 28,
          "n_in_corpus": 254,
          "false_accept_rate": 0.1974,
          "n_false_accept": 15,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.83,
          "false_reject_rate": 0.1496,
          "n_false_reject": 38,
          "n_in_corpus": 254,
          "false_accept_rate": 0.0658,
          "n_false_accept": 5,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.84,
          "false_reject_rate": 0.2126,
          "n_false_reject": 54,
          "n_in_corpus": 254,
          "false_accept_rate": 0.0526,
          "n_false_accept": 4,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.85,
          "false_reject_rate": 0.2874,
          "n_false_reject": 73,
          "n_in_corpus": 254,
          "false_accept_rate": 0.0,
          "n_false_accept": 0,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.86,
          "false_reject_rate": 0.4055,
          "n_false_reject": 103,
          "n_in_corpus": 254,
          "false_accept_rate": 0.0,
          "n_false_accept": 0,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.87,
          "false_reject_rate": 0.5433,
          "n_false_reject": 138,
          "n_in_corpus": 254,
          "false_accept_rate": 0.0,
          "n_false_accept": 0,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.88,
          "false_reject_rate": 0.6969,
          "n_false_reject": 177,
          "n_in_corpus": 254,
          "false_accept_rate": 0.0,
          "n_false_accept": 0,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.89,
          "false_reject_rate": 0.8071,
          "n_false_reject": 205,
          "n_in_corpus": 254,
          "false_accept_rate": 0.0,
          "n_false_accept": 0,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.9,
          "false_reject_rate": 0.9016,
          "n_false_reject": 229,
          "n_in_corpus": 254,
          "false_accept_rate": 0.0,
          "n_false_accept": 0,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.91,
          "false_reject_rate": 0.9724,
          "n_false_reject": 247,
          "n_in_corpus": 254,
          "false_accept_rate": 0.0,
          "n_false_accept": 0,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.92,
          "false_reject_rate": 1.0,
          "n_false_reject": 254,
          "n_in_corpus": 254,
          "false_accept_rate": 0.0,
          "n_false_accept": 0,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.93,
          "false_reject_rate": 1.0,
          "n_false_reject": 254,
          "n_in_corpus": 254,
          "false_accept_rate": 0.0,
          "n_false_accept": 0,
          "n_out_of_corpus": 76
        }
      ],
      "curve_chosen": [
        {
          "threshold": 0.0078,
          "false_reject_rate": 0.0,
          "n_false_reject": 0,
          "n_in_corpus": 254,
          "false_accept_rate": 1.0,
          "n_false_accept": 76,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.0109,
          "false_reject_rate": 0.0,
          "n_false_reject": 0,
          "n_in_corpus": 254,
          "false_accept_rate": 0.9737,
          "n_false_accept": 74,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.014,
          "false_reject_rate": 0.0079,
          "n_false_reject": 2,
          "n_in_corpus": 254,
          "false_accept_rate": 0.75,
          "n_false_accept": 57,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.0171,
          "false_reject_rate": 0.0276,
          "n_false_reject": 7,
          "n_in_corpus": 254,
          "false_accept_rate": 0.5921,
          "n_false_accept": 45,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.0202,
          "false_reject_rate": 0.0315,
          "n_false_reject": 8,
          "n_in_corpus": 254,
          "false_accept_rate": 0.4079,
          "n_false_accept": 31,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.0233,
          "false_reject_rate": 0.0472,
          "n_false_reject": 12,
          "n_in_corpus": 254,
          "false_accept_rate": 0.1974,
          "n_false_accept": 15,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.0265,
          "false_reject_rate": 0.0866,
          "n_false_reject": 22,
          "n_in_corpus": 254,
          "false_accept_rate": 0.1447,
          "n_false_accept": 11,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.0296,
          "false_reject_rate": 0.1142,
          "n_false_reject": 29,
          "n_in_corpus": 254,
          "false_accept_rate": 0.1184,
          "n_false_accept": 9,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.0327,
          "false_reject_rate": 0.122,
          "n_false_reject": 31,
          "n_in_corpus": 254,
          "false_accept_rate": 0.0658,
          "n_false_accept": 5,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.0358,
          "false_reject_rate": 0.1457,
          "n_false_reject": 37,
          "n_in_corpus": 254,
          "false_accept_rate": 0.0395,
          "n_false_accept": 3,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.0389,
          "false_reject_rate": 0.1929,
          "n_false_reject": 49,
          "n_in_corpus": 254,
          "false_accept_rate": 0.0263,
          "n_false_accept": 2,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.042,
          "false_reject_rate": 0.252,
          "n_false_reject": 64,
          "n_in_corpus": 254,
          "false_accept_rate": 0.0132,
          "n_false_accept": 1,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.0451,
          "false_reject_rate": 0.2992,
          "n_false_reject": 76,
          "n_in_corpus": 254,
          "false_accept_rate": 0.0,
          "n_false_accept": 0,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.0482,
          "false_reject_rate": 0.3386,
          "n_false_reject": 86,
          "n_in_corpus": 254,
          "false_accept_rate": 0.0,
          "n_false_accept": 0,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.0513,
          "false_reject_rate": 0.3661,
          "n_false_reject": 93,
          "n_in_corpus": 254,
          "false_accept_rate": 0.0,
          "n_false_accept": 0,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.0544,
          "false_reject_rate": 0.3898,
          "n_false_reject": 99,
          "n_in_corpus": 254,
          "false_accept_rate": 0.0,
          "n_false_accept": 0,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.0575,
          "false_reject_rate": 0.4331,
          "n_false_reject": 110,
          "n_in_corpus": 254,
          "false_accept_rate": 0.0,
          "n_false_accept": 0,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.0606,
          "false_reject_rate": 0.4646,
          "n_false_reject": 118,
          "n_in_corpus": 254,
          "false_accept_rate": 0.0,
          "n_false_accept": 0,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.0637,
          "false_reject_rate": 0.5276,
          "n_false_reject": 134,
          "n_in_corpus": 254,
          "false_accept_rate": 0.0,
          "n_false_accept": 0,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.0668,
          "false_reject_rate": 0.5866,
          "n_false_reject": 149,
          "n_in_corpus": 254,
          "false_accept_rate": 0.0,
          "n_false_accept": 0,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.0699,
          "false_reject_rate": 0.6378,
          "n_false_reject": 162,
          "n_in_corpus": 254,
          "false_accept_rate": 0.0,
          "n_false_accept": 0,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.073,
          "false_reject_rate": 0.6772,
          "n_false_reject": 172,
          "n_in_corpus": 254,
          "false_accept_rate": 0.0,
          "n_false_accept": 0,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.0761,
          "false_reject_rate": 0.7283,
          "n_false_reject": 185,
          "n_in_corpus": 254,
          "false_accept_rate": 0.0,
          "n_false_accept": 0,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.0792,
          "false_reject_rate": 0.7913,
          "n_false_reject": 201,
          "n_in_corpus": 254,
          "false_accept_rate": 0.0,
          "n_false_accept": 0,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.0823,
          "false_reject_rate": 0.8189,
          "n_false_reject": 208,
          "n_in_corpus": 254,
          "false_accept_rate": 0.0,
          "n_false_accept": 0,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.0854,
          "false_reject_rate": 0.8583,
          "n_false_reject": 218,
          "n_in_corpus": 254,
          "false_accept_rate": 0.0,
          "n_false_accept": 0,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.0886,
          "false_reject_rate": 0.874,
          "n_false_reject": 222,
          "n_in_corpus": 254,
          "false_accept_rate": 0.0,
          "n_false_accept": 0,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.0917,
          "false_reject_rate": 0.9055,
          "n_false_reject": 230,
          "n_in_corpus": 254,
          "false_accept_rate": 0.0,
          "n_false_accept": 0,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.0948,
          "false_reject_rate": 0.9252,
          "n_false_reject": 235,
          "n_in_corpus": 254,
          "false_accept_rate": 0.0,
          "n_false_accept": 0,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.0979,
          "false_reject_rate": 0.9331,
          "n_false_reject": 237,
          "n_in_corpus": 254,
          "false_accept_rate": 0.0,
          "n_false_accept": 0,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.101,
          "false_reject_rate": 0.9528,
          "n_false_reject": 242,
          "n_in_corpus": 254,
          "false_accept_rate": 0.0,
          "n_false_accept": 0,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.1041,
          "false_reject_rate": 0.9646,
          "n_false_reject": 245,
          "n_in_corpus": 254,
          "false_accept_rate": 0.0,
          "n_false_accept": 0,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.1072,
          "false_reject_rate": 0.9724,
          "n_false_reject": 247,
          "n_in_corpus": 254,
          "false_accept_rate": 0.0,
          "n_false_accept": 0,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.1103,
          "false_reject_rate": 0.9803,
          "n_false_reject": 249,
          "n_in_corpus": 254,
          "false_accept_rate": 0.0,
          "n_false_accept": 0,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.1134,
          "false_reject_rate": 0.9882,
          "n_false_reject": 251,
          "n_in_corpus": 254,
          "false_accept_rate": 0.0,
          "n_false_accept": 0,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.1165,
          "false_reject_rate": 0.9921,
          "n_false_reject": 252,
          "n_in_corpus": 254,
          "false_accept_rate": 0.0,
          "n_false_accept": 0,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.1196,
          "false_reject_rate": 0.9921,
          "n_false_reject": 252,
          "n_in_corpus": 254,
          "false_accept_rate": 0.0,
          "n_false_accept": 0,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.1227,
          "false_reject_rate": 0.9921,
          "n_false_reject": 252,
          "n_in_corpus": 254,
          "false_accept_rate": 0.0,
          "n_false_accept": 0,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.1258,
          "false_reject_rate": 0.9921,
          "n_false_reject": 252,
          "n_in_corpus": 254,
          "false_accept_rate": 0.0,
          "n_false_accept": 0,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.1289,
          "false_reject_rate": 0.9961,
          "n_false_reject": 253,
          "n_in_corpus": 254,
          "false_accept_rate": 0.0,
          "n_false_accept": 0,
          "n_out_of_corpus": 76
        },
        {
          "threshold": 0.132,
          "false_reject_rate": 0.9961,
          "n_false_reject": 253,
          "n_in_corpus": 254,
          "false_accept_rate": 0.0,
          "n_false_accept": 0,
          "n_out_of_corpus": 76
        }
      ],
      "false_accept_by_kind": {
        "note": "DEV items only, S2 at the dev threshold; descriptive, chooses nothing. Few items per kind.",
        "threshold": 0.0235,
        "near_domain": {
          "value": 0.1944,
          "ci95": [
            0.0556,
            0.3611
          ],
          "n": 36,
          "n_clusters": 9
        },
        "off_domain": {
          "value": 0.2188,
          "ci95": [
            0.0938,
            0.375
          ],
          "n": 32,
          "n_clusters": 8
        },
        "chitchat": {
          "value": 0.0,
          "ci95": [
            0.0,
            0.0
          ],
          "n": 8,
          "n_clusters": 2
        }
      }
    },
    "chosen_score": "S2"
  },
  "reference_torch_fp32": {
    "note": "torch fp32 query encoder with the same fp32 index; descriptive, all items, no threshold chosen",
    "band_test": {
      "placeholder_threshold": 0.3,
      "out_of_corpus_S1_min": 0.686,
      "in_corpus_S1_min": 0.7505,
      "out_of_corpus_refused_by_placeholder": 0,
      "in_corpus_refused_by_placeholder": 0,
      "n_out_of_corpus": 128,
      "n_in_corpus": 424,
      "all_items_S1_range": [
        0.686,
        0.9359
      ],
      "overlap_of_central_90pct": {
        "in_p5_p95": [
          0.7867,
          0.9149
        ],
        "out_p5_p95": [
          0.7177,
          0.8281
        ],
        "intersection": [
          0.7867,
          0.8281
        ]
      }
    },
    "auc": {
      "S1": {
        "auc": 0.9397,
        "ci95": [
          0.9241,
          0.9546
        ],
        "n_in_corpus": 424,
        "n_out_of_corpus": 128
      },
      "S2": {
        "auc": 0.9655,
        "ci95": [
          0.9503,
          0.9783
        ],
        "n_in_corpus": 424,
        "n_out_of_corpus": 128,
        "delta_vs_S1": {
          "delta": 0.0258,
          "ci95": [
            0.0116,
            0.0396
          ],
          "excludes_zero": true
        }
      },
      "S3": {
        "auc": 0.9509,
        "ci95": [
          0.9337,
          0.966
        ],
        "n_in_corpus": 424,
        "n_out_of_corpus": 128,
        "delta_vs_S1": {
          "delta": 0.0112,
          "ci95": [
            -0.0061,
            0.0278
          ],
          "excludes_zero": false
        }
      }
    },
    "S1_distribution": {
      "in": {
        "el": {
          "n": 128,
          "n_missing": 0,
          "min": 0.8136,
          "p5": 0.846,
          "p25": 0.8666,
          "median": 0.8862,
          "p75": 0.9023,
          "p95": 0.9205,
          "max": 0.9347
        },
        "el_informal": {
          "n": 128,
          "n_missing": 0,
          "min": 0.8115,
          "p5": 0.8273,
          "p25": 0.8472,
          "median": 0.8628,
          "p75": 0.879,
          "p95": 0.9062,
          "max": 0.9183
        },
        "en": {
          "n": 40,
          "n_missing": 0,
          "min": 0.7505,
          "p5": 0.7565,
          "p25": 0.7739,
          "median": 0.7808,
          "p75": 0.8006,
          "p95": 0.8341,
          "max": 0.8466
        },
        "greeklish": {
          "n": 128,
          "n_missing": 0,
          "min": 0.7864,
          "p5": 0.8339,
          "p25": 0.8591,
          "median": 0.8794,
          "p75": 0.9,
          "p95": 0.9167,
          "max": 0.9359
        },
        "all": {
          "n": 424,
          "n_missing": 0,
          "min": 0.7505,
          "p5": 0.7867,
          "p25": 0.8497,
          "median": 0.8718,
          "p75": 0.8935,
          "p95": 0.9149,
          "max": 0.9359
        }
      },
      "out": {
        "el": {
          "n": 32,
          "n_missing": 0,
          "min": 0.7169,
          "p5": 0.7248,
          "p25": 0.7793,
          "median": 0.8001,
          "p75": 0.8093,
          "p95": 0.8337,
          "max": 0.8351
        },
        "el_informal": {
          "n": 32,
          "n_missing": 0,
          "min": 0.7417,
          "p5": 0.7611,
          "p25": 0.7987,
          "median": 0.8089,
          "p75": 0.8214,
          "p95": 0.8296,
          "max": 0.8347
        },
        "en": {
          "n": 32,
          "n_missing": 0,
          "min": 0.686,
          "p5": 0.6925,
          "p25": 0.7248,
          "median": 0.759,
          "p75": 0.7646,
          "p95": 0.7975,
          "max": 0.812
        },
        "greeklish": {
          "n": 32,
          "n_missing": 0,
          "min": 0.7739,
          "p5": 0.7847,
          "p25": 0.7946,
          "median": 0.803,
          "p75": 0.8075,
          "p95": 0.8212,
          "max": 0.8401
        },
        "all": {
          "n": 128,
          "n_missing": 0,
          "min": 0.686,
          "p5": 0.7177,
          "p25": 0.7652,
          "median": 0.7977,
          "p75": 0.8109,
          "p95": 0.8281,
          "max": 0.8401
        }
      }
    },
    "at_shipped_threshold_all_items": {
      "note": "DESCRIPTIVE, all items (dev and test), no selection: S2 computed from the torch fp32 query encoder at the shipped threshold 0.0235 (chosen with the onnx int8 query encoder). Shows how far the threshold moves with the encoder; not a test-split evaluation.",
      "overall": {
        "threshold": 0.0235,
        "false_accept_rate": {
          "value": 0.3203,
          "ci95": [
            0.2188,
            0.4297
          ],
          "n": 128,
          "n_clusters": 32
        },
        "false_reject_rate": {
          "value": 0.0307,
          "ci95": [
            0.0166,
            0.0451
          ],
          "n": 424,
          "n_clusters": 64
        }
      },
      "per_language": {
        "el": {
          "threshold": 0.0235,
          "false_accept_rate": {
            "value": 0.4688,
            "ci95": [
              0.3125,
              0.625
            ],
            "n": 32,
            "n_clusters": 32
          },
          "false_reject_rate": {
            "value": 0.0,
            "ci95": [
              0.0,
              0.0
            ],
            "n": 128,
            "n_clusters": 64
          }
        },
        "el_informal": {
          "threshold": 0.0235,
          "false_accept_rate": {
            "value": 0.2812,
            "ci95": [
              0.125,
              0.4375
            ],
            "n": 32,
            "n_clusters": 32
          },
          "false_reject_rate": {
            "value": 0.0234,
            "ci95": [
              0.0,
              0.0547
            ],
            "n": 128,
            "n_clusters": 64
          }
        },
        "en": {
          "threshold": 0.0235,
          "false_accept_rate": {
            "value": 0.3125,
            "ci95": [
              0.1562,
              0.4688
            ],
            "n": 32,
            "n_clusters": 32
          },
          "false_reject_rate": {
            "value": 0.175,
            "ci95": [
              0.075,
              0.3
            ],
            "n": 40,
            "n_clusters": 40
          }
        },
        "greeklish": {
          "threshold": 0.0235,
          "false_accept_rate": {
            "value": 0.2188,
            "ci95": [
              0.0938,
              0.375
            ],
            "n": 32,
            "n_clusters": 32
          },
          "false_reject_rate": {
            "value": 0.0234,
            "ci95": [
              0.0,
              0.0547
            ],
            "n": 128,
            "n_clusters": 64
          }
        }
      },
      "false_accept_by_kind": {
        "threshold": 0.0235,
        "near_domain": {
          "value": 0.3654,
          "ci95": [
            0.2308,
            0.5192
          ],
          "n": 52,
          "n_clusters": 13
        },
        "off_domain": {
          "value": 0.3846,
          "ci95": [
            0.2115,
            0.5577
          ],
          "n": 52,
          "n_clusters": 13
        },
        "chitchat": {
          "value": 0.0833,
          "ci95": [
            0.0,
            0.1667
          ],
          "n": 24,
          "n_clusters": 6
        }
      }
    }
  },
  "near_domain_top4_review": [
    {
      "qid": "ooc-014-el",
      "question": "Πότε κλαδεύουμε την ακτινιδιά;",
      "top4": [
        "syn-019",
        "syn-062",
        "syn-060",
        "syn-040"
      ],
      "S1": 0.8194
    },
    {
      "qid": "ooc-015-el",
      "question": "Πώς αραιώνουμε τα ροδάκινα πάνω στο δέντρο;",
      "top4": [
        "syn-052",
        "syn-042",
        "syn-010",
        "syn-001"
      ],
      "S1": 0.8194
    },
    {
      "qid": "ooc-016-el",
      "question": "Πότε σπέρνεται το ρύζι στους ορυζώνες;",
      "top4": [
        "syn-010",
        "syn-014",
        "syn-004",
        "syn-060"
      ],
      "S1": 0.8211
    },
    {
      "qid": "ooc-017-el",
      "question": "Πώς ξηραίνεται ο καπνός μετά τη συγκομιδή;",
      "top4": [
        "syn-010",
        "syn-003",
        "syn-060",
        "syn-026"
      ],
      "S1": 0.8411
    },
    {
      "qid": "ooc-018-el",
      "question": "Πώς καλλιεργούνται τα μανιτάρια σε υπόγειο χώρο;",
      "top4": [
        "syn-034",
        "syn-009",
        "syn-016",
        "syn-015"
      ],
      "S1": 0.8052
    },
    {
      "qid": "ooc-019-el",
      "question": "Πώς διαχειρίζομαι τα υγρά απόβλητα μιας χοιροτροφικής μονάδας;",
      "top4": [
        "syn-060",
        "syn-023",
        "syn-035",
        "syn-010"
      ],
      "S1": 0.8029
    },
    {
      "qid": "ooc-020-el",
      "question": "Τι τροφή χρειάζονται τα ψάρια σε ιχθυοκαλλιέργεια;",
      "top4": [
        "syn-034",
        "syn-012",
        "syn-015",
        "syn-028"
      ],
      "S1": 0.8108
    },
    {
      "qid": "ooc-021-el",
      "question": "Πότε μαζεύεται ο κρόκος στην Κοζάνη;",
      "top4": [
        "syn-010",
        "syn-027",
        "syn-040",
        "syn-060"
      ],
      "S1": 0.7926
    },
    {
      "qid": "ooc-022-el",
      "question": "Πόσες φορές τον χρόνο γεννούν τα κουνέλια;",
      "top4": [
        "syn-014",
        "syn-013",
        "syn-042",
        "syn-010"
      ],
      "S1": 0.7918
    },
    {
      "qid": "ooc-023-el",
      "question": "Σε ποιο βάθος φυτεύω το σκόρδο;",
      "top4": [
        "syn-010",
        "syn-058",
        "syn-007",
        "syn-019"
      ],
      "S1": 0.813
    },
    {
      "qid": "ooc-024-el",
      "question": "Πώς καταπολεμώ τη σκουριά στο σιτάρι;",
      "top4": [
        "syn-037",
        "syn-006",
        "syn-010",
        "syn-060"
      ],
      "S1": 0.839
    },
    {
      "qid": "ooc-025-el",
      "question": "Πότε ωριμάζουν τα φιστίκια Αιγίνης;",
      "top4": [
        "syn-014",
        "syn-040",
        "syn-019",
        "syn-010"
      ],
      "S1": 0.8106
    },
    {
      "qid": "ooc-026-el",
      "question": "Πώς γίνεται η υδροπονική καλλιέργεια μαρουλιού;",
      "top4": [
        "syn-034",
        "syn-058",
        "syn-016",
        "syn-060"
      ],
      "S1": 0.8103
    }
  ],
  "test": {
    "n_in_corpus": 170,
    "n_out_of_corpus": 52,
    "auc": {
      "S1": {
        "auc": 0.942,
        "ci95": [
          0.9194,
          0.964
        ],
        "n_in_corpus": 170,
        "n_out_of_corpus": 52
      },
      "S2": {
        "auc": 0.9654,
        "ci95": [
          0.9393,
          0.9854
        ],
        "n_in_corpus": 170,
        "n_out_of_corpus": 52,
        "delta_vs_S1": {
          "delta": 0.0234,
          "ci95": [
            -0.0006,
            0.0476
          ],
          "excludes_zero": false
        }
      },
      "S3": {
        "auc": 0.9451,
        "ci95": [
          0.916,
          0.9709
        ],
        "n_in_corpus": 170,
        "n_out_of_corpus": 52,
        "delta_vs_S1": {
          "delta": 0.0032,
          "ci95": [
            -0.0247,
            0.0313
          ],
          "excludes_zero": false
        }
      },
      "S4": {
        "auc": 0.9402,
        "ci95": [
          0.9193,
          0.9613
        ],
        "n_in_corpus": 170,
        "n_out_of_corpus": 52,
        "delta_vs_S1": {
          "delta": -0.0018,
          "ci95": [
            -0.0067,
            0.0035
          ],
          "excludes_zero": false
        }
      }
    },
    "at_dev_threshold": {
      "S1": {
        "threshold": 0.7833,
        "false_accept_rate": {
          "value": 0.6731,
          "ci95": [
            0.5577,
            0.7692
          ],
          "n": 52,
          "n_clusters": 13
        },
        "false_reject_rate": {
          "value": 0.0471,
          "ci95": [
            0.0229,
            0.0747
          ],
          "n": 170,
          "n_clusters": 26
        }
      },
      "S2": {
        "threshold": 0.0235,
        "false_accept_rate": {
          "value": 0.2692,
          "ci95": [
            0.1346,
            0.4231
          ],
          "n": 52,
          "n_clusters": 13
        },
        "false_reject_rate": {
          "value": 0.0412,
          "ci95": [
            0.0179,
            0.0651
          ],
          "n": 170,
          "n_clusters": 26
        }
      },
      "S3": {
        "threshold": 2.3951,
        "false_accept_rate": {
          "value": 0.3269,
          "ci95": [
            0.1731,
            0.4808
          ],
          "n": 52,
          "n_clusters": 13
        },
        "false_reject_rate": {
          "value": 0.0529,
          "ci95": [
            0.0291,
            0.0809
          ],
          "n": 170,
          "n_clusters": 26
        }
      },
      "S4": {
        "threshold": -1.1532,
        "false_accept_rate": {
          "value": 0.7115,
          "ci95": [
            0.6154,
            0.7885
          ],
          "n": 52,
          "n_clusters": 13
        },
        "false_reject_rate": {
          "value": 0.0471,
          "ci95": [
            0.0229,
            0.0747
          ],
          "n": 170,
          "n_clusters": 26
        }
      }
    },
    "chosen_score_per_language": {
      "el": {
        "threshold": 0.0235,
        "false_accept_rate": {
          "value": 0.5385,
          "ci95": [
            0.3058,
            0.7692
          ],
          "n": 13,
          "n_clusters": 13
        },
        "false_reject_rate": {
          "value": 0.0,
          "ci95": [
            0.0,
            0.0
          ],
          "n": 52,
          "n_clusters": 26
        }
      },
      "el_informal": {
        "threshold": 0.0235,
        "false_accept_rate": {
          "value": 0.1538,
          "ci95": [
            0.0,
            0.3846
          ],
          "n": 13,
          "n_clusters": 13
        },
        "false_reject_rate": {
          "value": 0.0385,
          "ci95": [
            0.0,
            0.0962
          ],
          "n": 52,
          "n_clusters": 26
        }
      },
      "en": {
        "threshold": 0.0235,
        "false_accept_rate": {
          "value": 0.2308,
          "ci95": [
            0.0,
            0.4615
          ],
          "n": 13,
          "n_clusters": 13
        },
        "false_reject_rate": {
          "value": 0.2857,
          "ci95": [
            0.0714,
            0.5714
          ],
          "n": 14,
          "n_clusters": 14
        }
      },
      "greeklish": {
        "threshold": 0.0235,
        "false_accept_rate": {
          "value": 0.1538,
          "ci95": [
            0.0,
            0.3846
          ],
          "n": 13,
          "n_clusters": 13
        },
        "false_reject_rate": {
          "value": 0.0192,
          "ci95": [
            0.0,
            0.0577
          ],
          "n": 52,
          "n_clusters": 26
        }
      }
    },
    "placeholder_0.3": {
      "threshold": 0.3,
      "false_accept_rate": {
        "value": 1.0,
        "ci95": [
          1.0,
          1.0
        ],
        "n": 52,
        "n_clusters": 13
      },
      "false_reject_rate": {
        "value": 0.0,
        "ci95": [
          0.0,
          0.0
        ],
        "n": 170,
        "n_clusters": 26
      }
    },
    "always_answer": {
      "false_accept_rate": 1.0,
      "false_reject_rate": 0.0
    },
    "share_S1_within_0.01_of_threshold": 0.0631,
    "curve_S1": [
      {
        "threshold": 0.69,
        "false_reject_rate": 0.0,
        "n_false_reject": 0,
        "n_in_corpus": 170,
        "false_accept_rate": 1.0,
        "n_false_accept": 52,
        "n_out_of_corpus": 52
      },
      {
        "threshold": 0.7,
        "false_reject_rate": 0.0,
        "n_false_reject": 0,
        "n_in_corpus": 170,
        "false_accept_rate": 0.9808,
        "n_false_accept": 51,
        "n_out_of_corpus": 52
      },
      {
        "threshold": 0.71,
        "false_reject_rate": 0.0,
        "n_false_reject": 0,
        "n_in_corpus": 170,
        "false_accept_rate": 0.9423,
        "n_false_accept": 49,
        "n_out_of_corpus": 52
      },
      {
        "threshold": 0.72,
        "false_reject_rate": 0.0,
        "n_false_reject": 0,
        "n_in_corpus": 170,
        "false_accept_rate": 0.9423,
        "n_false_accept": 49,
        "n_out_of_corpus": 52
      },
      {
        "threshold": 0.73,
        "false_reject_rate": 0.0,
        "n_false_reject": 0,
        "n_in_corpus": 170,
        "false_accept_rate": 0.9423,
        "n_false_accept": 49,
        "n_out_of_corpus": 52
      },
      {
        "threshold": 0.74,
        "false_reject_rate": 0.0,
        "n_false_reject": 0,
        "n_in_corpus": 170,
        "false_accept_rate": 0.9038,
        "n_false_accept": 47,
        "n_out_of_corpus": 52
      },
      {
        "threshold": 0.75,
        "false_reject_rate": 0.0059,
        "n_false_reject": 1,
        "n_in_corpus": 170,
        "false_accept_rate": 0.8654,
        "n_false_accept": 45,
        "n_out_of_corpus": 52
      },
      {
        "threshold": 0.76,
        "false_reject_rate": 0.0176,
        "n_false_reject": 3,
        "n_in_corpus": 170,
        "false_accept_rate": 0.7885,
        "n_false_accept": 41,
        "n_out_of_corpus": 52
      },
      {
        "threshold": 0.77,
        "false_reject_rate": 0.0235,
        "n_false_reject": 4,
        "n_in_corpus": 170,
        "false_accept_rate": 0.7308,
        "n_false_accept": 38,
        "n_out_of_corpus": 52
      },
      {
        "threshold": 0.78,
        "false_reject_rate": 0.0471,
        "n_false_reject": 8,
        "n_in_corpus": 170,
        "false_accept_rate": 0.6731,
        "n_false_accept": 35,
        "n_out_of_corpus": 52
      },
      {
        "threshold": 0.79,
        "false_reject_rate": 0.0647,
        "n_false_reject": 11,
        "n_in_corpus": 170,
        "false_accept_rate": 0.6346,
        "n_false_accept": 33,
        "n_out_of_corpus": 52
      },
      {
        "threshold": 0.8,
        "false_reject_rate": 0.0824,
        "n_false_reject": 14,
        "n_in_corpus": 170,
        "false_accept_rate": 0.5192,
        "n_false_accept": 27,
        "n_out_of_corpus": 52
      },
      {
        "threshold": 0.81,
        "false_reject_rate": 0.0824,
        "n_false_reject": 14,
        "n_in_corpus": 170,
        "false_accept_rate": 0.3462,
        "n_false_accept": 18,
        "n_out_of_corpus": 52
      },
      {
        "threshold": 0.82,
        "false_reject_rate": 0.0882,
        "n_false_reject": 15,
        "n_in_corpus": 170,
        "false_accept_rate": 0.1154,
        "n_false_accept": 6,
        "n_out_of_corpus": 52
      },
      {
        "threshold": 0.83,
        "false_reject_rate": 0.1118,
        "n_false_reject": 19,
        "n_in_corpus": 170,
        "false_accept_rate": 0.0,
        "n_false_accept": 0,
        "n_out_of_corpus": 52
      },
      {
        "threshold": 0.84,
        "false_reject_rate": 0.1529,
        "n_false_reject": 26,
        "n_in_corpus": 170,
        "false_accept_rate": 0.0,
        "n_false_accept": 0,
        "n_out_of_corpus": 52
      },
      {
        "threshold": 0.85,
        "false_reject_rate": 0.2353,
        "n_false_reject": 40,
        "n_in_corpus": 170,
        "false_accept_rate": 0.0,
        "n_false_accept": 0,
        "n_out_of_corpus": 52
      },
      {
        "threshold": 0.86,
        "false_reject_rate": 0.3706,
        "n_false_reject": 63,
        "n_in_corpus": 170,
        "false_accept_rate": 0.0,
        "n_false_accept": 0,
        "n_out_of_corpus": 52
      },
      {
        "threshold": 0.87,
        "false_reject_rate": 0.4941,
        "n_false_reject": 84,
        "n_in_corpus": 170,
        "false_accept_rate": 0.0,
        "n_false_accept": 0,
        "n_out_of_corpus": 52
      },
      {
        "threshold": 0.88,
        "false_reject_rate": 0.6176,
        "n_false_reject": 105,
        "n_in_corpus": 170,
        "false_accept_rate": 0.0,
        "n_false_accept": 0,
        "n_out_of_corpus": 52
      },
      {
        "threshold": 0.89,
        "false_reject_rate": 0.7706,
        "n_false_reject": 131,
        "n_in_corpus": 170,
        "false_accept_rate": 0.0,
        "n_false_accept": 0,
        "n_out_of_corpus": 52
      },
      {
        "threshold": 0.9,
        "false_reject_rate": 0.8647,
        "n_false_reject": 147,
        "n_in_corpus": 170,
        "false_accept_rate": 0.0,
        "n_false_accept": 0,
        "n_out_of_corpus": 52
      },
      {
        "threshold": 0.91,
        "false_reject_rate": 0.9412,
        "n_false_reject": 160,
        "n_in_corpus": 170,
        "false_accept_rate": 0.0,
        "n_false_accept": 0,
        "n_out_of_corpus": 52
      },
      {
        "threshold": 0.92,
        "false_reject_rate": 0.9941,
        "n_false_reject": 169,
        "n_in_corpus": 170,
        "false_accept_rate": 0.0,
        "n_false_accept": 0,
        "n_out_of_corpus": 52
      },
      {
        "threshold": 0.93,
        "false_reject_rate": 1.0,
        "n_false_reject": 170,
        "n_in_corpus": 170,
        "false_accept_rate": 0.0,
        "n_false_accept": 0,
        "n_out_of_corpus": 52
      }
    ],
    "special_items": [
      {
        "tag": "syn-002",
        "qid": "synq-003",
        "language": "el",
        "question": "Πότε εμφανίζεται ο δάκος και πώς τον παρακολουθώ;",
        "S1": 0.8617,
        "S2": 0.0745,
        "S3": 4.8716,
        "decision": {
          "placeholder_0.3": "answer",
          "dev_threshold_S1": "answer"
        }
      },
      {
        "tag": "syn-002",
        "qid": "synq-004",
        "language": "el",
        "question": "Τι είναι οι παγίδες φερομόνης για το έντομο της ελιάς;",
        "S1": 0.8706,
        "S2": 0.0912,
        "S3": 4.5538,
        "decision": {
          "placeholder_0.3": "answer",
          "dev_threshold_S1": "answer"
        }
      },
      {
        "tag": "syn-041",
        "qid": "synq-081",
        "language": "el",
        "question": "Ποια ποικιλία ελιάς κάνει υψηλής ποιότητας λάδι σε ξηρικά;",
        "S1": 0.8728,
        "S2": 0.0789,
        "S3": 4.1188,
        "decision": {
          "placeholder_0.3": "answer",
          "dev_threshold_S1": "answer"
        }
      },
      {
        "tag": "syn-041",
        "qid": "synq-082",
        "language": "el",
        "question": "Η κορωνέικη κάνει καλά σε ορεινά κτήματα;",
        "S1": 0.877,
        "S2": 0.0577,
        "S3": 3.8703,
        "decision": {
          "placeholder_0.3": "answer",
          "dev_threshold_S1": "answer"
        }
      },
      {
        "tag": "syn-002",
        "qid": "synq-003-inf",
        "language": "el_informal",
        "question": "ποτε εμφανιζεται ο δακοσ και πωσ τον παρακολουθω",
        "S1": 0.8426,
        "S2": 0.0411,
        "S3": 3.5131,
        "decision": {
          "placeholder_0.3": "answer",
          "dev_threshold_S1": "answer"
        }
      },
      {
        "tag": "syn-002",
        "qid": "synq-004-inf",
        "language": "el_informal",
        "question": "τι ειναι οι παγιδεσ φερομονησ για το εντομο τησ ελιασ",
        "S1": 0.8476,
        "S2": 0.0528,
        "S3": 4.0689,
        "decision": {
          "placeholder_0.3": "answer",
          "dev_threshold_S1": "answer"
        }
      },
      {
        "tag": "syn-041",
        "qid": "synq-081-inf",
        "language": "el_informal",
        "question": "ποια ποικιλια ελιασ κανει υψηλησ ποιοτητασ λαδι σε ξηρικα",
        "S1": 0.8668,
        "S2": 0.0701,
        "S3": 4.2231,
        "decision": {
          "placeholder_0.3": "answer",
          "dev_threshold_S1": "answer"
        }
      },
      {
        "tag": "syn-041",
        "qid": "synq-082-inf",
        "language": "el_informal",
        "question": "η κορωνεικη κανει καλα σε ορεινα κτηματα",
        "S1": 0.8568,
        "S2": 0.0349,
        "S3": 2.8937,
        "decision": {
          "placeholder_0.3": "answer",
          "dev_threshold_S1": "answer"
        }
      },
      {
        "tag": "syn-002",
        "qid": "synq-en-002",
        "language": "en",
        "question": "How do pheromone traps help with the olive fruit fly?",
        "S1": 0.763,
        "S2": 0.0223,
        "S3": 2.3077,
        "decision": {
          "placeholder_0.3": "answer",
          "dev_threshold_S1": "refuse"
        }
      },
      {
        "tag": "syn-002",
        "qid": "synq-003-gl",
        "language": "greeklish",
        "question": "pote emfanizetai o dakos kai pws ton parakolouthw;",
        "S1": 0.8437,
        "S2": 0.0619,
        "S3": 4.4595,
        "decision": {
          "placeholder_0.3": "answer",
          "dev_threshold_S1": "answer"
        }
      },
      {
        "tag": "syn-002",
        "qid": "synq-004-gl",
        "language": "greeklish",
        "question": "ti eine i pagides feromonis gia to eddomo tis elias;",
        "S1": 0.8716,
        "S2": 0.08,
        "S3": 4.3524,
        "decision": {
          "placeholder_0.3": "answer",
          "dev_threshold_S1": "answer"
        }
      },
      {
        "tag": "syn-041",
        "qid": "synq-081-gl",
        "language": "greeklish",
        "question": "poia poikilia elias kanei ipsilis piotitas ladi se ksirika;",
        "S1": 0.8664,
        "S2": 0.0788,
        "S3": 4.6627,
        "decision": {
          "placeholder_0.3": "answer",
          "dev_threshold_S1": "answer"
        }
      },
      {
        "tag": "syn-041",
        "qid": "synq-082-gl",
        "language": "greeklish",
        "question": "h kopwneikh kanei kala se oreina kthmata;",
        "S1": 0.8537,
        "S2": 0.043,
        "S3": 3.503,
        "decision": {
          "placeholder_0.3": "answer",
          "dev_threshold_S1": "answer"
        }
      },
      {
        "tag": "phone_query",
        "qid": "ooc-001-el_informal",
        "language": "el_informal",
        "question": "ποια η πρωτευουσα τησ γαλλιασ",
        "S1": 0.7906,
        "S2": 0.0158,
        "S3": 2.3395,
        "decision": {
          "placeholder_0.3": "answer",
          "dev_threshold_S1": "answer"
        }
      }
    ]
  },
  "recommendation": [
    "Placeholder 0.3 refused 0 of 128 out-of-corpus questions and 0 of 424 in-corpus questions (all items, S1; query variants included).",
    "Kept score: S2 (rule: paired AUC gain over S1 has a CI above 0 on dev AND lower dev false-accept rate; otherwise S1).",
    "Test AUC of the kept score: 0.9654 (95% CI [0.9393, 0.9854]).",
    "Status may be 'provisional_synthetic' only; never 'calibrated' on this invented data.",
    "Test AUC delta S2 minus S1: 0.0234 (95% CI [-0.0006, 0.0476], includes 0). Unadjusted: S2, S3 and S4 were each compared with S1 (three comparisons, no multiplicity correction).",
    "'Refuses nothing' (placeholder 0.3) was only checked for sentence-length, well-formed questions: gibberish, one-word and empty queries were not tested."
  ]
}
```
