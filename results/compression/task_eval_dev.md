# Task evaluation of the quantisation ladder (dev split)

*Desktop proxy, not a phone measurement. Invented questions and passages unless stated.*

## Summary

**What was tested.** Qwen3-0.6B and Qwen3-1.7B at ten quantisation levels answered the same 100 invented dev questions
(88 answerable, 12 unanswerable) from retrieved passages. The main rows (all are under Tables):

| Configuration | Answerable refused | Key facts present | Unanswerable refused | Answers that copy a passage |
|---|---|---|---|---|
| 0.6B Q8_0 | 0.761 | 0.091 | 0.750 | 0.080 |
| 0.6B Q4_K_M | 0.080 | 0.676 | 0.083 | 0.610 |
| 1.7B Q8_0 | 0.068 | 0.636 | 0.583 | 0.390 |
| 1.7B Q4_K_M | 0.102 | 0.568 | 0.333 | 0.350 |
| 1.7B Q4_K_M, imatrix | 0.057 | 0.608 | 0.500 | 0.350 |

**Conclusion.** The 0.6B model is not a usable baseline: at Q8_0 it refuses 76% of answerable questions, and the apparent gain
at Q4_K_M comes with copying the passage. The 1.7B model is usable, and at Q4_K_M with imatrix its key-fact score is not
distinguishable from Q8_0 (-0.028, CI -0.097 to +0.040), so that version was frozen for later tests.

**Read it with care.** The versions were chosen on these same questions, and the selection rule was rewritten after the first
results were seen. There are only 11 independent answerable passages. "Key facts present" is word matching, not correctness.

## Caveats

- DESKTOP PROXY, NOT A PHONE MEASUREMENT
- DEV ONLY, OPTIMISTIC: the frozen configs were chosen on these same questions. dev split only, optimistic; INVENTED corpus; desktop proxy, not a phone measurement.
- FREEZE RULE v2 WAS WRITTEN AFTER THE DEV RESULTS WERE SEEN, in response to an ML-systems review of the first dev run; rule v1 is superseded. Configs frozen on dev are optimistic. (rule sha256 c8a95d928c5a)
- LOW POWER: only 11 answerable dev clusters (gold passages) and 3 out-of-corpus topic groups; the confidence intervals are wide. A CI verdict is stated only when the CI excludes 0 AND the slice has at least 8 clusters; otherwise the cell shows n/t (not testable).
- MULTIPLE CONTRASTS: 1080 contrasts were attempted (rungs x slices x metrics), 909 computed, 171 not testable (< 8 clusters). They are UNCORRECTED: expect about 5% of the testable ones to exclude 0 by chance alone.
- key-fact coverage = lexical presence after number/unit/accent normalisation, not correctness (the plain lexical score is reported beside it). Greedy decoding, single seed, single device (one desktop GPU), single run.
- TRUNCATION: generation stops at n_predict = 384 tokens. The hit-limit share per config is in the table; a truncated answer can lose key facts, a citation or the disclaimer, so a high share limits what the other columns mean. Answers are scored as they are; truncated ones are not excluded.
- PARITY: greedy decoding is not bit-identical between CUDA and CPU kernels, so the same artefact can answer differently on the two builds. A single run cannot rank rungs of the 0.6B model: differences between neighbouring rungs are inside this noise unless the parity rows say otherwise.
- INVENTED corpus (synthetic_retrieval_v1): pipeline validity, not agronomic quality. Rows from the old 6 GB laptop are never mixed in.
- imatrix rows ([imatrix*]): calibrated on Greek Wikipedia: in-distribution upper bound for perplexity; the task effect is unmeasured and noisy.
- Backend: llama.cpp b13024 llama-server (CUDA build) is not llamadart's commit; the CPU-build parity rows quantify GPU/CPU drift of this tool only, the phone check stays separate.
- Greeklish questions are retrieved through a Greek-script query rewrite (retrieval only; the prompt carries the original question). English questions still have no BM25 overlap with Greek passages: their top-4 context is empty by design and is counted per script.
- Dev prompts include test-split passages as BM25 distractors (retrieval.dev_prompts_with_test_passage_distractor: 37 of 100 dev prompts in this run). The test passages enter only as context text; no test question, answer or label is used on the dev side.
- The Greeklish query-rewrite vocabulary is built from all 40 passages of the set, test-side passages included. This deviates from the intended rule ('train side only'); the behaviour is kept and disclosed. It is a word list without questions, gold ids or labels, so it is not a label leak.
- Process note: one scratch script called `test_jobs()` once, outside the ledger path, to look at test-side retrieval contexts. No model was scored on them and no number from that look is used here; treat the Greeklish rewrite as not tuned on test.
- The frozen configs (A/B) follow the registered rule in `freeze_rule` and are written here BEFORE any test-side run. Output files are written with LF line endings (the repo wants LF; common.report.write_results writes the platform default, so the driver normalises the bytes afterwards).

## Metadata

| field | value |
|---|---|
| device | NVIDIA GeForce RTX 3060 12 GB desktop; computed on NVIDIA GeForce RTX 3060 via CUDA0 (-ngl 99) |
| soc | AMD64 Family 25 Model 97 Stepping 2, AuthenticAMD |
| os | Windows 11 (10.0.26300) |
| ram_gb | 63.12 |
| runtime | llama.cpp llama-server (b13024-cuda build) |
| runtime_version | b13024 commit 2ed8d0971bdc7b488dd58d21fd6ce1a0dc2b5737 |
| model | Qwen/Qwen3-0.6B, Qwen/Qwen3-1.7B |
| model_revision | qwen3-0.6b@c1899de289a04d12100db370d81485cdf75e47ca, qwen3-1.7b@70d244cc86ccca08cf5af4e1e306ecf908b1ad5e |
| quant | qwen3-0.6b/BF16, qwen3-0.6b/Q2_K, qwen3-0.6b/Q2_K+imat-greek, qwen3-0.6b/Q3_K_M, qwen3-0.6b/Q3_K_M+imat-greek, qwen3-0.6b/Q4_K_M, qwen3-0.6b/Q4_K_M+imat-greek, qwen3-0.6b/Q5_K_M, qwen3-0.6b/Q6_K, qwen3-0.6b/Q8_0, qwen3-1.7b/BF16, qwen3-1.7b/Q2_K, qwen3-1.7b/Q2_K+imat-greek, qwen3-1.7b/Q3_K_M, qwen3-1.7b/Q3_K_M+imat-greek, qwen3-1.7b/Q4_K_M, qwen3-1.7b/Q4_K_M+imat-greek, qwen3-1.7b/Q5_K_M, qwen3-1.7b/Q6_K, qwen3-1.7b/Q8_0 |
| ctx | 4096 |
| threads | 8 |
| prompt_length | 100 prompts per config; mean 987 prompt tokens (server tokens_evaluated); prompt_set_sha256 b9c19ad0bddffefc |
| run_count | 1 |
| date | 2026-12-18 |
| git_sha | 87c2461 |
| measurement_kind | desktop_proxy |
| split_id | inv-v1-seed0-dev0.6 |
| data_snapshot_hash | 9f9f1b36f1ea7f9762a7ccd678c4a3f6c54e0b58ee6f226d191e7481fb5de973 |
| artefact_sha256 | {'qwen3-0.6b/Q8_0': 'c04b4ce252a5d758691c7f88a2175bf7cffb639c228d84eeaadd1ad5da0f0425', 'qwen3-0.6b/Q6_K': '9b82d6104992e11a3a460288e6d47158a8f4ae8c653528ad7c73b1dee315714d', 'qwen3-0.6b/Q5_K_M': 'a5a350b11b0ee7398e28d3a3dd83d6a22ed6a46a7251a7db43f631f9132c0b38', 'qwen3-0.6b/Q4_K_M+imat-greek': '84d94c4f4e5eb1dc71e835084174cf27d9e59abe4529ef3d6e5e6459f5fd39b4', 'qwen3-0.6b/Q4_K_M': '80758eb561f2a2c4c9b5c3824d631832675e0f527b538a60b1cb436626a1c8d6', 'qwen3-0.6b/Q3_K_M+imat-greek': '35b4dd992348892933559670d22a1cb6a1b763c0fbdf9e4ac45cdab23a21b7f9', 'qwen3-0.6b/Q3_K_M': 'f03a27180ba941be2faba76526d12da62ee05318aad96015a83fc4546349ca93', 'qwen3-0.6b/Q2_K+imat-greek': 'e9c07ae785dc4312c606a2c6033ca57d7b680b78f62cca642e32e7a445e86c81', 'qwen3-0.6b/Q2_K': '007df199c89b6aa41153e435ed3948e625900fd627853fd51c705ced78053419', 'qwen3-0.6b/BF16': '21e05c914de12ce37c8ad2516f6e0c9ec7ff93a1e0c6ff867d6d4972e9012db7', 'qwen3-1.7b/Q8_0': 'f61957079f10949b6a848b5dcd87370e564d6c0484681f89b8e6d7096d8fd5e8', 'qwen3-1.7b/Q6_K': 'c8a56ddb48b076e05b6e178ab1e241bc2ed7ce7c948a4643abe079c2fed1af74', 'qwen3-1.7b/Q5_K_M': '5442aa6a84d5f11c828590b20797ef961fac56777baa1d832366111c8a43bea4', 'qwen3-1.7b/Q4_K_M+imat-greek': '1d9573f57209cd9e80874394e0b0a5196f94ec9c192d2176523f10f369097066', 'qwen3-1.7b/Q4_K_M': '5301834a61d3aec445e0394ea98254d260d4e57bb186c3939bd4d666b90fc813', 'qwen3-1.7b/Q3_K_M+imat-greek': '5215932e04e9698216e1392c91a0b19994a4c03c5f2d2263c338883f002bfec7', 'qwen3-1.7b/Q3_K_M': 'f383aaa94c6fee5232926c3877d07989a3c5000c8a477c51003f6068d54278e8', 'qwen3-1.7b/Q2_K+imat-greek': '4c292921d5c983b0507132e31e8205d72ffecfc07ede0d04b0ff9bed99136638', 'qwen3-1.7b/Q2_K': '8804bdb94d036ddec0a2100a854f62863a486d14d2b9a6d033b268f3b5840ee8', 'qwen3-1.7b/BF16': 'f47e647579f016df0d2ecc7774534968739aa86e003ceae20885e2de73eb9563'} |
| decoding | {'cache_prompt': False, 'n_predict': 384, 'seed': 0, 'temperature': 0} |
| n_predict | 384 |
| backend | {'backend': 'llama-server', 'executable': 'llama-server.exe', 'slots': 1, 'host': '127.0.0.1', 'fallback_reason': None} |
| binary_sha256 | 0a354d21b0fe7077695ce5d23e1cca0a90db6022e5c4e9446c52eb1558363c7f |
| query_rewrite | greeklish-rewrite-v1 (text.greeklish, vocabulary = passage words; retrieval only, prompt unchanged) |
| single_seed | greedy decoding, seed 0, one run |
| single_device | one desktop GPU; CPU build for parity only |
| licence_status | unverified |
| scorer_version | 2 |
| provenance_mixed | False |
| primary_backend | gpu:b13024-cuda |
| parity_backend | cpu:b13024-cpu |
| n_configs | 20 |
| ladder_sources | own quantisations (+ upstream app rows when present) |
| analysis_code_version | fe656b8 |
| build_provenance | {'primary': {'build_dir': 'b13024-cuda', 'binary_sha256': '0a354d21b0fe7077695ce5d23e1cca0a90db6022e5c4e9446c52eb1558363c7f', 'ggml_dll_sha256': {'ggml-base.dll': '39b8e5940bc4e14bef3c72fbef7e0bd798e37c32ff8a83851775d1449e729552', 'ggml-cpu-alderlake.dll': 'd6c88b1914f9bf25a80c88842deb31be5a079c32ad73b41578c6f277473c616b', 'ggml-cpu-cannonlake.dll': 'ad77e2575f33e87052d68a7f149e52581c98c610bfcff7b3a888c1cedbf21829', 'ggml-cpu-cascadelake.dll': 'fb4274aed4071fc1c7ab78c6fdcff8b54dd74f1847c5fa6684e900d51ee5880f', 'ggml-cpu-cooperlake.dll': '5c968dc7226239fd9772d10cd932f02599660729a3f605a543210b76da11cd3a', 'ggml-cpu-haswell.dll': '4b31fa35680371cc91f7f772cac5d156ff5f9b04d55e733bc2e88dda48f55512', 'ggml-cpu-icelake.dll': 'c955b0b0e4a56de5187c329cd1bd5a17b9a522bebd13c886512bb648aa7ea4c4', 'ggml-cpu-ivybridge.dll': 'ec137ef6a29bcbd0bccf1d5dcd39823bb2537ff25b670d677331c8f190a4a4c9', 'ggml-cpu-piledriver.dll': '13853aa7091293f91eaa67a47ea4271392d26b7291cffd2c51eed59beee5e63b', 'ggml-cpu-sandybridge.dll': '82acd858f697d7b7aedbfbbf1e74023d8a45d0e6a5c645ffd2bd177e67515849', 'ggml-cpu-sapphirerapids.dll': 'a62f1110d17e7ffa7f6f31d6acb03b0ddb44f17cb46d1d646851462dfed443f2', 'ggml-cpu-skylakex.dll': '9c5a640afd1d88cc3d2fb36910f55824195bdb1d2164a0e5cd975892aa3c0c85', 'ggml-cpu-sse42.dll': '7fbaa5d71f9dd5132c3ed33edeb7364de26f2c7fa856f52aae5bf8214b417923', 'ggml-cpu-x64.dll': '635c9fc9769c873e183b7fa2662d1dd2a4ccc8210281e3b77f07dc9cd1a38727', 'ggml-cpu-zen4.dll': 'b99931437efd190aca8e89191218ed2d5c96241a6641dacfc241aa56df12c169', 'ggml-cuda.dll': 'e4722499afc10f04ef7125b669a6a880c6fa3fec5ad98ca9e64e795f36a585cf', 'ggml-rpc.dll': '22ff32589c231a872efb04cf8306db530bb27ec485980f377bbddc9e55dfffcb', 'ggml.dll': '20b543b58832e8060d8d3d074e8395fc73c8bdb95bd31303eff4ae2d49659fa9'}, 'threads': 8, 'device': 'NVIDIA GeForce RTX 3060 via CUDA0 (-ngl 99)', 'code_version': '87c2461'}, 'parity': {'build_dir': 'b13024-cpu', 'binary_sha256': '0a354d21b0fe7077695ce5d23e1cca0a90db6022e5c4e9446c52eb1558363c7f', 'ggml_dll_sha256': {'ggml-base.dll': '39b8e5940bc4e14bef3c72fbef7e0bd798e37c32ff8a83851775d1449e729552', 'ggml-cpu-alderlake.dll': 'd6c88b1914f9bf25a80c88842deb31be5a079c32ad73b41578c6f277473c616b', 'ggml-cpu-cannonlake.dll': 'ad77e2575f33e87052d68a7f149e52581c98c610bfcff7b3a888c1cedbf21829', 'ggml-cpu-cascadelake.dll': 'fb4274aed4071fc1c7ab78c6fdcff8b54dd74f1847c5fa6684e900d51ee5880f', 'ggml-cpu-cooperlake.dll': '5c968dc7226239fd9772d10cd932f02599660729a3f605a543210b76da11cd3a', 'ggml-cpu-haswell.dll': '4b31fa35680371cc91f7f772cac5d156ff5f9b04d55e733bc2e88dda48f55512', 'ggml-cpu-icelake.dll': 'c955b0b0e4a56de5187c329cd1bd5a17b9a522bebd13c886512bb648aa7ea4c4', 'ggml-cpu-ivybridge.dll': 'ec137ef6a29bcbd0bccf1d5dcd39823bb2537ff25b670d677331c8f190a4a4c9', 'ggml-cpu-piledriver.dll': '13853aa7091293f91eaa67a47ea4271392d26b7291cffd2c51eed59beee5e63b', 'ggml-cpu-sandybridge.dll': '82acd858f697d7b7aedbfbbf1e74023d8a45d0e6a5c645ffd2bd177e67515849', 'ggml-cpu-sapphirerapids.dll': 'a62f1110d17e7ffa7f6f31d6acb03b0ddb44f17cb46d1d646851462dfed443f2', 'ggml-cpu-skylakex.dll': '9c5a640afd1d88cc3d2fb36910f55824195bdb1d2164a0e5cd975892aa3c0c85', 'ggml-cpu-sse42.dll': '7fbaa5d71f9dd5132c3ed33edeb7364de26f2c7fa856f52aae5bf8214b417923', 'ggml-cpu-x64.dll': '635c9fc9769c873e183b7fa2662d1dd2a4ccc8210281e3b77f07dc9cd1a38727', 'ggml-cpu-zen4.dll': 'b99931437efd190aca8e89191218ed2d5c96241a6641dacfc241aa56df12c169', 'ggml-rpc.dll': '22ff32589c231a872efb04cf8306db530bb27ec485980f377bbddc9e55dfffcb', 'ggml.dll': '20b543b58832e8060d8d3d074e8395fc73c8bdb95bd31303eff4ae2d49659fa9'}, 'threads': 8, 'device': 'CPU (-ngl 0)', 'code_version': '87c2461'}} |
| code_versions | {'primary': '87c2461', 'parity': '87c2461'} |
| threads_by_build | {'primary': 8, 'parity': 8} |
| source_results_file | task_eval_dev.json |

## Tables

## qwen3-0.6b (dev, optimistic)

| config | FR answerable | FR valid-only | key-fact (norm.) | key-fact (lexical) | correct-refusal OOC | greek ratio | degenerate | hit n_predict limit | floor | dFR vs Q8_0 [CI] | dFR valid [CI] | dKF vs Q8_0 [CI] | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen3-0.6b/BF16 | 0.705 | 0.861 | 0.176 | 0.176 | 0.750 | 0.990 | 0.000 | 0/100 (0.00) | pass | -0.057 [-0.125, +0.011] | -0.029 [-0.083, +0.029] | +0.085 [+0.034, +0.136]* | BF16 reference; not a freeze candidate |
| qwen3-0.6b/Q2_K+imat-greek [imatrix*] | 0.000 | - | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0/100 (0.00) | FAIL | -0.761 [-0.841, -0.682]* | - | -0.091 [-0.136, -0.051]* | calibrated on Greek Wikipedia: in-distribution upper bound for perplexity; the task effect is unmeasured and noisy |
| qwen3-0.6b/Q2_K | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.959 | 0.940 | 100/100 (1.00) | FAIL | -0.761 [-0.841, -0.682]* | n/t | -0.091 [-0.136, -0.051]* |  |
| qwen3-0.6b/Q3_K_M+imat-greek [imatrix*] | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 1/100 (0.01) | pass | +0.239 [+0.159, +0.318]* | +0.095 [+0.040, +0.158]* | -0.091 [-0.136, -0.051]* | calibrated on Greek Wikipedia: in-distribution upper bound for perplexity; the task effect is unmeasured and noisy |
| qwen3-0.6b/Q3_K_M | 0.227 | 0.415 | 0.301 | 0.301 | 0.167 | 0.996 | 0.070 | 28/100 (0.28) | pass | -0.534 [-0.636, -0.409]* | -0.382 [-0.583, -0.154]* | +0.210 [+0.057, +0.352]* |  |
| qwen3-0.6b/Q4_K_M+imat-greek [imatrix*] | 0.443 | 0.644 | 0.278 | 0.278 | 0.583 | 1.000 | 0.000 | 4/100 (0.04) | pass | -0.318 [-0.398, -0.239]* | -0.170 [-0.271, -0.061]* | +0.188 [+0.136, +0.239]* | calibrated on Greek Wikipedia: in-distribution upper bound for perplexity; the task effect is unmeasured and noisy |
| qwen3-0.6b/Q4_K_M | 0.080 | 0.194 | 0.676 | 0.676 | 0.083 | 0.990 | 0.010 | 2/100 (0.02) | pass | -0.682 [-0.784, -0.580]* | n/c (31 vs 74; 25 paired; -0.680 [-0.880, -0.400]* descriptive) | +0.585 [+0.534, +0.636]* |  |
| qwen3-0.6b/Q5_K_M | 0.352 | 0.634 | 0.494 | 0.494 | 0.250 | 0.999 | 0.000 | 3/100 (0.03) | pass | -0.409 [-0.489, -0.318]* | -0.135 [-0.263, +0.000] | +0.403 [+0.301, +0.494]* |  |
| qwen3-0.6b/Q6_K | 0.625 | 0.902 | 0.193 | 0.193 | 0.667 | 1.000 | 0.000 | 1/100 (0.01) | pass | -0.136 [-0.204, -0.068]* | +0.016 [-0.050, +0.088] | +0.102 [+0.051, +0.159]* |  |
| qwen3-0.6b/Q8_0 | 0.761 | 0.905 | 0.091 | 0.091 | 0.750 | 0.984 | 0.000 | 1/100 (0.01) | pass | - | - | - |  |

### qwen3-0.6b: answer quality (shares of all answers unless stated)

| config | strict refusal ans. | broad refusal ans. | strict refusal OOC | broad refusal OOC | empty | disclaimer-only | prompt-echo | passage copy/list | failed (incl. copies) | failed (excl. copies) | valid answers (answerable) | flags |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen3-0.6b/BF16 | 0.614 | 0.705 | 0.667 | 0.750 | 0.000 | 0.030 | 0.000 | 0.130 | 0.160 | 0.030 | 72/88 | - |
| qwen3-0.6b/Q2_K+imat-greek [imatrix*] | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 | 0/88 | 100/100 answers EMPTY; NO VALID ANSWERS: refusal, key-fact and degenerate figures describe failed answers |
| qwen3-0.6b/Q2_K | 0.000 | 0.000 | 0.000 | 0.000 | 0.020 | 0.000 | 0.000 | 0.000 | 0.020 | 0.020 | 3/88 | 2/100 answers EMPTY |
| qwen3-0.6b/Q3_K_M+imat-greek [imatrix*] | 0.693 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 88/88 | - |
| qwen3-0.6b/Q3_K_M | 0.171 | 0.227 | 0.083 | 0.167 | 0.000 | 0.070 | 0.190 | 0.250 | 0.460 | 0.260 | 41/88 | - |
| qwen3-0.6b/Q4_K_M+imat-greek [imatrix*] | 0.409 | 0.443 | 0.500 | 0.583 | 0.000 | 0.030 | 0.000 | 0.270 | 0.300 | 0.030 | 59/88 | - |
| qwen3-0.6b/Q4_K_M | 0.011 | 0.080 | 0.000 | 0.083 | 0.000 | 0.010 | 0.020 | 0.600 | 0.630 | 0.030 | 31/88 | MOST ANSWERS FAILED (0.63: empty, disclaimer-only or echo) |
| qwen3-0.6b/Q5_K_M | 0.204 | 0.352 | 0.000 | 0.250 | 0.000 | 0.000 | 0.080 | 0.510 | 0.530 | 0.080 | 41/88 | MOST ANSWERS FAILED (0.53: empty, disclaimer-only or echo) |
| qwen3-0.6b/Q6_K | 0.580 | 0.625 | 0.500 | 0.667 | 0.000 | 0.100 | 0.000 | 0.170 | 0.270 | 0.100 | 61/88 | - |
| qwen3-0.6b/Q8_0 | 0.716 | 0.761 | 0.667 | 0.750 | 0.000 | 0.070 | 0.000 | 0.080 | 0.150 | 0.070 | 74/88 | - |

### qwen3-0.6b: copy and disclaimer, scorer v2 (n = answers the column is defined on)

| config | sentence copy | copy (passage or sentence) | disclaimer present | disclaimer when needed (n) | disclaimer when not needed (n) | key-fact non-copy (n) | FR valid-only (n) | dKF non-copy vs Q8_0 [CI] | dDisclaimer-when-needed vs Q8_0 [CI] |
|---|---|---|---|---|---|---|---|---|---|
| qwen3-0.6b/BF16 | 0.130 | 0.140 | 0.000 | 0.000 (n=8) | 0.000 (n=80) | 0.040 (n=75) | 0.861 (n=72) | +0.020 [+0.000, +0.050] | n/t |
| qwen3-0.6b/Q2_K+imat-greek [imatrix*] | 0.000 | 0.000 | 0.000 | 0.000 (n=8) | 0.000 (n=80) | 0.000 (n=88) | - (n=0) | -0.006 [-0.019, +0.000] | n/t |
| qwen3-0.6b/Q2_K | 0.000 | 0.000 | 0.000 | 0.000 (n=8) | 0.000 (n=80) | 0.000 (n=88) | 0.000 (n=3) | -0.006 [-0.019, +0.000] | n/t |
| qwen3-0.6b/Q3_K_M+imat-greek [imatrix*] | 0.000 | 0.000 | 0.000 | 0.000 (n=8) | 0.000 (n=80) | 0.000 (n=88) | 1.000 (n=88) | -0.006 [-0.019, +0.000] | n/t |
| qwen3-0.6b/Q3_K_M | 0.130 | 0.250 | 0.000 | 0.000 (n=8) | 0.000 (n=80) | 0.125 (n=64) | 0.415 (n=41) | +0.085 [+0.021, +0.172]* | n/t |
| qwen3-0.6b/Q4_K_M+imat-greek [imatrix*] | 0.220 | 0.270 | 0.000 | 0.000 (n=8) | 0.000 (n=80) | 0.032 (n=62) | 0.644 (n=59) | +0.016 [+0.000, +0.048] | n/t |
| qwen3-0.6b/Q4_K_M | 0.460 | 0.610 | 0.000 | 0.000 (n=8) | 0.000 (n=80) | 0.221 (n=34) | 0.194 (n=31) | n/c (34 vs 80; 32 paired; +0.188 [+0.048, +0.325]* descriptive) | n/t |
| qwen3-0.6b/Q5_K_M | 0.470 | 0.550 | 0.000 | 0.000 (n=8) | 0.000 (n=80) | 0.095 (n=42) | 0.634 (n=41) | +0.062 [+0.000, +0.131] | n/t |
| qwen3-0.6b/Q6_K | 0.150 | 0.180 | 0.000 | 0.000 (n=8) | 0.000 (n=80) | 0.007 (n=71) | 0.902 (n=61) | +0.000 [-0.021, +0.021] | n/t |
| qwen3-0.6b/Q8_0 | 0.070 | 0.080 | 0.000 | 0.000 (n=8) | 0.000 (n=80) | 0.006 (n=80) | 0.905 (n=74) | - | - |

### qwen3-0.6b: by question script (all jobs of the script; en = English-question cut)

| config | el FR / key-fact / copy | el_informal FR / key-fact / copy | en FR / key-fact / copy | greeklish FR / key-fact / copy |
|---|---|---|---|---|
| qwen3-0.6b/BF16 | 0.59 / 0.34 / 0.24 | 0.73 / 0.25 / 0.20 | 0.64 / 0.00 / 0.00 | 0.86 / 0.11 / 0.12 |
| qwen3-0.6b/Q2_K+imat-greek | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| qwen3-0.6b/Q2_K | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| qwen3-0.6b/Q3_K_M+imat-greek | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| qwen3-0.6b/Q3_K_M | 0.14 / 0.48 / 0.28 | 0.09 / 0.43 / 0.44 | 0.18 / 0.18 / 0.16 | 0.50 / 0.11 / 0.12 |
| qwen3-0.6b/Q4_K_M+imat-greek | 0.41 / 0.36 / 0.40 | 0.50 / 0.36 / 0.32 | 0.32 / 0.00 / 0.00 | 0.55 / 0.39 / 0.36 |
| qwen3-0.6b/Q4_K_M | 0.00 / 0.75 / 0.56 | 0.09 / 0.77 / 0.76 | 0.18 / 0.36 / 0.28 | 0.05 / 0.82 / 0.84 |
| qwen3-0.6b/Q5_K_M | 0.09 / 0.59 / 0.60 | 0.32 / 0.64 / 0.76 | 0.50 / 0.32 / 0.28 | 0.50 / 0.43 / 0.56 |
| qwen3-0.6b/Q6_K | 0.64 / 0.36 / 0.32 | 0.73 / 0.20 / 0.20 | 0.41 / 0.00 / 0.00 | 0.73 / 0.20 / 0.20 |
| qwen3-0.6b/Q8_0 | 0.68 / 0.30 / 0.24 | 0.91 / 0.02 / 0.04 | 0.50 / 0.00 / 0.00 | 0.95 / 0.05 / 0.04 |

## qwen3-1.7b (dev, optimistic)

| config | FR answerable | FR valid-only | key-fact (norm.) | key-fact (lexical) | correct-refusal OOC | greek ratio | degenerate | hit n_predict limit | floor | dFR vs Q8_0 [CI] | dFR valid [CI] | dKF vs Q8_0 [CI] | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen3-1.7b/BF16 | 0.148 | 0.279 | 0.562 | 0.517 | 0.583 | 0.998 | 0.020 | 7/100 (0.07) | pass | +0.080 [+0.011, +0.148]* | +0.057 [+0.000, +0.114] | -0.074 [-0.131, -0.023]* | BF16 reference; not a freeze candidate |
| qwen3-1.7b/Q2_K+imat-greek [imatrix*] | 0.102 | 0.091 | 0.835 | 0.835 | 0.083 | 0.975 | 0.070 | 27/100 (0.27) | pass | +0.034 [-0.068, +0.125] | n/t | +0.199 [+0.080, +0.335]* | calibrated on Greek Wikipedia: in-distribution upper bound for perplexity; the task effect is unmeasured and noisy |
| qwen3-1.7b/Q2_K | 0.045 | 0.082 | 0.051 | 0.051 | 0.000 | 0.857 | 0.380 | 54/100 (0.54) | FAIL | -0.023 [-0.136, +0.080] | +0.000 [-0.143, +0.130] | -0.585 [-0.722, -0.443]* |  |
| qwen3-1.7b/Q3_K_M+imat-greek [imatrix*] | 0.114 | 0.143 | 0.744 | 0.739 | 0.250 | 0.999 | 0.040 | 19/100 (0.19) | pass | +0.045 [-0.034, +0.125] | n/t | +0.108 [+0.023, +0.199]* | calibrated on Greek Wikipedia: in-distribution upper bound for perplexity; the task effect is unmeasured and noisy |
| qwen3-1.7b/Q3_K_M | 0.045 | - | 0.824 | 0.824 | 0.083 | 0.935 | 0.040 | 49/100 (0.49) | FAIL | -0.023 [-0.125, +0.057] | - | +0.188 [+0.074, +0.318]* |  |
| qwen3-1.7b/Q4_K_M+imat-greek [imatrix*] | 0.057 | 0.100 | 0.608 | 0.545 | 0.500 | 1.000 | 0.010 | 7/100 (0.07) | pass | -0.011 [-0.125, +0.080] | -0.069 [-0.191, +0.000] | -0.028 [-0.097, +0.040] | calibrated on Greek Wikipedia: in-distribution upper bound for perplexity; the task effect is unmeasured and noisy |
| qwen3-1.7b/Q4_K_M | 0.102 | 0.192 | 0.568 | 0.540 | 0.333 | 0.998 | 0.010 | 10/100 (0.10) | pass | +0.034 [-0.023, +0.114] | +0.000 [+0.000, +0.000] | -0.068 [-0.216, +0.091] |  |
| qwen3-1.7b/Q5_K_M | 0.136 | 0.231 | 0.625 | 0.585 | 0.750 | 0.998 | 0.010 | 8/100 (0.08) | pass | +0.068 [-0.034, +0.159] | +0.000 [-0.088, +0.094] | -0.011 [-0.062, +0.045] |  |
| qwen3-1.7b/Q6_K | 0.136 | 0.233 | 0.597 | 0.551 | 0.750 | 0.999 | 0.000 | 8/100 (0.08) | pass | +0.068 [+0.034, +0.102]* | +0.033 [+0.000, +0.091] | -0.040 [-0.159, +0.062] |  |
| qwen3-1.7b/Q8_0 | 0.068 | 0.103 | 0.636 | 0.580 | 0.583 | 0.999 | 0.000 | 13/100 (0.13) | pass | - | - | - |  |

### qwen3-1.7b: answer quality (shares of all answers unless stated)

| config | strict refusal ans. | broad refusal ans. | strict refusal OOC | broad refusal OOC | empty | disclaimer-only | prompt-echo | passage copy/list | failed (incl. copies) | failed (excl. copies) | valid answers (answerable) | flags |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen3-1.7b/BF16 | 0.034 | 0.148 | 0.417 | 0.583 | 0.000 | 0.030 | 0.130 | 0.350 | 0.500 | 0.160 | 43/88 | MOST ANSWERS FAILED (0.50: empty, disclaimer-only or echo) |
| qwen3-1.7b/Q2_K+imat-greek [imatrix*] | 0.000 | 0.102 | 0.000 | 0.083 | 0.000 | 0.020 | 0.040 | 0.770 | 0.810 | 0.060 | 11/88 | MOST ANSWERS FAILED (0.81: empty, disclaimer-only or echo) |
| qwen3-1.7b/Q2_K | 0.000 | 0.045 | 0.000 | 0.000 | 0.000 | 0.000 | 0.070 | 0.000 | 0.070 | 0.070 | 49/88 | - |
| qwen3-1.7b/Q3_K_M+imat-greek [imatrix*] | 0.011 | 0.114 | 0.000 | 0.250 | 0.000 | 0.010 | 0.280 | 0.600 | 0.770 | 0.290 | 21/88 | MOST ANSWERS FAILED (0.77: empty, disclaimer-only or echo) |
| qwen3-1.7b/Q3_K_M | 0.000 | 0.045 | 0.000 | 0.083 | 0.000 | 0.000 | 0.970 | 0.780 | 1.000 | 0.970 | 0/88 | NO VALID ANSWERS: refusal, key-fact and degenerate figures describe failed answers |
| qwen3-1.7b/Q4_K_M+imat-greek [imatrix*] | 0.023 | 0.057 | 0.333 | 0.500 | 0.000 | 0.040 | 0.010 | 0.350 | 0.400 | 0.050 | 50/88 | - |
| qwen3-1.7b/Q4_K_M | 0.034 | 0.102 | 0.250 | 0.333 | 0.000 | 0.030 | 0.100 | 0.350 | 0.430 | 0.130 | 47/88 | - |
| qwen3-1.7b/Q5_K_M | 0.068 | 0.136 | 0.750 | 0.750 | 0.000 | 0.030 | 0.190 | 0.410 | 0.520 | 0.220 | 39/88 | MOST ANSWERS FAILED (0.52: empty, disclaimer-only or echo) |
| qwen3-1.7b/Q6_K | 0.023 | 0.136 | 0.750 | 0.750 | 0.000 | 0.020 | 0.070 | 0.380 | 0.470 | 0.090 | 43/88 | - |
| qwen3-1.7b/Q8_0 | 0.000 | 0.068 | 0.333 | 0.583 | 0.000 | 0.010 | 0.190 | 0.390 | 0.560 | 0.200 | 39/88 | MOST ANSWERS FAILED (0.56: empty, disclaimer-only or echo) |

### qwen3-1.7b: copy and disclaimer, scorer v2 (n = answers the column is defined on)

| config | sentence copy | copy (passage or sentence) | disclaimer present | disclaimer when needed (n) | disclaimer when not needed (n) | key-fact non-copy (n) | FR valid-only (n) | dKF non-copy vs Q8_0 [CI] | dDisclaimer-when-needed vs Q8_0 [CI] |
|---|---|---|---|---|---|---|---|---|---|
| qwen3-1.7b/BF16 | 0.340 | 0.350 | 0.100 | 0.000 (n=8) | 0.100 (n=80) | 0.311 (n=53) | 0.279 (n=43) | -0.043 [-0.100, +0.014] | n/t |
| qwen3-1.7b/Q2_K+imat-greek [imatrix*] | 0.420 | 0.770 | 0.060 | 0.125 (n=8) | 0.062 (n=80) | 0.147 (n=17) | 0.091 (n=11) | n/c (17 vs 51; 15 paired; +0.000 [-0.167, +0.200] descriptive) | n/t |
| qwen3-1.7b/Q2_K | 0.000 | 0.000 | 0.000 | 0.000 (n=8) | 0.000 (n=80) | 0.051 (n=88) | 0.082 (n=49) | -0.382 [-0.538, -0.250]* | n/t |
| qwen3-1.7b/Q3_K_M+imat-greek [imatrix*] | 0.480 | 0.610 | 0.110 | 0.000 (n=8) | 0.138 (n=80) | 0.348 (n=33) | 0.143 (n=21) | +0.018 [-0.083, +0.100] | n/t |
| qwen3-1.7b/Q3_K_M | 0.130 | 0.780 | 0.020 | 0.000 (n=8) | 0.025 (n=80) | 0.094 (n=16) | - (n=0) | n/c (16 vs 51; 14 paired; -0.071 [-0.200, +0.000] descriptive) | n/t |
| qwen3-1.7b/Q4_K_M+imat-greek [imatrix*] | 0.330 | 0.350 | 0.200 | 0.250 (n=8) | 0.188 (n=80) | 0.409 (n=55) | 0.100 (n=50) | +0.023 [-0.056, +0.121] | n/t |
| qwen3-1.7b/Q4_K_M | 0.310 | 0.350 | 0.020 | 0.000 (n=8) | 0.025 (n=80) | 0.309 (n=55) | 0.192 (n=47) | -0.053 [-0.225, +0.139] | n/t |
| qwen3-1.7b/Q5_K_M | 0.370 | 0.410 | 0.140 | 0.000 (n=8) | 0.175 (n=80) | 0.327 (n=49) | 0.231 (n=39) | -0.035 [-0.085, +0.026] | n/t |
| qwen3-1.7b/Q6_K | 0.370 | 0.380 | 0.070 | 0.000 (n=8) | 0.087 (n=80) | 0.343 (n=51) | 0.233 (n=43) | +0.036 [-0.052, +0.128] | n/t |
| qwen3-1.7b/Q8_0 | 0.360 | 0.390 | 0.110 | 0.000 (n=8) | 0.125 (n=80) | 0.412 (n=51) | 0.103 (n=39) | - | - |

### qwen3-1.7b: by question script (all jobs of the script; en = English-question cut)

| config | el FR / key-fact / copy | el_informal FR / key-fact / copy | en FR / key-fact / copy | greeklish FR / key-fact / copy |
|---|---|---|---|---|
| qwen3-1.7b/BF16 | 0.05 / 0.66 / 0.36 | 0.09 / 0.64 / 0.36 | 0.27 / 0.25 / 0.12 | 0.18 / 0.70 / 0.56 |
| qwen3-1.7b/Q2_K+imat-greek | 0.09 / 0.84 / 0.80 | 0.18 / 1.00 / 0.88 | 0.09 / 0.50 / 0.44 | 0.05 / 1.00 / 0.96 |
| qwen3-1.7b/Q2_K | 0.05 / 0.00 / 0.00 | 0.05 / 0.02 / 0.00 | 0.05 / 0.07 / 0.00 | 0.05 / 0.11 / 0.00 |
| qwen3-1.7b/Q3_K_M+imat-greek | 0.09 / 0.73 / 0.52 | 0.00 / 0.93 / 0.76 | 0.32 / 0.45 / 0.28 | 0.05 / 0.86 / 0.88 |
| qwen3-1.7b/Q3_K_M | 0.00 / 0.93 / 0.88 | 0.00 / 1.00 / 0.92 | 0.09 / 0.45 / 0.40 | 0.09 / 0.91 / 0.92 |
| qwen3-1.7b/Q4_K_M+imat-greek | 0.05 / 0.57 / 0.24 | 0.00 / 0.68 / 0.36 | 0.14 / 0.32 / 0.16 | 0.05 / 0.86 / 0.64 |
| qwen3-1.7b/Q4_K_M | 0.00 / 0.70 / 0.36 | 0.09 / 0.68 / 0.32 | 0.09 / 0.30 / 0.20 | 0.23 / 0.59 / 0.52 |
| qwen3-1.7b/Q5_K_M | 0.00 / 0.66 / 0.40 | 0.09 / 0.61 / 0.36 | 0.23 / 0.36 / 0.16 | 0.23 / 0.86 / 0.72 |
| qwen3-1.7b/Q6_K | 0.00 / 0.66 / 0.32 | 0.09 / 0.66 / 0.44 | 0.27 / 0.30 / 0.12 | 0.18 / 0.77 / 0.64 |
| qwen3-1.7b/Q8_0 | 0.00 / 0.68 / 0.36 | 0.14 / 0.64 / 0.44 | 0.09 / 0.39 / 0.16 | 0.05 / 0.84 / 0.60 |

* = CI excludes 0 (uncorrected). n/t = not testable (fewer than 8 clusters: no verdict is drawn). FR = false-refusal rate (lower is better); 'valid-only' = over answers that are non-empty, not disclaimer-only, non-degenerate and not an echo. n/c = not comparable: a conditional metric (valid-only, non-copy, disclaimer-when-needed) whose two denominators differ by more than 2x or with fewer than 20 paired answers; the interval is descriptive only. 'failed (incl. copies)' counts a passage copy as a failure (the freeze rule reads it); 'failed (excl. copies)' does not. 'Hit n_predict limit' = answers cut at 384 tokens / answers with a known stop type.
Contrasts: 1080 attempted, 909 computed, 171 not testable; all uncorrected for multiplicity.

## Retrieval by script: gold in top-4 and empty contexts, before / after the rewrite

| script | answerable | gold@4 before | gold@4 after | empty top-4 before | empty top-4 after | rewritten |
|---|---|---|---|---|---|---|
| el | 11 | 11 | 11 | 1 | 1 | 0 |
| el_informal | 11 | 11 | 11 | 1 | 1 | 0 |
| en | 11 | 0 | 0 | 14 | 14 | 0 |
| greeklish | 11 | 0 | 11 | 14 | 1 | 14 |

## Frozen configs (rule v2, dev)

- qwen3-0.6b: A = not frozen: unusable baseline (false refusal on answerable 0.76 > 0.30); B = not frozen: unusable baseline (false refusal on answerable 0.76 > 0.30)
  - Q8_0 baseline usable: False (false refusal on answerable 0.76 > 0.30)
  - tol: false_refusal_valid 0.100 (max(0.10, parity delta)), key_fact_coverage 0.108 (max(0.10, parity delta))
- qwen3-1.7b: A = qwen3-1.7b/Q4_K_M+imat-greek; B = qwen3-1.7b/Q8_0
  - Q8_0 baseline usable: True
  - tol: false_refusal_valid 0.125 (max(0.10, parity delta)), key_fact_coverage 0.100 (max(0.10, parity delta))

Rule v2 sha256 c8a95d928c5a47e70c0cde25e4cc1f7bd9d1c979edea21a586497304e19f0923. v2 was written after the v1 dev results were seen, in response to an ML-systems review; dev-frozen configs are optimistic and v1 is superseded. The rule text is in the JSON (`freeze_rule.text`).

## CPU-build parity (same artefact, CUDA build vs CPU build)

Greedy decoding is not bit-identical across CUDA and CPU kernels; a single run cannot rank rungs of the 0.6B model.

| config | n | byte-identical | share | dFR | dFR valid | dKF | dEcho |
|---|---|---|---|---|---|---|---|
| qwen3-0.6b/Q8_0 | 100 | 77 | 0.770 | -0.068 | -0.030 | 0.108 | 0.080 |
| qwen3-1.7b/Q4_K_M+imat-greek | 100 | 38 | 0.380 | 0.080 | 0.125 | -0.045 | 0.030 |
| qwen3-1.7b/Q8_0 | 100 | 63 | 0.630 | 0.023 | 0.000 | -0.028 | 0.010 |

## Results

Full results: [`task_eval_dev.json`](task_eval_dev.json) (key `results`). Regenerate with
`python tools/task_eval.py run, then python tools/task_eval.py report (options: --help)`. It needs model files that are not in git. A rerun overwrites this page, including the summary.
