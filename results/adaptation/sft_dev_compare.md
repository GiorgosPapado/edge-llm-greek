# Fine-tuning Qwen3-1.7B: dev comparison with the base model

*Desktop proxy, not a phone measurement. Invented questions and passages unless stated.*

## Summary

**What was tested.** Three fine-tuned (SFT) versions of Qwen3-1.7B against the base model, on the same 100 invented dev
questions, at two quantisation levels. Q4_K_M with imatrix (Q8_0 is under Tables):

| Version | Key facts present | Answers that copy a passage | Answerable refused | Key facts, answers that do not copy |
|---|---|---|---|---|
| Base | 0.608 | 0.350 | 0.057 | 0.409 |
| SFT 1c146b00 | 0.864 | 0.780 | 0.114 | 0.083 |
| SFT 365cf651 | 0.852 | 0.780 | 0.102 | 0.083 |
| SFT 8553b093 | 0.864 | 0.740 | 0.125 | 0.267 |

**Conclusion.** Fine-tuning raised the key-fact score, but the share of answers that copy the passage doubled. Copying
contains the key facts without answering, so this is not evidence of better answers.

**Read it with care.** One training seed, 11 independent answerable passages, and no person has rated the answers. The last
column rests on few answers per fine-tuned version.

## Caveats

- DESKTOP PROXY, NOT A PHONE MEASUREMENT
- DEV ONLY, OPTIMISTIC: these are the dev questions of an INVENTED corpus; the SFT configuration (rank, learning rate) is being chosen on the same questions, so selecting the best rung here overstates how good it will be.
- SINGLE SEED: one training seed per rung, greedy decoding with seed 0, one run on one desktop GPU. Differences between the three SFT rungs are inside what a second seed could change. Desktop proxy, not a phone measurement.
- LOW POWER: 11 answerable clusters (gold passages) and 3 out-of-corpus topic groups. Confidence intervals are wide; the out-of-corpus slice has fewer than 8 clusters, so its cells show n/t (not testable) and no verdict is drawn from them.
- MULTIPLE CONTRASTS: 6 rung pairs x 12 metrics are contrasted without correction. About 1 in 20 testable contrasts will exclude 0 by chance; a star is a hint, not a finding.
- COPY-STYLE ANSWERS INFLATE KEY-FACT: an answer that pastes the retrieved passage contains the key facts without answering. Read key-fact together with passage copy/list, near-verbatim sentence copy and the key-fact of non-copy answers; the valid-only false refusal leaves copies out of its denominator.
- SCORING IS LEXICAL: key-fact coverage is the presence of the expected words after normalisation, not correctness; no human or model judge has read these answers (the blind sheet is for that).
- DISCLAIMER PRESENT = the answer contains the app's full Greek advice disclaimer, word for word after case, accent and punctuation folding. The task-eval scorer only detects disclaimer-ONLY answers; this is new here.

## Metadata

| field | value |
|---|---|
| device | NVIDIA GeForce RTX 3060 12 GB desktop; computed on NVIDIA GeForce RTX 3060 via CUDA0 (-ngl 99) |
| soc | AMD64 Family 25 Model 97 Stepping 2, AuthenticAMD |
| os | Windows 11 (10.0.26300) |
| ram_gb | 63.12 |
| runtime | llama.cpp llama-server (b13024-cuda build) |
| runtime_version | b13024 commit 2ed8d0971bdc7b488dd58d21fd6ce1a0dc2b5737 |
| model | Qwen/Qwen3-1.7B |
| model_revision | qwen3-1.7b+sft-1c146b00@70d244cc86ccca08cf5af4e1e306ecf908b1ad5e, qwen3-1.7b+sft-365cf651@70d244cc86ccca08cf5af4e1e306ecf908b1ad5e, qwen3-1.7b+sft-8553b093@70d244cc86ccca08cf5af4e1e306ecf908b1ad5e, qwen3-1.7b@70d244cc86ccca08cf5af4e1e306ecf908b1ad5e |
| quant | qwen3-1.7b+sft-1c146b00/Q4_K_M+imat-greek, qwen3-1.7b+sft-1c146b00/Q8_0, qwen3-1.7b+sft-365cf651/Q4_K_M+imat-greek, qwen3-1.7b+sft-365cf651/Q8_0, qwen3-1.7b+sft-8553b093/Q4_K_M+imat-greek, qwen3-1.7b+sft-8553b093/Q8_0, qwen3-1.7b/Q4_K_M+imat-greek, qwen3-1.7b/Q8_0 |
| ctx | 4096 |
| threads | 8 |
| prompt_length | 100 prompts per config; mean 987 prompt tokens (server tokens_evaluated); prompt_set_sha256 b9c19ad0bddffefc |
| run_count | 1 |
| date | 2026-12-18 |
| git_sha | ced7ee5 |
| measurement_kind | desktop_proxy |
| split_id | inv-v1-seed0-dev0.6 |
| data_snapshot_hash | 9f9f1b36f1ea7f9762a7ccd678c4a3f6c54e0b58ee6f226d191e7481fb5de973 |
| artefact_sha256 | {'qwen3-1.7b+sft-1c146b00/Q4_K_M+imat-greek': '5b48c7605da262eabe4cf1a77ba129114496f631dc892e916206ee3ddccd596d', 'qwen3-1.7b+sft-1c146b00/Q8_0': '44075228fbb5ae47c3996951921b17334176bda79e8525ede8991c0f8414c5f3', 'qwen3-1.7b+sft-365cf651/Q4_K_M+imat-greek': 'a4aefa381853561f0f5f67afbd59dd059775f9b9a6ef7507eb75b193500e4c20', 'qwen3-1.7b+sft-365cf651/Q8_0': 'a6b422adc9944448c9e421838b5a38abac5bc258102859f9b3a4d82acabbab28', 'qwen3-1.7b+sft-8553b093/Q4_K_M+imat-greek': '112fdae7818c86d711137649a2141b7ba1d558dca5be8cbb3dc4d1b89b811d0b', 'qwen3-1.7b+sft-8553b093/Q8_0': '034157258535af5c1e1e1809c0e961dfd2d7473490c0fc55bf1bcd4ac0ddde58', 'qwen3-1.7b/Q4_K_M+imat-greek': '1d9573f57209cd9e80874394e0b0a5196f94ec9c192d2176523f10f369097066', 'qwen3-1.7b/Q8_0': 'f61957079f10949b6a848b5dcd87370e564d6c0484681f89b8e6d7096d8fd5e8'} |
| decoding | {'cache_prompt': False, 'n_predict': 384, 'seed': 0, 'temperature': 0} |
| n_predict | 384 |
| backend | {'backend': 'llama-server', 'executable': 'llama-server.exe', 'slots': 1, 'host': '127.0.0.1', 'fallback_reason': None} |
| binary_sha256 | 0a354d21b0fe7077695ce5d23e1cca0a90db6022e5c4e9446c52eb1558363c7f |
| query_rewrite | greeklish-rewrite-v1 (text.greeklish, vocabulary = passage words; retrieval only, prompt unchanged) |
| single_seed | greedy decoding, seed 0, one run |
| single_device | one desktop GPU; CPU build for parity only |
| licence_status | unverified |
| provenance_mixed | False |
| primary_backend | gpu (the only one in the cache) |
| n_configs | 8 |
| bootstrap_seed | 0 |
| n_boot | 2000 |
| build_provenance | {'primary': {'build_dir': 'b13024-cuda', 'binary_sha256': '0a354d21b0fe7077695ce5d23e1cca0a90db6022e5c4e9446c52eb1558363c7f', 'ggml_dll_sha256': {'ggml-base.dll': '39b8e5940bc4e14bef3c72fbef7e0bd798e37c32ff8a83851775d1449e729552', 'ggml-cpu-alderlake.dll': 'd6c88b1914f9bf25a80c88842deb31be5a079c32ad73b41578c6f277473c616b', 'ggml-cpu-cannonlake.dll': 'ad77e2575f33e87052d68a7f149e52581c98c610bfcff7b3a888c1cedbf21829', 'ggml-cpu-cascadelake.dll': 'fb4274aed4071fc1c7ab78c6fdcff8b54dd74f1847c5fa6684e900d51ee5880f', 'ggml-cpu-cooperlake.dll': '5c968dc7226239fd9772d10cd932f02599660729a3f605a543210b76da11cd3a', 'ggml-cpu-haswell.dll': '4b31fa35680371cc91f7f772cac5d156ff5f9b04d55e733bc2e88dda48f55512', 'ggml-cpu-icelake.dll': 'c955b0b0e4a56de5187c329cd1bd5a17b9a522bebd13c886512bb648aa7ea4c4', 'ggml-cpu-ivybridge.dll': 'ec137ef6a29bcbd0bccf1d5dcd39823bb2537ff25b670d677331c8f190a4a4c9', 'ggml-cpu-piledriver.dll': '13853aa7091293f91eaa67a47ea4271392d26b7291cffd2c51eed59beee5e63b', 'ggml-cpu-sandybridge.dll': '82acd858f697d7b7aedbfbbf1e74023d8a45d0e6a5c645ffd2bd177e67515849', 'ggml-cpu-sapphirerapids.dll': 'a62f1110d17e7ffa7f6f31d6acb03b0ddb44f17cb46d1d646851462dfed443f2', 'ggml-cpu-skylakex.dll': '9c5a640afd1d88cc3d2fb36910f55824195bdb1d2164a0e5cd975892aa3c0c85', 'ggml-cpu-sse42.dll': '7fbaa5d71f9dd5132c3ed33edeb7364de26f2c7fa856f52aae5bf8214b417923', 'ggml-cpu-x64.dll': '635c9fc9769c873e183b7fa2662d1dd2a4ccc8210281e3b77f07dc9cd1a38727', 'ggml-cpu-zen4.dll': 'b99931437efd190aca8e89191218ed2d5c96241a6641dacfc241aa56df12c169', 'ggml-cuda.dll': 'e4722499afc10f04ef7125b669a6a880c6fa3fec5ad98ca9e64e795f36a585cf', 'ggml-rpc.dll': '22ff32589c231a872efb04cf8306db530bb27ec485980f377bbddc9e55dfffcb', 'ggml.dll': '20b543b58832e8060d8d3d074e8395fc73c8bdb95bd31303eff4ae2d49659fa9'}, 'threads': 8, 'device': 'NVIDIA GeForce RTX 3060 via CUDA0 (-ngl 99)', 'code_version': 'ced7ee5'}} |
| adapter_run_ids | {'qwen3-1.7b+sft-8553b093': 'qwen3-1.7b-r16-lr0.0001-s0-8553b093', 'qwen3-1.7b+sft-1c146b00': 'qwen3-1.7b-r16-lr0.0002-s0-1c146b00', 'qwen3-1.7b+sft-365cf651': 'qwen3-1.7b-r8-lr0.0002-s0-365cf651'} |
| sft_manifest_sha256 | {'qwen3-1.7b+sft-8553b093': '81f299bc8a2e017cdcbcaf159d90d698e8b61633d9d4cb7070efdeac6c517d21', 'qwen3-1.7b+sft-1c146b00': '7fb164e47bfcba3547d8f1f28c5eece3087fbd8cf32eb6e9a45cb5e075b15e21', 'qwen3-1.7b+sft-365cf651': '8d6da2c48b7b489f39ce17adc78ae3a23a0e9dea3e61d17e0ef884ab49ca09fc'} |
| base_manifest_sha256 | 5cd97497e4e51922482944c76b3db533c730c38e151debb9ee22ea644d551379 |
| sft_dataset_sha256 | {'qwen3-1.7b+sft-8553b093': '80c8c3416422098b203467f5cd3542a2e3e185bc268bd8ed068c511a36cfce45', 'qwen3-1.7b+sft-1c146b00': '80c8c3416422098b203467f5cd3542a2e3e185bc268bd8ed068c511a36cfce45', 'qwen3-1.7b+sft-365cf651': '80c8c3416422098b203467f5cd3542a2e3e185bc268bd8ed068c511a36cfce45'} |
| split_side | dev only; the test side and the test ledger are not read |
| analysis_code_version | ba2632b |
| source_results_file | sft_dev_compare.json |

## Tables

## Q4_K_M+imat-greek: SFT minus base (dev, optimistic)

| SFT rung | false refusal (answerable) | false refusal (valid-only) | key-fact (norm.) | key-fact, non-copy answers | correct refusal (out-of-corpus) | passage copy/list | near-verbatim sentence copy | disclaimer present | prompt echo | empty | mean answer length (chars) | hit n_predict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen3-1.7b+sft-1c146b00/Q4_K_M+imat-greek | +0.057 [+0.023, +0.091]* | +0.600 [+0.273, +1.000]* | +0.256 [+0.165, +0.341]* | +0.083 [+0.000, +0.214] | n/t | +0.430 [+0.300, +0.548]* | +0.450 [+0.333, +0.558]* | -0.130 [-0.240, -0.029]* | -0.010 [-0.031, +0.000] | +0.000 [+0.000, +0.000] | -49.2 [-70.9, -27.8]* | -0.060 [-0.109, -0.019]* |
| qwen3-1.7b+sft-365cf651/Q4_K_M+imat-greek | +0.045 [+0.011, +0.080]* | +0.455 [+0.167, +0.800]* | +0.244 [+0.153, +0.330]* | +0.083 [+0.000, +0.214] | n/t | +0.430 [+0.300, +0.548]* | +0.440 [+0.321, +0.550]* | +0.510 [+0.345, +0.635]* | -0.010 [-0.031, +0.000] | +0.000 [+0.000, +0.000] | +31.9 [+1.0, +56.9]* | -0.070 [-0.120, -0.028]* |
| qwen3-1.7b+sft-8553b093/Q4_K_M+imat-greek | +0.068 [+0.034, +0.102]* | +0.583 [+0.278, +0.902]* | +0.256 [+0.165, +0.341]* | +0.154 [+0.000, +0.353] | n/t | +0.390 [+0.227, +0.538]* | +0.400 [+0.250, +0.530]* | +0.500 [+0.337, +0.630]* | -0.010 [-0.031, +0.000] | +0.000 [+0.000, +0.000] | +28.0 [-3.2, +52.7] | -0.070 [-0.120, -0.028]* |

### Q4_K_M+imat-greek: means (base first)

| rung | false refusal (answerable) | false refusal (valid-only) | key-fact (norm.) | key-fact, non-copy answers | correct refusal (out-of-corpus) | passage copy/list | near-verbatim sentence copy | disclaimer present | prompt echo | empty | mean answer length (chars) | hit n_predict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen3-1.7b/Q4_K_M+imat-greek | 0.057 | 0.100 | 0.608 | 0.409 | 0.500 | 0.350 | 0.330 | 0.200 | 0.010 | 0.000 | 158.4 | 0.070 |
| qwen3-1.7b+sft-1c146b00/Q4_K_M+imat-greek | 0.114 | 0.909 | 0.864 | 0.083 | 0.833 | 0.780 | 0.780 | 0.070 | 0.000 | 0.000 | 109.2 | 0.010 |
| qwen3-1.7b+sft-365cf651/Q4_K_M+imat-greek | 0.102 | 0.750 | 0.852 | 0.083 | 0.833 | 0.780 | 0.770 | 0.710 | 0.000 | 0.000 | 190.2 | 0.000 |
| qwen3-1.7b+sft-8553b093/Q4_K_M+imat-greek | 0.125 | 0.733 | 0.864 | 0.267 | 0.917 | 0.740 | 0.730 | 0.700 | 0.000 | 0.000 | 186.3 | 0.000 |

## Q8_0: SFT minus base (dev, optimistic)

| SFT rung | false refusal (answerable) | false refusal (valid-only) | key-fact (norm.) | key-fact, non-copy answers | correct refusal (out-of-corpus) | passage copy/list | near-verbatim sentence copy | disclaimer present | prompt echo | empty | mean answer length (chars) | hit n_predict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen3-1.7b+sft-1c146b00/Q8_0 | +0.057 [-0.045, +0.125] | n/t | +0.227 [+0.097, +0.364]* | +0.071 [+0.000, +0.214] | n/t | +0.360 [+0.216, +0.491]* | +0.390 [+0.261, +0.511]* | -0.110 [-0.220, -0.030]* | -0.190 [-0.272, -0.135]* | +0.000 [+0.000, +0.000] | -66.5 [-92.7, -45.5]* | -0.130 [-0.182, -0.086]* |
| qwen3-1.7b+sft-365cf651/Q8_0 | +0.057 [-0.045, +0.125] | n/t | +0.227 [+0.097, +0.364]* | +0.158 [+0.000, +0.391] | n/t | +0.310 [+0.141, +0.462]* | +0.340 [+0.185, +0.481]* | -0.110 [-0.220, -0.030]* | -0.190 [-0.272, -0.135]* | +0.000 [+0.000, +0.000] | -67.7 [-94.2, -46.0]* | -0.130 [-0.182, -0.086]* |
| qwen3-1.7b+sft-8553b093/Q8_0 | +0.057 [-0.045, +0.125] | n/t | +0.227 [+0.097, +0.364]* | +0.111 [+0.000, +0.353] | n/t | +0.310 [+0.146, +0.463]* | +0.340 [+0.183, +0.481]* | -0.110 [-0.220, -0.030]* | -0.190 [-0.272, -0.135]* | +0.000 [+0.000, +0.000] | -67.6 [-94.0, -46.4]* | -0.130 [-0.182, -0.086]* |

### Q8_0: means (base first)

| rung | false refusal (answerable) | false refusal (valid-only) | key-fact (norm.) | key-fact, non-copy answers | correct refusal (out-of-corpus) | passage copy/list | near-verbatim sentence copy | disclaimer present | prompt echo | empty | mean answer length (chars) | hit n_predict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen3-1.7b/Q8_0 | 0.068 | 0.103 | 0.636 | 0.412 | 0.583 | 0.390 | 0.360 | 0.110 | 0.190 | 0.000 | 162.1 | 0.130 |
| qwen3-1.7b+sft-1c146b00/Q8_0 | 0.125 | 0.786 | 0.864 | 0.214 | 0.917 | 0.750 | 0.750 | 0.000 | 0.000 | 0.000 | 95.6 | 0.000 |
| qwen3-1.7b+sft-365cf651/Q8_0 | 0.125 | 0.579 | 0.864 | 0.421 | 0.917 | 0.700 | 0.700 | 0.000 | 0.000 | 0.000 | 94.4 | 0.000 |
| qwen3-1.7b+sft-8553b093/Q8_0 | 0.125 | 0.611 | 0.864 | 0.389 | 1.000 | 0.700 | 0.700 | 0.000 | 0.000 | 0.000 | 94.5 | 0.000 |

* = CI excludes 0 (uncorrected). n/t = not testable (fewer than 8 clusters). Slice per column: answerable for the false-refusal and key-fact columns, out-of-corpus for correct refusal, all 100 dev jobs for the rest. False refusal: lower is better; key-fact and correct refusal: higher is better.

## Scorer notes

- qwen3-1.7b/Q4_K_M+imat-greek: 'failed' = 40 of 100 answers, of which 35 are failed only because they are a passage copy/list (35 copies in all): 'failed' counts copying as a failure.
- qwen3-1.7b/Q8_0: 'failed' = 56 of 100 answers, of which 36 are failed only because they are a passage copy/list (39 copies in all): 'failed' counts copying as a failure.
- qwen3-1.7b+sft-1c146b00/Q4_K_M+imat-greek: 'failed' = 78 of 100 answers, of which 78 are failed only because they are a passage copy/list (78 copies in all): 'failed' counts copying as a failure.
- qwen3-1.7b+sft-1c146b00/Q8_0: 'failed' = 75 of 100 answers, of which 75 are failed only because they are a passage copy/list (75 copies in all): 'failed' counts copying as a failure.
- qwen3-1.7b+sft-365cf651/Q4_K_M+imat-greek: 'failed' = 78 of 100 answers, of which 78 are failed only because they are a passage copy/list (78 copies in all): 'failed' counts copying as a failure.
- qwen3-1.7b+sft-365cf651/Q8_0: 'failed' = 70 of 100 answers, of which 70 are failed only because they are a passage copy/list (70 copies in all): 'failed' counts copying as a failure.
- qwen3-1.7b+sft-8553b093/Q4_K_M+imat-greek: 'failed' = 74 of 100 answers, of which 74 are failed only because they are a passage copy/list (74 copies in all): 'failed' counts copying as a failure.
- qwen3-1.7b+sft-8553b093/Q8_0: 'failed' = 70 of 100 answers, of which 70 are failed only because they are a passage copy/list (70 copies in all): 'failed' counts copying as a failure.
- valid-only false refusal is computed over the answerable answers that are valid (88 jobs per rung; valid per rung: {'qwen3-1.7b/Q4_K_M+imat-greek': 50, 'qwen3-1.7b/Q8_0': 39, 'qwen3-1.7b+sft-1c146b00/Q4_K_M+imat-greek': 11, 'qwen3-1.7b+sft-1c146b00/Q8_0': 14, 'qwen3-1.7b+sft-365cf651/Q4_K_M+imat-greek': 12, 'qwen3-1.7b+sft-365cf651/Q8_0': 19, 'qwen3-1.7b+sft-8553b093/Q4_K_M+imat-greek': 15, 'qwen3-1.7b+sft-8553b093/Q8_0': 18}). Copies are not valid, so a copying rung is judged on very few answers and its valid-only rate (and the paired delta, which keeps only jobs valid in both rungs) is unstable.

## Results

Full results: [`sft_dev_compare.json`](sft_dev_compare.json) (key `results`). Regenerate with
`python tools/sft_compare.py compare (options: --help)`. It needs model files that are not in git. A rerun overwrites this page, including the summary.
