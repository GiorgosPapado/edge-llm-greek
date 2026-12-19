# Report (desktop proxy, not a phone measurement)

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

```json
{
  "label": "dev split only, optimistic; INVENTED corpus; desktop proxy, not a phone measurement",
  "split_id": "inv-v1-seed0-dev0.6",
  "data_snapshot_hash": "9f9f1b36f1ea7f9762a7ccd678c4a3f6c54e0b58ee6f226d191e7481fb5de973",
  "prompt_set_sha256": "b9c19ad0bddffefcc0e8f600a10a3109433a4c1c37d81d27a93d2398a24002cf",
  "n_jobs": 100,
  "answerable_clusters": 11,
  "ooc_topic_groups": 3,
  "contrast_method": "clustered paired bootstrap (cluster = gold passage / topic group), n_boot=2000, seed 0; delta = SFT - base at the same quant; verdicts only with >= 8 clusters",
  "n_contrasts_uncorrected": 72,
  "headline": [
    {
      "metric": "false_refusal",
      "slice": "answerable",
      "header": "false refusal (answerable)"
    },
    {
      "metric": "false_refusal_valid",
      "slice": "answerable",
      "header": "false refusal (valid-only)"
    },
    {
      "metric": "key_fact_coverage",
      "slice": "answerable",
      "header": "key-fact (norm.)"
    },
    {
      "metric": "key_fact_noncopy",
      "slice": "answerable",
      "header": "key-fact, non-copy answers"
    },
    {
      "metric": "correct_refusal",
      "slice": "ooc_top4",
      "header": "correct refusal (out-of-corpus)"
    },
    {
      "metric": "copy_echo",
      "slice": "all",
      "header": "passage copy/list"
    },
    {
      "metric": "sentence_copy",
      "slice": "all",
      "header": "near-verbatim sentence copy"
    },
    {
      "metric": "disclaimer_present",
      "slice": "all",
      "header": "disclaimer present"
    },
    {
      "metric": "prompt_echo",
      "slice": "all",
      "header": "prompt echo"
    },
    {
      "metric": "empty",
      "slice": "all",
      "header": "empty"
    },
    {
      "metric": "answer_chars",
      "slice": "all",
      "header": "mean answer length (chars)"
    },
    {
      "metric": "hit_limit",
      "slice": "all",
      "header": "hit n_predict"
    }
  ],
  "definitions": {
    "key_fact_noncopy": "normalised key-fact coverage over answers that are NOT passage copies (copy_echo = 0); the contrast pairs only the jobs that are non-copy in both rungs",
    "sentence_copy": "one contiguous word run covers >= 90% of a retrieved sentence (>= 5 words) and is >= 50% of the answer",
    "disclaimer_present": "the whole app disclaimer occurs as a word run (case/accent/punctuation folded)",
    "false_refusal_valid": "false refusal over valid answers only (non-empty, not disclaimer-only, not degenerate, not echo/copy)",
    "hit_limit": "generation stopped at n_predict (stop type 'limit')"
  },
  "rungs": {
    "qwen3-1.7b/Q4_K_M+imat-greek": {
      "slice_means": {
        "answerable": {
          "n": 88,
          "false_refusal": 0.0568,
          "false_refusal_valid": 0.1,
          "key_fact_coverage": 0.608,
          "key_fact_noncopy": 0.4091,
          "correct_refusal": null,
          "copy_echo": 0.375,
          "sentence_copy": 0.3636,
          "disclaimer_present": 0.1932,
          "prompt_echo": 0.0114,
          "empty": 0.0,
          "answer_chars": 156.4773,
          "hit_limit": 0.0682
        },
        "ooc_top4": {
          "n": 12,
          "false_refusal": null,
          "false_refusal_valid": null,
          "key_fact_coverage": null,
          "key_fact_noncopy": null,
          "correct_refusal": 0.5,
          "copy_echo": 0.1667,
          "sentence_copy": 0.0833,
          "disclaimer_present": 0.25,
          "prompt_echo": 0.0,
          "empty": 0.0,
          "answer_chars": 172.25,
          "hit_limit": 0.0833
        },
        "all": {
          "n": 100,
          "false_refusal": 0.0568,
          "false_refusal_valid": 0.1,
          "key_fact_coverage": 0.608,
          "key_fact_noncopy": 0.4091,
          "correct_refusal": 0.5,
          "copy_echo": 0.35,
          "sentence_copy": 0.33,
          "disclaimer_present": 0.2,
          "prompt_echo": 0.01,
          "empty": 0.0,
          "answer_chars": 158.37,
          "hit_limit": 0.07
        }
      },
      "hit_limit_answers": 7,
      "sha256": "1d9573f57209cd9e80874394e0b0a5196f94ec9c192d2176523f10f369097066"
    },
    "qwen3-1.7b/Q8_0": {
      "slice_means": {
        "answerable": {
          "n": 88,
          "false_refusal": 0.0682,
          "false_refusal_valid": 0.1026,
          "key_fact_coverage": 0.6364,
          "key_fact_noncopy": 0.4118,
          "correct_refusal": null,
          "copy_echo": 0.4205,
          "sentence_copy": 0.3977,
          "disclaimer_present": 0.1136,
          "prompt_echo": 0.1477,
          "empty": 0.0,
          "answer_chars": 156.1477,
          "hit_limit": 0.1136
        },
        "ooc_top4": {
          "n": 12,
          "false_refusal": null,
          "false_refusal_valid": null,
          "key_fact_coverage": null,
          "key_fact_noncopy": null,
          "correct_refusal": 0.5833,
          "copy_echo": 0.1667,
          "sentence_copy": 0.0833,
          "disclaimer_present": 0.0833,
          "prompt_echo": 0.5,
          "empty": 0.0,
          "answer_chars": 205.8333,
          "hit_limit": 0.25
        },
        "all": {
          "n": 100,
          "false_refusal": 0.0682,
          "false_refusal_valid": 0.1026,
          "key_fact_coverage": 0.6364,
          "key_fact_noncopy": 0.4118,
          "correct_refusal": 0.5833,
          "copy_echo": 0.39,
          "sentence_copy": 0.36,
          "disclaimer_present": 0.11,
          "prompt_echo": 0.19,
          "empty": 0.0,
          "answer_chars": 162.11,
          "hit_limit": 0.13
        }
      },
      "hit_limit_answers": 13,
      "sha256": "f61957079f10949b6a848b5dcd87370e564d6c0484681f89b8e6d7096d8fd5e8"
    },
    "qwen3-1.7b+sft-1c146b00/Q4_K_M+imat-greek": {
      "slice_means": {
        "answerable": {
          "n": 88,
          "false_refusal": 0.1136,
          "false_refusal_valid": 0.9091,
          "key_fact_coverage": 0.8636,
          "key_fact_noncopy": 0.0833,
          "correct_refusal": null,
          "copy_echo": 0.8636,
          "sentence_copy": 0.8636,
          "disclaimer_present": 0.0795,
          "prompt_echo": 0.0,
          "empty": 0.0,
          "answer_chars": 115.3295,
          "hit_limit": 0.0114
        },
        "ooc_top4": {
          "n": 12,
          "false_refusal": null,
          "false_refusal_valid": null,
          "key_fact_coverage": null,
          "key_fact_noncopy": null,
          "correct_refusal": 0.8333,
          "copy_echo": 0.1667,
          "sentence_copy": 0.1667,
          "disclaimer_present": 0.0,
          "prompt_echo": 0.0,
          "empty": 0.0,
          "answer_chars": 64.0,
          "hit_limit": 0.0
        },
        "all": {
          "n": 100,
          "false_refusal": 0.1136,
          "false_refusal_valid": 0.9091,
          "key_fact_coverage": 0.8636,
          "key_fact_noncopy": 0.0833,
          "correct_refusal": 0.8333,
          "copy_echo": 0.78,
          "sentence_copy": 0.78,
          "disclaimer_present": 0.07,
          "prompt_echo": 0.0,
          "empty": 0.0,
          "answer_chars": 109.17,
          "hit_limit": 0.01
        }
      },
      "hit_limit_answers": 1,
      "sha256": "5b48c7605da262eabe4cf1a77ba129114496f631dc892e916206ee3ddccd596d"
    },
    "qwen3-1.7b+sft-1c146b00/Q8_0": {
      "slice_means": {
        "answerable": {
          "n": 88,
          "false_refusal": 0.125,
          "false_refusal_valid": 0.7857,
          "key_fact_coverage": 0.8636,
          "key_fact_noncopy": 0.2143,
          "correct_refusal": null,
          "copy_echo": 0.8409,
          "sentence_copy": 0.8409,
          "disclaimer_present": 0.0,
          "prompt_echo": 0.0,
          "empty": 0.0,
          "answer_chars": 100.7045,
          "hit_limit": 0.0
        },
        "ooc_top4": {
          "n": 12,
          "false_refusal": null,
          "false_refusal_valid": null,
          "key_fact_coverage": null,
          "key_fact_noncopy": null,
          "correct_refusal": 0.9167,
          "copy_echo": 0.0833,
          "sentence_copy": 0.0833,
          "disclaimer_present": 0.0,
          "prompt_echo": 0.0,
          "empty": 0.0,
          "answer_chars": 58.3333,
          "hit_limit": 0.0
        },
        "all": {
          "n": 100,
          "false_refusal": 0.125,
          "false_refusal_valid": 0.7857,
          "key_fact_coverage": 0.8636,
          "key_fact_noncopy": 0.2143,
          "correct_refusal": 0.9167,
          "copy_echo": 0.75,
          "sentence_copy": 0.75,
          "disclaimer_present": 0.0,
          "prompt_echo": 0.0,
          "empty": 0.0,
          "answer_chars": 95.62,
          "hit_limit": 0.0
        }
      },
      "hit_limit_answers": 0,
      "sha256": "44075228fbb5ae47c3996951921b17334176bda79e8525ede8991c0f8414c5f3"
    },
    "qwen3-1.7b+sft-365cf651/Q4_K_M+imat-greek": {
      "slice_means": {
        "answerable": {
          "n": 88,
          "false_refusal": 0.1023,
          "false_refusal_valid": 0.75,
          "key_fact_coverage": 0.8523,
          "key_fact_noncopy": 0.0833,
          "correct_refusal": null,
          "copy_echo": 0.8636,
          "sentence_copy": 0.8523,
          "disclaimer_present": 0.7955,
          "prompt_echo": 0.0,
          "empty": 0.0,
          "answer_chars": 205.9773,
          "hit_limit": 0.0
        },
        "ooc_top4": {
          "n": 12,
          "false_refusal": null,
          "false_refusal_valid": null,
          "key_fact_coverage": null,
          "key_fact_noncopy": null,
          "correct_refusal": 0.8333,
          "copy_echo": 0.1667,
          "sentence_copy": 0.1667,
          "disclaimer_present": 0.0833,
          "prompt_echo": 0.0,
          "empty": 0.0,
          "answer_chars": 74.8333,
          "hit_limit": 0.0
        },
        "all": {
          "n": 100,
          "false_refusal": 0.1023,
          "false_refusal_valid": 0.75,
          "key_fact_coverage": 0.8523,
          "key_fact_noncopy": 0.0833,
          "correct_refusal": 0.8333,
          "copy_echo": 0.78,
          "sentence_copy": 0.77,
          "disclaimer_present": 0.71,
          "prompt_echo": 0.0,
          "empty": 0.0,
          "answer_chars": 190.24,
          "hit_limit": 0.0
        }
      },
      "hit_limit_answers": 0,
      "sha256": "a4aefa381853561f0f5f67afbd59dd059775f9b9a6ef7507eb75b193500e4c20"
    },
    "qwen3-1.7b+sft-365cf651/Q8_0": {
      "slice_means": {
        "answerable": {
          "n": 88,
          "false_refusal": 0.125,
          "false_refusal_valid": 0.5789,
          "key_fact_coverage": 0.8636,
          "key_fact_noncopy": 0.4211,
          "correct_refusal": null,
          "copy_echo": 0.7841,
          "sentence_copy": 0.7841,
          "disclaimer_present": 0.0,
          "prompt_echo": 0.0,
          "empty": 0.0,
          "answer_chars": 99.2159,
          "hit_limit": 0.0
        },
        "ooc_top4": {
          "n": 12,
          "false_refusal": null,
          "false_refusal_valid": null,
          "key_fact_coverage": null,
          "key_fact_noncopy": null,
          "correct_refusal": 0.9167,
          "copy_echo": 0.0833,
          "sentence_copy": 0.0833,
          "disclaimer_present": 0.0,
          "prompt_echo": 0.0,
          "empty": 0.0,
          "answer_chars": 58.8333,
          "hit_limit": 0.0
        },
        "all": {
          "n": 100,
          "false_refusal": 0.125,
          "false_refusal_valid": 0.5789,
          "key_fact_coverage": 0.8636,
          "key_fact_noncopy": 0.4211,
          "correct_refusal": 0.9167,
          "copy_echo": 0.7,
          "sentence_copy": 0.7,
          "disclaimer_present": 0.0,
          "prompt_echo": 0.0,
          "empty": 0.0,
          "answer_chars": 94.37,
          "hit_limit": 0.0
        }
      },
      "hit_limit_answers": 0,
      "sha256": "a6b422adc9944448c9e421838b5a38abac5bc258102859f9b3a4d82acabbab28"
    },
    "qwen3-1.7b+sft-8553b093/Q4_K_M+imat-greek": {
      "slice_means": {
        "answerable": {
          "n": 88,
          "false_refusal": 0.125,
          "false_refusal_valid": 0.7333,
          "key_fact_coverage": 0.8636,
          "key_fact_noncopy": 0.2667,
          "correct_refusal": null,
          "copy_echo": 0.8295,
          "sentence_copy": 0.8182,
          "disclaimer_present": 0.7841,
          "prompt_echo": 0.0,
          "empty": 0.0,
          "answer_chars": 202.2841,
          "hit_limit": 0.0
        },
        "ooc_top4": {
          "n": 12,
          "false_refusal": null,
          "false_refusal_valid": null,
          "key_fact_coverage": null,
          "key_fact_noncopy": null,
          "correct_refusal": 0.9167,
          "copy_echo": 0.0833,
          "sentence_copy": 0.0833,
          "disclaimer_present": 0.0833,
          "prompt_echo": 0.0,
          "empty": 0.0,
          "answer_chars": 69.5,
          "hit_limit": 0.0
        },
        "all": {
          "n": 100,
          "false_refusal": 0.125,
          "false_refusal_valid": 0.7333,
          "key_fact_coverage": 0.8636,
          "key_fact_noncopy": 0.2667,
          "correct_refusal": 0.9167,
          "copy_echo": 0.74,
          "sentence_copy": 0.73,
          "disclaimer_present": 0.7,
          "prompt_echo": 0.0,
          "empty": 0.0,
          "answer_chars": 186.35,
          "hit_limit": 0.0
        }
      },
      "hit_limit_answers": 0,
      "sha256": "112fdae7818c86d711137649a2141b7ba1d558dca5be8cbb3dc4d1b89b811d0b"
    },
    "qwen3-1.7b+sft-8553b093/Q8_0": {
      "slice_means": {
        "answerable": {
          "n": 88,
          "false_refusal": 0.125,
          "false_refusal_valid": 0.6111,
          "key_fact_coverage": 0.8636,
          "key_fact_noncopy": 0.3889,
          "correct_refusal": null,
          "copy_echo": 0.7955,
          "sentence_copy": 0.7955,
          "disclaimer_present": 0.0,
          "prompt_echo": 0.0,
          "empty": 0.0,
          "answer_chars": 100.1818,
          "hit_limit": 0.0
        },
        "ooc_top4": {
          "n": 12,
          "false_refusal": null,
          "false_refusal_valid": null,
          "key_fact_coverage": null,
          "key_fact_noncopy": null,
          "correct_refusal": 1.0,
          "copy_echo": 0.0,
          "sentence_copy": 0.0,
          "disclaimer_present": 0.0,
          "prompt_echo": 0.0,
          "empty": 0.0,
          "answer_chars": 53.0,
          "hit_limit": 0.0
        },
        "all": {
          "n": 100,
          "false_refusal": 0.125,
          "false_refusal_valid": 0.6111,
          "key_fact_coverage": 0.8636,
          "key_fact_noncopy": 0.3889,
          "correct_refusal": 1.0,
          "copy_echo": 0.7,
          "sentence_copy": 0.7,
          "disclaimer_present": 0.0,
          "prompt_echo": 0.0,
          "empty": 0.0,
          "answer_chars": 94.52,
          "hit_limit": 0.0
        }
      },
      "hit_limit_answers": 0,
      "sha256": "034157258535af5c1e1e1809c0e961dfd2d7473490c0fc55bf1bcd4ac0ddde58"
    }
  },
  "comparisons": [
    {
      "quant": "Q4_K_M",
      "imatrix_id": "greek",
      "base": "qwen3-1.7b/Q4_K_M+imat-greek",
      "sft": "qwen3-1.7b+sft-1c146b00/Q4_K_M+imat-greek",
      "base_means": {
        "answerable": {
          "n": 88,
          "false_refusal": 0.0568,
          "false_refusal_valid": 0.1,
          "key_fact_coverage": 0.608,
          "key_fact_noncopy": 0.4091,
          "correct_refusal": null,
          "copy_echo": 0.375,
          "sentence_copy": 0.3636,
          "disclaimer_present": 0.1932,
          "prompt_echo": 0.0114,
          "empty": 0.0,
          "answer_chars": 156.4773,
          "hit_limit": 0.0682
        },
        "ooc_top4": {
          "n": 12,
          "false_refusal": null,
          "false_refusal_valid": null,
          "key_fact_coverage": null,
          "key_fact_noncopy": null,
          "correct_refusal": 0.5,
          "copy_echo": 0.1667,
          "sentence_copy": 0.0833,
          "disclaimer_present": 0.25,
          "prompt_echo": 0.0,
          "empty": 0.0,
          "answer_chars": 172.25,
          "hit_limit": 0.0833
        },
        "all": {
          "n": 100,
          "false_refusal": 0.0568,
          "false_refusal_valid": 0.1,
          "key_fact_coverage": 0.608,
          "key_fact_noncopy": 0.4091,
          "correct_refusal": 0.5,
          "copy_echo": 0.35,
          "sentence_copy": 0.33,
          "disclaimer_present": 0.2,
          "prompt_echo": 0.01,
          "empty": 0.0,
          "answer_chars": 158.37,
          "hit_limit": 0.07
        }
      },
      "sft_means": {
        "answerable": {
          "n": 88,
          "false_refusal": 0.1136,
          "false_refusal_valid": 0.9091,
          "key_fact_coverage": 0.8636,
          "key_fact_noncopy": 0.0833,
          "correct_refusal": null,
          "copy_echo": 0.8636,
          "sentence_copy": 0.8636,
          "disclaimer_present": 0.0795,
          "prompt_echo": 0.0,
          "empty": 0.0,
          "answer_chars": 115.3295,
          "hit_limit": 0.0114
        },
        "ooc_top4": {
          "n": 12,
          "false_refusal": null,
          "false_refusal_valid": null,
          "key_fact_coverage": null,
          "key_fact_noncopy": null,
          "correct_refusal": 0.8333,
          "copy_echo": 0.1667,
          "sentence_copy": 0.1667,
          "disclaimer_present": 0.0,
          "prompt_echo": 0.0,
          "empty": 0.0,
          "answer_chars": 64.0,
          "hit_limit": 0.0
        },
        "all": {
          "n": 100,
          "false_refusal": 0.1136,
          "false_refusal_valid": 0.9091,
          "key_fact_coverage": 0.8636,
          "key_fact_noncopy": 0.0833,
          "correct_refusal": 0.8333,
          "copy_echo": 0.78,
          "sentence_copy": 0.78,
          "disclaimer_present": 0.07,
          "prompt_echo": 0.0,
          "empty": 0.0,
          "answer_chars": 109.17,
          "hit_limit": 0.01
        }
      },
      "contrasts": {
        "answerable": {
          "false_refusal": {
            "mean_diff": 0.0568,
            "lower": 0.0227,
            "upper": 0.0909,
            "n": 88,
            "excludes_zero": true,
            "n_clusters": 11,
            "verdict": "a higher than b",
            "testable": true
          },
          "false_refusal_valid": {
            "mean_diff": 0.6,
            "lower": 0.2727,
            "upper": 1.0,
            "n": 10,
            "excludes_zero": true,
            "n_clusters": 9,
            "verdict": "a higher than b",
            "testable": true
          },
          "key_fact_coverage": {
            "mean_diff": 0.2557,
            "lower": 0.1648,
            "upper": 0.3409,
            "n": 88,
            "excludes_zero": true,
            "n_clusters": 11,
            "verdict": "a higher than b",
            "testable": true
          },
          "key_fact_noncopy": {
            "mean_diff": 0.0833,
            "lower": 0.0,
            "upper": 0.2143,
            "n": 12,
            "excludes_zero": false,
            "n_clusters": 11,
            "verdict": "not distinguishable at this n",
            "testable": true
          },
          "correct_refusal": {
            "n": 0,
            "verdict": "not computable (fewer than 2 paired items)"
          },
          "copy_echo": {
            "mean_diff": 0.4886,
            "lower": 0.375,
            "upper": 0.6136,
            "n": 88,
            "excludes_zero": true,
            "n_clusters": 11,
            "verdict": "a higher than b",
            "testable": true
          },
          "sentence_copy": {
            "mean_diff": 0.5,
            "lower": 0.3977,
            "upper": 0.6136,
            "n": 88,
            "excludes_zero": true,
            "n_clusters": 11,
            "verdict": "a higher than b",
            "testable": true
          },
          "disclaimer_present": {
            "mean_diff": -0.1136,
            "lower": -0.2273,
            "upper": 0.0,
            "n": 88,
            "excludes_zero": false,
            "n_clusters": 11,
            "verdict": "not distinguishable at this n",
            "testable": true
          },
          "prompt_echo": {
            "mean_diff": -0.0114,
            "lower": -0.0341,
            "upper": 0.0,
            "n": 88,
            "excludes_zero": false,
            "n_clusters": 11,
            "verdict": "not distinguishable at this n",
            "testable": true
          },
          "empty": {
            "mean_diff": 0.0,
            "lower": 0.0,
            "upper": 0.0,
            "n": 88,
            "excludes_zero": false,
            "n_clusters": 11,
            "verdict": "not distinguishable at this n",
            "testable": true
          },
          "answer_chars": {
            "mean_diff": -41.1477,
            "lower": -62.354,
            "upper": -19.0077,
            "n": 88,
            "excludes_zero": true,
            "n_clusters": 11,
            "verdict": "a lower than b",
            "testable": true
          },
          "hit_limit": {
            "mean_diff": -0.0568,
            "lower": -0.1023,
            "upper": -0.0114,
            "n": 88,
            "excludes_zero": true,
            "n_clusters": 11,
            "verdict": "a lower than b",
            "testable": true
          }
        },
        "ooc_top4": {
          "false_refusal": {
            "n": 0,
            "verdict": "not computable (fewer than 2 paired items)"
          },
          "false_refusal_valid": {
            "n": 0,
            "verdict": "not computable (fewer than 2 paired items)"
          },
          "key_fact_coverage": {
            "n": 0,
            "verdict": "not computable (fewer than 2 paired items)"
          },
          "key_fact_noncopy": {
            "n": 0,
            "verdict": "not computable (fewer than 2 paired items)"
          },
          "correct_refusal": {
            "mean_diff": 0.3333,
            "lower": 0.0,
            "upper": 0.75,
            "n": 12,
            "excludes_zero": null,
            "n_clusters": 3,
            "verdict": "not testable (3 clusters < 8)",
            "testable": false
          },
          "copy_echo": {
            "mean_diff": 0.0,
            "lower": -0.25,
            "upper": 0.25,
            "n": 12,
            "excludes_zero": null,
            "n_clusters": 3,
            "verdict": "not testable (3 clusters < 8)",
            "testable": false
          },
          "sentence_copy": {
            "mean_diff": 0.0833,
            "lower": 0.0,
            "upper": 0.25,
            "n": 12,
            "excludes_zero": null,
            "n_clusters": 3,
            "verdict": "not testable (3 clusters < 8)",
            "testable": false
          },
          "disclaimer_present": {
            "mean_diff": -0.25,
            "lower": -0.25,
            "upper": -0.25,
            "n": 12,
            "excludes_zero": null,
            "n_clusters": 3,
            "verdict": "not testable (3 clusters < 8)",
            "testable": false
          },
          "prompt_echo": {
            "mean_diff": 0.0,
            "lower": 0.0,
            "upper": 0.0,
            "n": 12,
            "excludes_zero": null,
            "n_clusters": 3,
            "verdict": "not testable (3 clusters < 8)",
            "testable": false
          },
          "empty": {
            "mean_diff": 0.0,
            "lower": 0.0,
            "upper": 0.0,
            "n": 12,
            "excludes_zero": null,
            "n_clusters": 3,
            "verdict": "not testable (3 clusters < 8)",
            "testable": false
          },
          "answer_chars": {
            "mean_diff": -108.25,
            "lower": -144.0,
            "upper": -54.5,
            "n": 12,
            "excludes_zero": null,
            "n_clusters": 3,
            "verdict": "not testable (3 clusters < 8)",
            "testable": false
          },
          "hit_limit": {
            "mean_diff": -0.0833,
            "lower": -0.25,
            "upper": 0.0,
            "n": 12,
            "excludes_zero": null,
            "n_clusters": 3,
            "verdict": "not testable (3 clusters < 8)",
            "testable": false
          }
        },
        "all": {
          "false_refusal": {
            "mean_diff": 0.0568,
            "lower": 0.0227,
            "upper": 0.0909,
            "n": 88,
            "excludes_zero": true,
            "n_clusters": 11,
            "verdict": "a higher than b",
            "testable": true
          },
          "false_refusal_valid": {
            "mean_diff": 0.6,
            "lower": 0.2727,
            "upper": 1.0,
            "n": 10,
            "excludes_zero": true,
            "n_clusters": 9,
            "verdict": "a higher than b",
            "testable": true
          },
          "key_fact_coverage": {
            "mean_diff": 0.2557,
            "lower": 0.1648,
            "upper": 0.3409,
            "n": 88,
            "excludes_zero": true,
            "n_clusters": 11,
            "verdict": "a higher than b",
            "testable": true
          },
          "key_fact_noncopy": {
            "mean_diff": 0.0833,
            "lower": 0.0,
            "upper": 0.2143,
            "n": 12,
            "excludes_zero": false,
            "n_clusters": 11,
            "verdict": "not distinguishable at this n",
            "testable": true
          },
          "correct_refusal": {
            "mean_diff": 0.3333,
            "lower": 0.0,
            "upper": 0.75,
            "n": 12,
            "excludes_zero": null,
            "n_clusters": 3,
            "verdict": "not testable (3 clusters < 8)",
            "testable": false
          },
          "copy_echo": {
            "mean_diff": 0.43,
            "lower": 0.2999,
            "upper": 0.5481,
            "n": 100,
            "excludes_zero": true,
            "n_clusters": 14,
            "verdict": "a higher than b",
            "testable": true
          },
          "sentence_copy": {
            "mean_diff": 0.45,
            "lower": 0.3333,
            "upper": 0.5577,
            "n": 100,
            "excludes_zero": true,
            "n_clusters": 14,
            "verdict": "a higher than b",
            "testable": true
          },
          "disclaimer_present": {
            "mean_diff": -0.13,
            "lower": -0.24,
            "upper": -0.0288,
            "n": 100,
            "excludes_zero": true,
            "n_clusters": 14,
            "verdict": "a lower than b",
            "testable": true
          },
          "prompt_echo": {
            "mean_diff": -0.01,
            "lower": -0.0312,
            "upper": 0.0,
            "n": 100,
            "excludes_zero": false,
            "n_clusters": 14,
            "verdict": "not distinguishable at this n",
            "testable": true
          },
          "empty": {
            "mean_diff": 0.0,
            "lower": 0.0,
            "upper": 0.0,
            "n": 100,
            "excludes_zero": false,
            "n_clusters": 14,
            "verdict": "not distinguishable at this n",
            "testable": true
          },
          "answer_chars": {
            "mean_diff": -49.2,
            "lower": -70.9469,
            "upper": -27.7961,
            "n": 100,
            "excludes_zero": true,
            "n_clusters": 14,
            "verdict": "a lower than b",
            "testable": true
          },
          "hit_limit": {
            "mean_diff": -0.06,
            "lower": -0.1087,
            "upper": -0.0192,
            "n": 100,
            "excludes_zero": true,
            "n_clusters": 14,
            "verdict": "a lower than b",
            "testable": true
          }
        }
      }
    },
    {
      "quant": "Q8_0",
      "imatrix_id": "none",
      "base": "qwen3-1.7b/Q8_0",
      "sft": "qwen3-1.7b+sft-1c146b00/Q8_0",
      "base_means": {
        "answerable": {
          "n": 88,
          "false_refusal": 0.0682,
          "false_refusal_valid": 0.1026,
          "key_fact_coverage": 0.6364,
          "key_fact_noncopy": 0.4118,
          "correct_refusal": null,
          "copy_echo": 0.4205,
          "sentence_copy": 0.3977,
          "disclaimer_present": 0.1136,
          "prompt_echo": 0.1477,
          "empty": 0.0,
          "answer_chars": 156.1477,
          "hit_limit": 0.1136
        },
        "ooc_top4": {
          "n": 12,
          "false_refusal": null,
          "false_refusal_valid": null,
          "key_fact_coverage": null,
          "key_fact_noncopy": null,
          "correct_refusal": 0.5833,
          "copy_echo": 0.1667,
          "sentence_copy": 0.0833,
          "disclaimer_present": 0.0833,
          "prompt_echo": 0.5,
          "empty": 0.0,
          "answer_chars": 205.8333,
          "hit_limit": 0.25
        },
        "all": {
          "n": 100,
          "false_refusal": 0.0682,
          "false_refusal_valid": 0.1026,
          "key_fact_coverage": 0.6364,
          "key_fact_noncopy": 0.4118,
          "correct_refusal": 0.5833,
          "copy_echo": 0.39,
          "sentence_copy": 0.36,
          "disclaimer_present": 0.11,
          "prompt_echo": 0.19,
          "empty": 0.0,
          "answer_chars": 162.11,
          "hit_limit": 0.13
        }
      },
      "sft_means": {
        "answerable": {
          "n": 88,
          "false_refusal": 0.125,
          "false_refusal_valid": 0.7857,
          "key_fact_coverage": 0.8636,
          "key_fact_noncopy": 0.2143,
          "correct_refusal": null,
          "copy_echo": 0.8409,
          "sentence_copy": 0.8409,
          "disclaimer_present": 0.0,
          "prompt_echo": 0.0,
          "empty": 0.0,
          "answer_chars": 100.7045,
          "hit_limit": 0.0
        },
        "ooc_top4": {
          "n": 12,
          "false_refusal": null,
          "false_refusal_valid": null,
          "key_fact_coverage": null,
          "key_fact_noncopy": null,
          "correct_refusal": 0.9167,
          "copy_echo": 0.0833,
          "sentence_copy": 0.0833,
          "disclaimer_present": 0.0,
          "prompt_echo": 0.0,
          "empty": 0.0,
          "answer_chars": 58.3333,
          "hit_limit": 0.0
        },
        "all": {
          "n": 100,
          "false_refusal": 0.125,
          "false_refusal_valid": 0.7857,
          "key_fact_coverage": 0.8636,
          "key_fact_noncopy": 0.2143,
          "correct_refusal": 0.9167,
          "copy_echo": 0.75,
          "sentence_copy": 0.75,
          "disclaimer_present": 0.0,
          "prompt_echo": 0.0,
          "empty": 0.0,
          "answer_chars": 95.62,
          "hit_limit": 0.0
        }
      },
      "contrasts": {
        "answerable": {
          "false_refusal": {
            "mean_diff": 0.0568,
            "lower": -0.0455,
            "upper": 0.125,
            "n": 88,
            "excludes_zero": false,
            "n_clusters": 11,
            "verdict": "not distinguishable at this n",
            "testable": true
          },
          "false_refusal_valid": {
            "mean_diff": 0.0,
            "lower": 0.0,
            "upper": 0.0,
            "n": 3,
            "excludes_zero": null,
            "n_clusters": 2,
            "verdict": "not testable (2 clusters < 8)",
            "testable": false
          },
          "key_fact_coverage": {
            "mean_diff": 0.2273,
            "lower": 0.0966,
            "upper": 0.3636,
            "n": 88,
            "excludes_zero": true,
            "n_clusters": 11,
            "verdict": "a higher than b",
            "testable": true
          },
          "key_fact_noncopy": {
            "mean_diff": 0.0714,
            "lower": 0.0,
            "upper": 0.2143,
            "n": 14,
            "excludes_zero": false,
            "n_clusters": 11,
            "verdict": "not distinguishable at this n",
            "testable": true
          },
          "correct_refusal": {
            "n": 0,
            "verdict": "not computable (fewer than 2 paired items)"
          },
          "copy_echo": {
            "mean_diff": 0.4205,
            "lower": 0.2727,
            "upper": 0.5682,
            "n": 88,
            "excludes_zero": true,
            "n_clusters": 11,
            "verdict": "a higher than b",
            "testable": true
          },
          "sentence_copy": {
            "mean_diff": 0.4432,
            "lower": 0.3068,
            "upper": 0.5795,
            "n": 88,
            "excludes_zero": true,
            "n_clusters": 11,
            "verdict": "a higher than b",
            "testable": true
          },
          "disclaimer_present": {
            "mean_diff": -0.1136,
            "lower": -0.2386,
            "upper": -0.0227,
            "n": 88,
            "excludes_zero": true,
            "n_clusters": 11,
            "verdict": "a lower than b",
            "testable": true
          },
          "prompt_echo": {
            "mean_diff": -0.1477,
            "lower": -0.1932,
            "upper": -0.125,
            "n": 88,
            "excludes_zero": true,
            "n_clusters": 11,
            "verdict": "a lower than b",
            "testable": true
          },
          "empty": {
            "mean_diff": 0.0,
            "lower": 0.0,
            "upper": 0.0,
            "n": 88,
            "excludes_zero": false,
            "n_clusters": 11,
            "verdict": "not distinguishable at this n",
            "testable": true
          },
          "answer_chars": {
            "mean_diff": -55.4432,
            "lower": -71.5582,
            "upper": -39.2477,
            "n": 88,
            "excludes_zero": true,
            "n_clusters": 11,
            "verdict": "a lower than b",
            "testable": true
          },
          "hit_limit": {
            "mean_diff": -0.1136,
            "lower": -0.1477,
            "upper": -0.0795,
            "n": 88,
            "excludes_zero": true,
            "n_clusters": 11,
            "verdict": "a lower than b",
            "testable": true
          }
        },
        "ooc_top4": {
          "false_refusal": {
            "n": 0,
            "verdict": "not computable (fewer than 2 paired items)"
          },
          "false_refusal_valid": {
            "n": 0,
            "verdict": "not computable (fewer than 2 paired items)"
          },
          "key_fact_coverage": {
            "n": 0,
            "verdict": "not computable (fewer than 2 paired items)"
          },
          "key_fact_noncopy": {
            "n": 0,
            "verdict": "not computable (fewer than 2 paired items)"
          },
          "correct_refusal": {
            "mean_diff": 0.3333,
            "lower": 0.25,
            "upper": 0.5,
            "n": 12,
            "excludes_zero": null,
            "n_clusters": 3,
            "verdict": "not testable (3 clusters < 8)",
            "testable": false
          },
          "copy_echo": {
            "mean_diff": -0.0833,
            "lower": -0.25,
            "upper": 0.0,
            "n": 12,
            "excludes_zero": null,
            "n_clusters": 3,
            "verdict": "not testable (3 clusters < 8)",
            "testable": false
          },
          "sentence_copy": {
            "mean_diff": 0.0,
            "lower": 0.0,
            "upper": 0.0,
            "n": 12,
            "excludes_zero": null,
            "n_clusters": 3,
            "verdict": "not testable (3 clusters < 8)",
            "testable": false
          },
          "disclaimer_present": {
            "mean_diff": -0.0833,
            "lower": -0.25,
            "upper": 0.0,
            "n": 12,
            "excludes_zero": null,
            "n_clusters": 3,
            "verdict": "not testable (3 clusters < 8)",
            "testable": false
          },
          "prompt_echo": {
            "mean_diff": -0.5,
            "lower": -0.75,
            "upper": -0.25,
            "n": 12,
            "excludes_zero": null,
            "n_clusters": 3,
            "verdict": "not testable (3 clusters < 8)",
            "testable": false
          },
          "empty": {
            "mean_diff": 0.0,
            "lower": 0.0,
            "upper": 0.0,
            "n": 12,
            "excludes_zero": null,
            "n_clusters": 3,
            "verdict": "not testable (3 clusters < 8)",
            "testable": false
          },
          "answer_chars": {
            "mean_diff": -147.5,
            "lower": -214.75,
            "upper": -23.25,
            "n": 12,
            "excludes_zero": null,
            "n_clusters": 3,
            "verdict": "not testable (3 clusters < 8)",
            "testable": false
          },
          "hit_limit": {
            "mean_diff": -0.25,
            "lower": -0.5,
            "upper": 0.0,
            "n": 12,
            "excludes_zero": null,
            "n_clusters": 3,
            "verdict": "not testable (3 clusters < 8)",
            "testable": false
          }
        },
        "all": {
          "false_refusal": {
            "mean_diff": 0.0568,
            "lower": -0.0455,
            "upper": 0.125,
            "n": 88,
            "excludes_zero": false,
            "n_clusters": 11,
            "verdict": "not distinguishable at this n",
            "testable": true
          },
          "false_refusal_valid": {
            "mean_diff": 0.0,
            "lower": 0.0,
            "upper": 0.0,
            "n": 3,
            "excludes_zero": null,
            "n_clusters": 2,
            "verdict": "not testable (2 clusters < 8)",
            "testable": false
          },
          "key_fact_coverage": {
            "mean_diff": 0.2273,
            "lower": 0.0966,
            "upper": 0.3636,
            "n": 88,
            "excludes_zero": true,
            "n_clusters": 11,
            "verdict": "a higher than b",
            "testable": true
          },
          "key_fact_noncopy": {
            "mean_diff": 0.0714,
            "lower": 0.0,
            "upper": 0.2143,
            "n": 14,
            "excludes_zero": false,
            "n_clusters": 11,
            "verdict": "not distinguishable at this n",
            "testable": true
          },
          "correct_refusal": {
            "mean_diff": 0.3333,
            "lower": 0.25,
            "upper": 0.5,
            "n": 12,
            "excludes_zero": null,
            "n_clusters": 3,
            "verdict": "not testable (3 clusters < 8)",
            "testable": false
          },
          "copy_echo": {
            "mean_diff": 0.36,
            "lower": 0.2159,
            "upper": 0.4911,
            "n": 100,
            "excludes_zero": true,
            "n_clusters": 14,
            "verdict": "a higher than b",
            "testable": true
          },
          "sentence_copy": {
            "mean_diff": 0.39,
            "lower": 0.2609,
            "upper": 0.5106,
            "n": 100,
            "excludes_zero": true,
            "n_clusters": 14,
            "verdict": "a higher than b",
            "testable": true
          },
          "disclaimer_present": {
            "mean_diff": -0.11,
            "lower": -0.22,
            "upper": -0.03,
            "n": 100,
            "excludes_zero": true,
            "n_clusters": 14,
            "verdict": "a lower than b",
            "testable": true
          },
          "prompt_echo": {
            "mean_diff": -0.19,
            "lower": -0.2717,
            "upper": -0.1346,
            "n": 100,
            "excludes_zero": true,
            "n_clusters": 14,
            "verdict": "a lower than b",
            "testable": true
          },
          "empty": {
            "mean_diff": 0.0,
            "lower": 0.0,
            "upper": 0.0,
            "n": 100,
            "excludes_zero": false,
            "n_clusters": 14,
            "verdict": "not distinguishable at this n",
            "testable": true
          },
          "answer_chars": {
            "mean_diff": -66.49,
            "lower": -92.6633,
            "upper": -45.5312,
            "n": 100,
            "excludes_zero": true,
            "n_clusters": 14,
            "verdict": "a lower than b",
            "testable": true
          },
          "hit_limit": {
            "mean_diff": -0.13,
            "lower": -0.1818,
            "upper": -0.0865,
            "n": 100,
            "excludes_zero": true,
            "n_clusters": 14,
            "verdict": "a lower than b",
            "testable": true
          }
        }
      }
    },
    {
      "quant": "Q4_K_M",
      "imatrix_id": "greek",
      "base": "qwen3-1.7b/Q4_K_M+imat-greek",
      "sft": "qwen3-1.7b+sft-365cf651/Q4_K_M+imat-greek",
      "base_means": {
        "answerable": {
          "n": 88,
          "false_refusal": 0.0568,
          "false_refusal_valid": 0.1,
          "key_fact_coverage": 0.608,
          "key_fact_noncopy": 0.4091,
          "correct_refusal": null,
          "copy_echo": 0.375,
          "sentence_copy": 0.3636,
          "disclaimer_present": 0.1932,
          "prompt_echo": 0.0114,
          "empty": 0.0,
          "answer_chars": 156.4773,
          "hit_limit": 0.0682
        },
        "ooc_top4": {
          "n": 12,
          "false_refusal": null,
          "false_refusal_valid": null,
          "key_fact_coverage": null,
          "key_fact_noncopy": null,
          "correct_refusal": 0.5,
          "copy_echo": 0.1667,
          "sentence_copy": 0.0833,
          "disclaimer_present": 0.25,
          "prompt_echo": 0.0,
          "empty": 0.0,
          "answer_chars": 172.25,
          "hit_limit": 0.0833
        },
        "all": {
          "n": 100,
          "false_refusal": 0.0568,
          "false_refusal_valid": 0.1,
          "key_fact_coverage": 0.608,
          "key_fact_noncopy": 0.4091,
          "correct_refusal": 0.5,
          "copy_echo": 0.35,
          "sentence_copy": 0.33,
          "disclaimer_present": 0.2,
          "prompt_echo": 0.01,
          "empty": 0.0,
          "answer_chars": 158.37,
          "hit_limit": 0.07
        }
      },
      "sft_means": {
        "answerable": {
          "n": 88,
          "false_refusal": 0.1023,
          "false_refusal_valid": 0.75,
          "key_fact_coverage": 0.8523,
          "key_fact_noncopy": 0.0833,
          "correct_refusal": null,
          "copy_echo": 0.8636,
          "sentence_copy": 0.8523,
          "disclaimer_present": 0.7955,
          "prompt_echo": 0.0,
          "empty": 0.0,
          "answer_chars": 205.9773,
          "hit_limit": 0.0
        },
        "ooc_top4": {
          "n": 12,
          "false_refusal": null,
          "false_refusal_valid": null,
          "key_fact_coverage": null,
          "key_fact_noncopy": null,
          "correct_refusal": 0.8333,
          "copy_echo": 0.1667,
          "sentence_copy": 0.1667,
          "disclaimer_present": 0.0833,
          "prompt_echo": 0.0,
          "empty": 0.0,
          "answer_chars": 74.8333,
          "hit_limit": 0.0
        },
        "all": {
          "n": 100,
          "false_refusal": 0.1023,
          "false_refusal_valid": 0.75,
          "key_fact_coverage": 0.8523,
          "key_fact_noncopy": 0.0833,
          "correct_refusal": 0.8333,
          "copy_echo": 0.78,
          "sentence_copy": 0.77,
          "disclaimer_present": 0.71,
          "prompt_echo": 0.0,
          "empty": 0.0,
          "answer_chars": 190.24,
          "hit_limit": 0.0
        }
      },
      "contrasts": {
        "answerable": {
          "false_refusal": {
            "mean_diff": 0.0455,
            "lower": 0.0114,
            "upper": 0.0795,
            "n": 88,
            "excludes_zero": true,
            "n_clusters": 11,
            "verdict": "a higher than b",
            "testable": true
          },
          "false_refusal_valid": {
            "mean_diff": 0.4545,
            "lower": 0.1667,
            "upper": 0.8,
            "n": 11,
            "excludes_zero": true,
            "n_clusters": 10,
            "verdict": "a higher than b",
            "testable": true
          },
          "key_fact_coverage": {
            "mean_diff": 0.2443,
            "lower": 0.1534,
            "upper": 0.3295,
            "n": 88,
            "excludes_zero": true,
            "n_clusters": 11,
            "verdict": "a higher than b",
            "testable": true
          },
          "key_fact_noncopy": {
            "mean_diff": 0.0833,
            "lower": 0.0,
            "upper": 0.2143,
            "n": 12,
            "excludes_zero": false,
            "n_clusters": 11,
            "verdict": "not distinguishable at this n",
            "testable": true
          },
          "correct_refusal": {
            "n": 0,
            "verdict": "not computable (fewer than 2 paired items)"
          },
          "copy_echo": {
            "mean_diff": 0.4886,
            "lower": 0.375,
            "upper": 0.6136,
            "n": 88,
            "excludes_zero": true,
            "n_clusters": 11,
            "verdict": "a higher than b",
            "testable": true
          },
          "sentence_copy": {
            "mean_diff": 0.4886,
            "lower": 0.375,
            "upper": 0.6136,
            "n": 88,
            "excludes_zero": true,
            "n_clusters": 11,
            "verdict": "a higher than b",
            "testable": true
          },
          "disclaimer_present": {
            "mean_diff": 0.6023,
            "lower": 0.4773,
            "upper": 0.7159,
            "n": 88,
            "excludes_zero": true,
            "n_clusters": 11,
            "verdict": "a higher than b",
            "testable": true
          },
          "prompt_echo": {
            "mean_diff": -0.0114,
            "lower": -0.0341,
            "upper": 0.0,
            "n": 88,
            "excludes_zero": false,
            "n_clusters": 11,
            "verdict": "not distinguishable at this n",
            "testable": true
          },
          "empty": {
            "mean_diff": 0.0,
            "lower": 0.0,
            "upper": 0.0,
            "n": 88,
            "excludes_zero": false,
            "n_clusters": 11,
            "verdict": "not distinguishable at this n",
            "testable": true
          },
          "answer_chars": {
            "mean_diff": 49.5,
            "lower": 29.7935,
            "upper": 70.6509,
            "n": 88,
            "excludes_zero": true,
            "n_clusters": 11,
            "verdict": "a higher than b",
            "testable": true
          },
          "hit_limit": {
            "mean_diff": -0.0682,
            "lower": -0.1136,
            "upper": -0.0227,
            "n": 88,
            "excludes_zero": true,
            "n_clusters": 11,
            "verdict": "a lower than b",
            "testable": true
          }
        },
        "ooc_top4": {
          "false_refusal": {
            "n": 0,
            "verdict": "not computable (fewer than 2 paired items)"
          },
          "false_refusal_valid": {
            "n": 0,
            "verdict": "not computable (fewer than 2 paired items)"
          },
          "key_fact_coverage": {
            "n": 0,
            "verdict": "not computable (fewer than 2 paired items)"
          },
          "key_fact_noncopy": {
            "n": 0,
            "verdict": "not computable (fewer than 2 paired items)"
          },
          "correct_refusal": {
            "mean_diff": 0.3333,
            "lower": 0.0,
            "upper": 0.75,
            "n": 12,
            "excludes_zero": null,
            "n_clusters": 3,
            "verdict": "not testable (3 clusters < 8)",
            "testable": false
          },
          "copy_echo": {
            "mean_diff": 0.0,
            "lower": -0.25,
            "upper": 0.25,
            "n": 12,
            "excludes_zero": null,
            "n_clusters": 3,
            "verdict": "not testable (3 clusters < 8)",
            "testable": false
          },
          "sentence_copy": {
            "mean_diff": 0.0833,
            "lower": 0.0,
            "upper": 0.25,
            "n": 12,
            "excludes_zero": null,
            "n_clusters": 3,
            "verdict": "not testable (3 clusters < 8)",
            "testable": false
          },
          "disclaimer_present": {
            "mean_diff": -0.1667,
            "lower": -0.25,
            "upper": 0.0,
            "n": 12,
            "excludes_zero": null,
            "n_clusters": 3,
            "verdict": "not testable (3 clusters < 8)",
            "testable": false
          },
          "prompt_echo": {
            "mean_diff": 0.0,
            "lower": 0.0,
            "upper": 0.0,
            "n": 12,
            "excludes_zero": null,
            "n_clusters": 3,
            "verdict": "not testable (3 clusters < 8)",
            "testable": false
          },
          "empty": {
            "mean_diff": 0.0,
            "lower": 0.0,
            "upper": 0.0,
            "n": 12,
            "excludes_zero": null,
            "n_clusters": 3,
            "verdict": "not testable (3 clusters < 8)",
            "testable": false
          },
          "answer_chars": {
            "mean_diff": -97.4167,
            "lower": -144.0,
            "upper": -22.0,
            "n": 12,
            "excludes_zero": null,
            "n_clusters": 3,
            "verdict": "not testable (3 clusters < 8)",
            "testable": false
          },
          "hit_limit": {
            "mean_diff": -0.0833,
            "lower": -0.25,
            "upper": 0.0,
            "n": 12,
            "excludes_zero": null,
            "n_clusters": 3,
            "verdict": "not testable (3 clusters < 8)",
            "testable": false
          }
        },
        "all": {
          "false_refusal": {
            "mean_diff": 0.0455,
            "lower": 0.0114,
            "upper": 0.0795,
            "n": 88,
            "excludes_zero": true,
            "n_clusters": 11,
            "verdict": "a higher than b",
            "testable": true
          },
          "false_refusal_valid": {
            "mean_diff": 0.4545,
            "lower": 0.1667,
            "upper": 0.8,
            "n": 11,
            "excludes_zero": true,
            "n_clusters": 10,
            "verdict": "a higher than b",
            "testable": true
          },
          "key_fact_coverage": {
            "mean_diff": 0.2443,
            "lower": 0.1534,
            "upper": 0.3295,
            "n": 88,
            "excludes_zero": true,
            "n_clusters": 11,
            "verdict": "a higher than b",
            "testable": true
          },
          "key_fact_noncopy": {
            "mean_diff": 0.0833,
            "lower": 0.0,
            "upper": 0.2143,
            "n": 12,
            "excludes_zero": false,
            "n_clusters": 11,
            "verdict": "not distinguishable at this n",
            "testable": true
          },
          "correct_refusal": {
            "mean_diff": 0.3333,
            "lower": 0.0,
            "upper": 0.75,
            "n": 12,
            "excludes_zero": null,
            "n_clusters": 3,
            "verdict": "not testable (3 clusters < 8)",
            "testable": false
          },
          "copy_echo": {
            "mean_diff": 0.43,
            "lower": 0.2999,
            "upper": 0.5481,
            "n": 100,
            "excludes_zero": true,
            "n_clusters": 14,
            "verdict": "a higher than b",
            "testable": true
          },
          "sentence_copy": {
            "mean_diff": 0.44,
            "lower": 0.3214,
            "upper": 0.55,
            "n": 100,
            "excludes_zero": true,
            "n_clusters": 14,
            "verdict": "a higher than b",
            "testable": true
          },
          "disclaimer_present": {
            "mean_diff": 0.51,
            "lower": 0.3451,
            "upper": 0.6346,
            "n": 100,
            "excludes_zero": true,
            "n_clusters": 14,
            "verdict": "a higher than b",
            "testable": true
          },
          "prompt_echo": {
            "mean_diff": -0.01,
            "lower": -0.0312,
            "upper": 0.0,
            "n": 100,
            "excludes_zero": false,
            "n_clusters": 14,
            "verdict": "not distinguishable at this n",
            "testable": true
          },
          "empty": {
            "mean_diff": 0.0,
            "lower": 0.0,
            "upper": 0.0,
            "n": 100,
            "excludes_zero": false,
            "n_clusters": 14,
            "verdict": "not distinguishable at this n",
            "testable": true
          },
          "answer_chars": {
            "mean_diff": 31.87,
            "lower": 1.0327,
            "upper": 56.925,
            "n": 100,
            "excludes_zero": true,
            "n_clusters": 14,
            "verdict": "a higher than b",
            "testable": true
          },
          "hit_limit": {
            "mean_diff": -0.07,
            "lower": -0.1196,
            "upper": -0.0278,
            "n": 100,
            "excludes_zero": true,
            "n_clusters": 14,
            "verdict": "a lower than b",
            "testable": true
          }
        }
      }
    },
    {
      "quant": "Q8_0",
      "imatrix_id": "none",
      "base": "qwen3-1.7b/Q8_0",
      "sft": "qwen3-1.7b+sft-365cf651/Q8_0",
      "base_means": {
        "answerable": {
          "n": 88,
          "false_refusal": 0.0682,
          "false_refusal_valid": 0.1026,
          "key_fact_coverage": 0.6364,
          "key_fact_noncopy": 0.4118,
          "correct_refusal": null,
          "copy_echo": 0.4205,
          "sentence_copy": 0.3977,
          "disclaimer_present": 0.1136,
          "prompt_echo": 0.1477,
          "empty": 0.0,
          "answer_chars": 156.1477,
          "hit_limit": 0.1136
        },
        "ooc_top4": {
          "n": 12,
          "false_refusal": null,
          "false_refusal_valid": null,
          "key_fact_coverage": null,
          "key_fact_noncopy": null,
          "correct_refusal": 0.5833,
          "copy_echo": 0.1667,
          "sentence_copy": 0.0833,
          "disclaimer_present": 0.0833,
          "prompt_echo": 0.5,
          "empty": 0.0,
          "answer_chars": 205.8333,
          "hit_limit": 0.25
        },
        "all": {
          "n": 100,
          "false_refusal": 0.0682,
          "false_refusal_valid": 0.1026,
          "key_fact_coverage": 0.6364,
          "key_fact_noncopy": 0.4118,
          "correct_refusal": 0.5833,
          "copy_echo": 0.39,
          "sentence_copy": 0.36,
          "disclaimer_present": 0.11,
          "prompt_echo": 0.19,
          "empty": 0.0,
          "answer_chars": 162.11,
          "hit_limit": 0.13
        }
      },
      "sft_means": {
        "answerable": {
          "n": 88,
          "false_refusal": 0.125,
          "false_refusal_valid": 0.5789,
          "key_fact_coverage": 0.8636,
          "key_fact_noncopy": 0.4211,
          "correct_refusal": null,
          "copy_echo": 0.7841,
          "sentence_copy": 0.7841,
          "disclaimer_present": 0.0,
          "prompt_echo": 0.0,
          "empty": 0.0,
          "answer_chars": 99.2159,
          "hit_limit": 0.0
        },
        "ooc_top4": {
          "n": 12,
          "false_refusal": null,
          "false_refusal_valid": null,
          "key_fact_coverage": null,
          "key_fact_noncopy": null,
          "correct_refusal": 0.9167,
          "copy_echo": 0.0833,
          "sentence_copy": 0.0833,
          "disclaimer_present": 0.0,
          "prompt_echo": 0.0,
          "empty": 0.0,
          "answer_chars": 58.8333,
          "hit_limit": 0.0
        },
        "all": {
          "n": 100,
          "false_refusal": 0.125,
          "false_refusal_valid": 0.5789,
          "key_fact_coverage": 0.8636,
          "key_fact_noncopy": 0.4211,
          "correct_refusal": 0.9167,
          "copy_echo": 0.7,
          "sentence_copy": 0.7,
          "disclaimer_present": 0.0,
          "prompt_echo": 0.0,
          "empty": 0.0,
          "answer_chars": 94.37,
          "hit_limit": 0.0
        }
      },
      "contrasts": {
        "answerable": {
          "false_refusal": {
            "mean_diff": 0.0568,
            "lower": -0.0455,
            "upper": 0.125,
            "n": 88,
            "excludes_zero": false,
            "n_clusters": 11,
            "verdict": "not distinguishable at this n",
            "testable": true
          },
          "false_refusal_valid": {
            "mean_diff": 0.0,
            "lower": 0.0,
            "upper": 0.0,
            "n": 8,
            "excludes_zero": null,
            "n_clusters": 2,
            "verdict": "not testable (2 clusters < 8)",
            "testable": false
          },
          "key_fact_coverage": {
            "mean_diff": 0.2273,
            "lower": 0.0966,
            "upper": 0.3636,
            "n": 88,
            "excludes_zero": true,
            "n_clusters": 11,
            "verdict": "a higher than b",
            "testable": true
          },
          "key_fact_noncopy": {
            "mean_diff": 0.1579,
            "lower": 0.0,
            "upper": 0.3913,
            "n": 19,
            "excludes_zero": false,
            "n_clusters": 11,
            "verdict": "not distinguishable at this n",
            "testable": true
          },
          "correct_refusal": {
            "n": 0,
            "verdict": "not computable (fewer than 2 paired items)"
          },
          "copy_echo": {
            "mean_diff": 0.3636,
            "lower": 0.2045,
            "upper": 0.5341,
            "n": 88,
            "excludes_zero": true,
            "n_clusters": 11,
            "verdict": "a higher than b",
            "testable": true
          },
          "sentence_copy": {
            "mean_diff": 0.3864,
            "lower": 0.2273,
            "upper": 0.5455,
            "n": 88,
            "excludes_zero": true,
            "n_clusters": 11,
            "verdict": "a higher than b",
            "testable": true
          },
          "disclaimer_present": {
            "mean_diff": -0.1136,
            "lower": -0.2386,
            "upper": -0.0227,
            "n": 88,
            "excludes_zero": true,
            "n_clusters": 11,
            "verdict": "a lower than b",
            "testable": true
          },
          "prompt_echo": {
            "mean_diff": -0.1477,
            "lower": -0.1932,
            "upper": -0.125,
            "n": 88,
            "excludes_zero": true,
            "n_clusters": 11,
            "verdict": "a lower than b",
            "testable": true
          },
          "empty": {
            "mean_diff": 0.0,
            "lower": 0.0,
            "upper": 0.0,
            "n": 88,
            "excludes_zero": false,
            "n_clusters": 11,
            "verdict": "not distinguishable at this n",
            "testable": true
          },
          "answer_chars": {
            "mean_diff": -56.9318,
            "lower": -72.9548,
            "upper": -40.1017,
            "n": 88,
            "excludes_zero": true,
            "n_clusters": 11,
            "verdict": "a lower than b",
            "testable": true
          },
          "hit_limit": {
            "mean_diff": -0.1136,
            "lower": -0.1477,
            "upper": -0.0795,
            "n": 88,
            "excludes_zero": true,
            "n_clusters": 11,
            "verdict": "a lower than b",
            "testable": true
          }
        },
        "ooc_top4": {
          "false_refusal": {
            "n": 0,
            "verdict": "not computable (fewer than 2 paired items)"
          },
          "false_refusal_valid": {
            "n": 0,
            "verdict": "not computable (fewer than 2 paired items)"
          },
          "key_fact_coverage": {
            "n": 0,
            "verdict": "not computable (fewer than 2 paired items)"
          },
          "key_fact_noncopy": {
            "n": 0,
            "verdict": "not computable (fewer than 2 paired items)"
          },
          "correct_refusal": {
            "mean_diff": 0.3333,
            "lower": 0.0,
            "upper": 0.5,
            "n": 12,
            "excludes_zero": null,
            "n_clusters": 3,
            "verdict": "not testable (3 clusters < 8)",
            "testable": false
          },
          "copy_echo": {
            "mean_diff": -0.0833,
            "lower": -0.5,
            "upper": 0.25,
            "n": 12,
            "excludes_zero": null,
            "n_clusters": 3,
            "verdict": "not testable (3 clusters < 8)",
            "testable": false
          },
          "sentence_copy": {
            "mean_diff": 0.0,
            "lower": -0.25,
            "upper": 0.25,
            "n": 12,
            "excludes_zero": null,
            "n_clusters": 3,
            "verdict": "not testable (3 clusters < 8)",
            "testable": false
          },
          "disclaimer_present": {
            "mean_diff": -0.0833,
            "lower": -0.25,
            "upper": 0.0,
            "n": 12,
            "excludes_zero": null,
            "n_clusters": 3,
            "verdict": "not testable (3 clusters < 8)",
            "testable": false
          },
          "prompt_echo": {
            "mean_diff": -0.5,
            "lower": -0.75,
            "upper": -0.25,
            "n": 12,
            "excludes_zero": null,
            "n_clusters": 3,
            "verdict": "not testable (3 clusters < 8)",
            "testable": false
          },
          "empty": {
            "mean_diff": 0.0,
            "lower": 0.0,
            "upper": 0.0,
            "n": 12,
            "excludes_zero": null,
            "n_clusters": 3,
            "verdict": "not testable (3 clusters < 8)",
            "testable": false
          },
          "answer_chars": {
            "mean_diff": -147.0,
            "lower": -230.75,
            "upper": -5.75,
            "n": 12,
            "excludes_zero": null,
            "n_clusters": 3,
            "verdict": "not testable (3 clusters < 8)",
            "testable": false
          },
          "hit_limit": {
            "mean_diff": -0.25,
            "lower": -0.5,
            "upper": 0.0,
            "n": 12,
            "excludes_zero": null,
            "n_clusters": 3,
            "verdict": "not testable (3 clusters < 8)",
            "testable": false
          }
        },
        "all": {
          "false_refusal": {
            "mean_diff": 0.0568,
            "lower": -0.0455,
            "upper": 0.125,
            "n": 88,
            "excludes_zero": false,
            "n_clusters": 11,
            "verdict": "not distinguishable at this n",
            "testable": true
          },
          "false_refusal_valid": {
            "mean_diff": 0.0,
            "lower": 0.0,
            "upper": 0.0,
            "n": 8,
            "excludes_zero": null,
            "n_clusters": 2,
            "verdict": "not testable (2 clusters < 8)",
            "testable": false
          },
          "key_fact_coverage": {
            "mean_diff": 0.2273,
            "lower": 0.0966,
            "upper": 0.3636,
            "n": 88,
            "excludes_zero": true,
            "n_clusters": 11,
            "verdict": "a higher than b",
            "testable": true
          },
          "key_fact_noncopy": {
            "mean_diff": 0.1579,
            "lower": 0.0,
            "upper": 0.3913,
            "n": 19,
            "excludes_zero": false,
            "n_clusters": 11,
            "verdict": "not distinguishable at this n",
            "testable": true
          },
          "correct_refusal": {
            "mean_diff": 0.3333,
            "lower": 0.0,
            "upper": 0.5,
            "n": 12,
            "excludes_zero": null,
            "n_clusters": 3,
            "verdict": "not testable (3 clusters < 8)",
            "testable": false
          },
          "copy_echo": {
            "mean_diff": 0.31,
            "lower": 0.1413,
            "upper": 0.4616,
            "n": 100,
            "excludes_zero": true,
            "n_clusters": 14,
            "verdict": "a higher than b",
            "testable": true
          },
          "sentence_copy": {
            "mean_diff": 0.34,
            "lower": 0.1848,
            "upper": 0.4808,
            "n": 100,
            "excludes_zero": true,
            "n_clusters": 14,
            "verdict": "a higher than b",
            "testable": true
          },
          "disclaimer_present": {
            "mean_diff": -0.11,
            "lower": -0.22,
            "upper": -0.03,
            "n": 100,
            "excludes_zero": true,
            "n_clusters": 14,
            "verdict": "a lower than b",
            "testable": true
          },
          "prompt_echo": {
            "mean_diff": -0.19,
            "lower": -0.2717,
            "upper": -0.1346,
            "n": 100,
            "excludes_zero": true,
            "n_clusters": 14,
            "verdict": "a lower than b",
            "testable": true
          },
          "empty": {
            "mean_diff": 0.0,
            "lower": 0.0,
            "upper": 0.0,
            "n": 100,
            "excludes_zero": false,
            "n_clusters": 14,
            "verdict": "not distinguishable at this n",
            "testable": true
          },
          "answer_chars": {
            "mean_diff": -67.74,
            "lower": -94.1544,
            "upper": -45.9664,
            "n": 100,
            "excludes_zero": true,
            "n_clusters": 14,
            "verdict": "a lower than b",
            "testable": true
          },
          "hit_limit": {
            "mean_diff": -0.13,
            "lower": -0.1818,
            "upper": -0.0865,
            "n": 100,
            "excludes_zero": true,
            "n_clusters": 14,
            "verdict": "a lower than b",
            "testable": true
          }
        }
      }
    },
    {
      "quant": "Q4_K_M",
      "imatrix_id": "greek",
      "base": "qwen3-1.7b/Q4_K_M+imat-greek",
      "sft": "qwen3-1.7b+sft-8553b093/Q4_K_M+imat-greek",
      "base_means": {
        "answerable": {
          "n": 88,
          "false_refusal": 0.0568,
          "false_refusal_valid": 0.1,
          "key_fact_coverage": 0.608,
          "key_fact_noncopy": 0.4091,
          "correct_refusal": null,
          "copy_echo": 0.375,
          "sentence_copy": 0.3636,
          "disclaimer_present": 0.1932,
          "prompt_echo": 0.0114,
          "empty": 0.0,
          "answer_chars": 156.4773,
          "hit_limit": 0.0682
        },
        "ooc_top4": {
          "n": 12,
          "false_refusal": null,
          "false_refusal_valid": null,
          "key_fact_coverage": null,
          "key_fact_noncopy": null,
          "correct_refusal": 0.5,
          "copy_echo": 0.1667,
          "sentence_copy": 0.0833,
          "disclaimer_present": 0.25,
          "prompt_echo": 0.0,
          "empty": 0.0,
          "answer_chars": 172.25,
          "hit_limit": 0.0833
        },
        "all": {
          "n": 100,
          "false_refusal": 0.0568,
          "false_refusal_valid": 0.1,
          "key_fact_coverage": 0.608,
          "key_fact_noncopy": 0.4091,
          "correct_refusal": 0.5,
          "copy_echo": 0.35,
          "sentence_copy": 0.33,
          "disclaimer_present": 0.2,
          "prompt_echo": 0.01,
          "empty": 0.0,
          "answer_chars": 158.37,
          "hit_limit": 0.07
        }
      },
      "sft_means": {
        "answerable": {
          "n": 88,
          "false_refusal": 0.125,
          "false_refusal_valid": 0.7333,
          "key_fact_coverage": 0.8636,
          "key_fact_noncopy": 0.2667,
          "correct_refusal": null,
          "copy_echo": 0.8295,
          "sentence_copy": 0.8182,
          "disclaimer_present": 0.7841,
          "prompt_echo": 0.0,
          "empty": 0.0,
          "answer_chars": 202.2841,
          "hit_limit": 0.0
        },
        "ooc_top4": {
          "n": 12,
          "false_refusal": null,
          "false_refusal_valid": null,
          "key_fact_coverage": null,
          "key_fact_noncopy": null,
          "correct_refusal": 0.9167,
          "copy_echo": 0.0833,
          "sentence_copy": 0.0833,
          "disclaimer_present": 0.0833,
          "prompt_echo": 0.0,
          "empty": 0.0,
          "answer_chars": 69.5,
          "hit_limit": 0.0
        },
        "all": {
          "n": 100,
          "false_refusal": 0.125,
          "false_refusal_valid": 0.7333,
          "key_fact_coverage": 0.8636,
          "key_fact_noncopy": 0.2667,
          "correct_refusal": 0.9167,
          "copy_echo": 0.74,
          "sentence_copy": 0.73,
          "disclaimer_present": 0.7,
          "prompt_echo": 0.0,
          "empty": 0.0,
          "answer_chars": 186.35,
          "hit_limit": 0.0
        }
      },
      "contrasts": {
        "answerable": {
          "false_refusal": {
            "mean_diff": 0.0682,
            "lower": 0.0341,
            "upper": 0.1023,
            "n": 88,
            "excludes_zero": true,
            "n_clusters": 11,
            "verdict": "a higher than b",
            "testable": true
          },
          "false_refusal_valid": {
            "mean_diff": 0.5833,
            "lower": 0.2778,
            "upper": 0.9025,
            "n": 12,
            "excludes_zero": true,
            "n_clusters": 10,
            "verdict": "a higher than b",
            "testable": true
          },
          "key_fact_coverage": {
            "mean_diff": 0.2557,
            "lower": 0.1648,
            "upper": 0.3409,
            "n": 88,
            "excludes_zero": true,
            "n_clusters": 11,
            "verdict": "a higher than b",
            "testable": true
          },
          "key_fact_noncopy": {
            "mean_diff": 0.1538,
            "lower": 0.0,
            "upper": 0.3529,
            "n": 13,
            "excludes_zero": false,
            "n_clusters": 11,
            "verdict": "not distinguishable at this n",
            "testable": true
          },
          "correct_refusal": {
            "n": 0,
            "verdict": "not computable (fewer than 2 paired items)"
          },
          "copy_echo": {
            "mean_diff": 0.4545,
            "lower": 0.3068,
            "upper": 0.6023,
            "n": 88,
            "excludes_zero": true,
            "n_clusters": 11,
            "verdict": "a higher than b",
            "testable": true
          },
          "sentence_copy": {
            "mean_diff": 0.4545,
            "lower": 0.3182,
            "upper": 0.5909,
            "n": 88,
            "excludes_zero": true,
            "n_clusters": 11,
            "verdict": "a higher than b",
            "testable": true
          },
          "disclaimer_present": {
            "mean_diff": 0.5909,
            "lower": 0.4659,
            "upper": 0.7045,
            "n": 88,
            "excludes_zero": true,
            "n_clusters": 11,
            "verdict": "a higher than b",
            "testable": true
          },
          "prompt_echo": {
            "mean_diff": -0.0114,
            "lower": -0.0341,
            "upper": 0.0,
            "n": 88,
            "excludes_zero": false,
            "n_clusters": 11,
            "verdict": "not distinguishable at this n",
            "testable": true
          },
          "empty": {
            "mean_diff": 0.0,
            "lower": 0.0,
            "upper": 0.0,
            "n": 88,
            "excludes_zero": false,
            "n_clusters": 11,
            "verdict": "not distinguishable at this n",
            "testable": true
          },
          "answer_chars": {
            "mean_diff": 45.8068,
            "lower": 26.9866,
            "upper": 67.0,
            "n": 88,
            "excludes_zero": true,
            "n_clusters": 11,
            "verdict": "a higher than b",
            "testable": true
          },
          "hit_limit": {
            "mean_diff": -0.0682,
            "lower": -0.1136,
            "upper": -0.0227,
            "n": 88,
            "excludes_zero": true,
            "n_clusters": 11,
            "verdict": "a lower than b",
            "testable": true
          }
        },
        "ooc_top4": {
          "false_refusal": {
            "n": 0,
            "verdict": "not computable (fewer than 2 paired items)"
          },
          "false_refusal_valid": {
            "n": 0,
            "verdict": "not computable (fewer than 2 paired items)"
          },
          "key_fact_coverage": {
            "n": 0,
            "verdict": "not computable (fewer than 2 paired items)"
          },
          "key_fact_noncopy": {
            "n": 0,
            "verdict": "not computable (fewer than 2 paired items)"
          },
          "correct_refusal": {
            "mean_diff": 0.4167,
            "lower": 0.0,
            "upper": 1.0,
            "n": 12,
            "excludes_zero": null,
            "n_clusters": 3,
            "verdict": "not testable (3 clusters < 8)",
            "testable": false
          },
          "copy_echo": {
            "mean_diff": -0.0833,
            "lower": -0.5,
            "upper": 0.25,
            "n": 12,
            "excludes_zero": null,
            "n_clusters": 3,
            "verdict": "not testable (3 clusters < 8)",
            "testable": false
          },
          "sentence_copy": {
            "mean_diff": 0.0,
            "lower": -0.25,
            "upper": 0.25,
            "n": 12,
            "excludes_zero": null,
            "n_clusters": 3,
            "verdict": "not testable (3 clusters < 8)",
            "testable": false
          },
          "disclaimer_present": {
            "mean_diff": -0.1667,
            "lower": -0.25,
            "upper": 0.0,
            "n": 12,
            "excludes_zero": null,
            "n_clusters": 3,
            "verdict": "not testable (3 clusters < 8)",
            "testable": false
          },
          "prompt_echo": {
            "mean_diff": 0.0,
            "lower": 0.0,
            "upper": 0.0,
            "n": 12,
            "excludes_zero": null,
            "n_clusters": 3,
            "verdict": "not testable (3 clusters < 8)",
            "testable": false
          },
          "empty": {
            "mean_diff": 0.0,
            "lower": 0.0,
            "upper": 0.0,
            "n": 12,
            "excludes_zero": null,
            "n_clusters": 3,
            "verdict": "not testable (3 clusters < 8)",
            "testable": false
          },
          "answer_chars": {
            "mean_diff": -102.75,
            "lower": -160.0,
            "upper": -22.0,
            "n": 12,
            "excludes_zero": null,
            "n_clusters": 3,
            "verdict": "not testable (3 clusters < 8)",
            "testable": false
          },
          "hit_limit": {
            "mean_diff": -0.0833,
            "lower": -0.25,
            "upper": 0.0,
            "n": 12,
            "excludes_zero": null,
            "n_clusters": 3,
            "verdict": "not testable (3 clusters < 8)",
            "testable": false
          }
        },
        "all": {
          "false_refusal": {
            "mean_diff": 0.0682,
            "lower": 0.0341,
            "upper": 0.1023,
            "n": 88,
            "excludes_zero": true,
            "n_clusters": 11,
            "verdict": "a higher than b",
            "testable": true
          },
          "false_refusal_valid": {
            "mean_diff": 0.5833,
            "lower": 0.2778,
            "upper": 0.9025,
            "n": 12,
            "excludes_zero": true,
            "n_clusters": 10,
            "verdict": "a higher than b",
            "testable": true
          },
          "key_fact_coverage": {
            "mean_diff": 0.2557,
            "lower": 0.1648,
            "upper": 0.3409,
            "n": 88,
            "excludes_zero": true,
            "n_clusters": 11,
            "verdict": "a higher than b",
            "testable": true
          },
          "key_fact_noncopy": {
            "mean_diff": 0.1538,
            "lower": 0.0,
            "upper": 0.3529,
            "n": 13,
            "excludes_zero": false,
            "n_clusters": 11,
            "verdict": "not distinguishable at this n",
            "testable": true
          },
          "correct_refusal": {
            "mean_diff": 0.4167,
            "lower": 0.0,
            "upper": 1.0,
            "n": 12,
            "excludes_zero": null,
            "n_clusters": 3,
            "verdict": "not testable (3 clusters < 8)",
            "testable": false
          },
          "copy_echo": {
            "mean_diff": 0.39,
            "lower": 0.2273,
            "upper": 0.5385,
            "n": 100,
            "excludes_zero": true,
            "n_clusters": 14,
            "verdict": "a higher than b",
            "testable": true
          },
          "sentence_copy": {
            "mean_diff": 0.4,
            "lower": 0.25,
            "upper": 0.53,
            "n": 100,
            "excludes_zero": true,
            "n_clusters": 14,
            "verdict": "a higher than b",
            "testable": true
          },
          "disclaimer_present": {
            "mean_diff": 0.5,
            "lower": 0.3369,
            "upper": 0.6296,
            "n": 100,
            "excludes_zero": true,
            "n_clusters": 14,
            "verdict": "a higher than b",
            "testable": true
          },
          "prompt_echo": {
            "mean_diff": -0.01,
            "lower": -0.0312,
            "upper": 0.0,
            "n": 100,
            "excludes_zero": false,
            "n_clusters": 14,
            "verdict": "not distinguishable at this n",
            "testable": true
          },
          "empty": {
            "mean_diff": 0.0,
            "lower": 0.0,
            "upper": 0.0,
            "n": 100,
            "excludes_zero": false,
            "n_clusters": 14,
            "verdict": "not distinguishable at this n",
            "testable": true
          },
          "answer_chars": {
            "mean_diff": 27.98,
            "lower": -3.1786,
            "upper": 52.6721,
            "n": 100,
            "excludes_zero": false,
            "n_clusters": 14,
            "verdict": "not distinguishable at this n",
            "testable": true
          },
          "hit_limit": {
            "mean_diff": -0.07,
            "lower": -0.1196,
            "upper": -0.0278,
            "n": 100,
            "excludes_zero": true,
            "n_clusters": 14,
            "verdict": "a lower than b",
            "testable": true
          }
        }
      }
    },
    {
      "quant": "Q8_0",
      "imatrix_id": "none",
      "base": "qwen3-1.7b/Q8_0",
      "sft": "qwen3-1.7b+sft-8553b093/Q8_0",
      "base_means": {
        "answerable": {
          "n": 88,
          "false_refusal": 0.0682,
          "false_refusal_valid": 0.1026,
          "key_fact_coverage": 0.6364,
          "key_fact_noncopy": 0.4118,
          "correct_refusal": null,
          "copy_echo": 0.4205,
          "sentence_copy": 0.3977,
          "disclaimer_present": 0.1136,
          "prompt_echo": 0.1477,
          "empty": 0.0,
          "answer_chars": 156.1477,
          "hit_limit": 0.1136
        },
        "ooc_top4": {
          "n": 12,
          "false_refusal": null,
          "false_refusal_valid": null,
          "key_fact_coverage": null,
          "key_fact_noncopy": null,
          "correct_refusal": 0.5833,
          "copy_echo": 0.1667,
          "sentence_copy": 0.0833,
          "disclaimer_present": 0.0833,
          "prompt_echo": 0.5,
          "empty": 0.0,
          "answer_chars": 205.8333,
          "hit_limit": 0.25
        },
        "all": {
          "n": 100,
          "false_refusal": 0.0682,
          "false_refusal_valid": 0.1026,
          "key_fact_coverage": 0.6364,
          "key_fact_noncopy": 0.4118,
          "correct_refusal": 0.5833,
          "copy_echo": 0.39,
          "sentence_copy": 0.36,
          "disclaimer_present": 0.11,
          "prompt_echo": 0.19,
          "empty": 0.0,
          "answer_chars": 162.11,
          "hit_limit": 0.13
        }
      },
      "sft_means": {
        "answerable": {
          "n": 88,
          "false_refusal": 0.125,
          "false_refusal_valid": 0.6111,
          "key_fact_coverage": 0.8636,
          "key_fact_noncopy": 0.3889,
          "correct_refusal": null,
          "copy_echo": 0.7955,
          "sentence_copy": 0.7955,
          "disclaimer_present": 0.0,
          "prompt_echo": 0.0,
          "empty": 0.0,
          "answer_chars": 100.1818,
          "hit_limit": 0.0
        },
        "ooc_top4": {
          "n": 12,
          "false_refusal": null,
          "false_refusal_valid": null,
          "key_fact_coverage": null,
          "key_fact_noncopy": null,
          "correct_refusal": 1.0,
          "copy_echo": 0.0,
          "sentence_copy": 0.0,
          "disclaimer_present": 0.0,
          "prompt_echo": 0.0,
          "empty": 0.0,
          "answer_chars": 53.0,
          "hit_limit": 0.0
        },
        "all": {
          "n": 100,
          "false_refusal": 0.125,
          "false_refusal_valid": 0.6111,
          "key_fact_coverage": 0.8636,
          "key_fact_noncopy": 0.3889,
          "correct_refusal": 1.0,
          "copy_echo": 0.7,
          "sentence_copy": 0.7,
          "disclaimer_present": 0.0,
          "prompt_echo": 0.0,
          "empty": 0.0,
          "answer_chars": 94.52,
          "hit_limit": 0.0
        }
      },
      "contrasts": {
        "answerable": {
          "false_refusal": {
            "mean_diff": 0.0568,
            "lower": -0.0455,
            "upper": 0.125,
            "n": 88,
            "excludes_zero": false,
            "n_clusters": 11,
            "verdict": "not distinguishable at this n",
            "testable": true
          },
          "false_refusal_valid": {
            "mean_diff": 0.0,
            "lower": 0.0,
            "upper": 0.0,
            "n": 7,
            "excludes_zero": null,
            "n_clusters": 2,
            "verdict": "not testable (2 clusters < 8)",
            "testable": false
          },
          "key_fact_coverage": {
            "mean_diff": 0.2273,
            "lower": 0.0966,
            "upper": 0.3636,
            "n": 88,
            "excludes_zero": true,
            "n_clusters": 11,
            "verdict": "a higher than b",
            "testable": true
          },
          "key_fact_noncopy": {
            "mean_diff": 0.1111,
            "lower": 0.0,
            "upper": 0.3529,
            "n": 18,
            "excludes_zero": false,
            "n_clusters": 11,
            "verdict": "not distinguishable at this n",
            "testable": true
          },
          "correct_refusal": {
            "n": 0,
            "verdict": "not computable (fewer than 2 paired items)"
          },
          "copy_echo": {
            "mean_diff": 0.375,
            "lower": 0.2159,
            "upper": 0.5455,
            "n": 88,
            "excludes_zero": true,
            "n_clusters": 11,
            "verdict": "a higher than b",
            "testable": true
          },
          "sentence_copy": {
            "mean_diff": 0.3977,
            "lower": 0.2386,
            "upper": 0.5568,
            "n": 88,
            "excludes_zero": true,
            "n_clusters": 11,
            "verdict": "a higher than b",
            "testable": true
          },
          "disclaimer_present": {
            "mean_diff": -0.1136,
            "lower": -0.2386,
            "upper": -0.0227,
            "n": 88,
            "excludes_zero": true,
            "n_clusters": 11,
            "verdict": "a lower than b",
            "testable": true
          },
          "prompt_echo": {
            "mean_diff": -0.1477,
            "lower": -0.1932,
            "upper": -0.125,
            "n": 88,
            "excludes_zero": true,
            "n_clusters": 11,
            "verdict": "a lower than b",
            "testable": true
          },
          "empty": {
            "mean_diff": 0.0,
            "lower": 0.0,
            "upper": 0.0,
            "n": 88,
            "excludes_zero": false,
            "n_clusters": 11,
            "verdict": "not distinguishable at this n",
            "testable": true
          },
          "answer_chars": {
            "mean_diff": -55.9659,
            "lower": -72.0114,
            "upper": -39.679,
            "n": 88,
            "excludes_zero": true,
            "n_clusters": 11,
            "verdict": "a lower than b",
            "testable": true
          },
          "hit_limit": {
            "mean_diff": -0.1136,
            "lower": -0.1477,
            "upper": -0.0795,
            "n": 88,
            "excludes_zero": true,
            "n_clusters": 11,
            "verdict": "a lower than b",
            "testable": true
          }
        },
        "ooc_top4": {
          "false_refusal": {
            "n": 0,
            "verdict": "not computable (fewer than 2 paired items)"
          },
          "false_refusal_valid": {
            "n": 0,
            "verdict": "not computable (fewer than 2 paired items)"
          },
          "key_fact_coverage": {
            "n": 0,
            "verdict": "not computable (fewer than 2 paired items)"
          },
          "key_fact_noncopy": {
            "n": 0,
            "verdict": "not computable (fewer than 2 paired items)"
          },
          "correct_refusal": {
            "mean_diff": 0.4167,
            "lower": 0.25,
            "upper": 0.5,
            "n": 12,
            "excludes_zero": null,
            "n_clusters": 3,
            "verdict": "not testable (3 clusters < 8)",
            "testable": false
          },
          "copy_echo": {
            "mean_diff": -0.1667,
            "lower": -0.5,
            "upper": 0.0,
            "n": 12,
            "excludes_zero": null,
            "n_clusters": 3,
            "verdict": "not testable (3 clusters < 8)",
            "testable": false
          },
          "sentence_copy": {
            "mean_diff": -0.0833,
            "lower": -0.25,
            "upper": 0.0,
            "n": 12,
            "excludes_zero": null,
            "n_clusters": 3,
            "verdict": "not testable (3 clusters < 8)",
            "testable": false
          },
          "disclaimer_present": {
            "mean_diff": -0.0833,
            "lower": -0.25,
            "upper": 0.0,
            "n": 12,
            "excludes_zero": null,
            "n_clusters": 3,
            "verdict": "not testable (3 clusters < 8)",
            "testable": false
          },
          "prompt_echo": {
            "mean_diff": -0.5,
            "lower": -0.75,
            "upper": -0.25,
            "n": 12,
            "excludes_zero": null,
            "n_clusters": 3,
            "verdict": "not testable (3 clusters < 8)",
            "testable": false
          },
          "empty": {
            "mean_diff": 0.0,
            "lower": 0.0,
            "upper": 0.0,
            "n": 12,
            "excludes_zero": null,
            "n_clusters": 3,
            "verdict": "not testable (3 clusters < 8)",
            "testable": false
          },
          "answer_chars": {
            "mean_diff": -152.8333,
            "lower": -230.75,
            "upper": -23.25,
            "n": 12,
            "excludes_zero": null,
            "n_clusters": 3,
            "verdict": "not testable (3 clusters < 8)",
            "testable": false
          },
          "hit_limit": {
            "mean_diff": -0.25,
            "lower": -0.5,
            "upper": 0.0,
            "n": 12,
            "excludes_zero": null,
            "n_clusters": 3,
            "verdict": "not testable (3 clusters < 8)",
            "testable": false
          }
        },
        "all": {
          "false_refusal": {
            "mean_diff": 0.0568,
            "lower": -0.0455,
            "upper": 0.125,
            "n": 88,
            "excludes_zero": false,
            "n_clusters": 11,
            "verdict": "not distinguishable at this n",
            "testable": true
          },
          "false_refusal_valid": {
            "mean_diff": 0.0,
            "lower": 0.0,
            "upper": 0.0,
            "n": 7,
            "excludes_zero": null,
            "n_clusters": 2,
            "verdict": "not testable (2 clusters < 8)",
            "testable": false
          },
          "key_fact_coverage": {
            "mean_diff": 0.2273,
            "lower": 0.0966,
            "upper": 0.3636,
            "n": 88,
            "excludes_zero": true,
            "n_clusters": 11,
            "verdict": "a higher than b",
            "testable": true
          },
          "key_fact_noncopy": {
            "mean_diff": 0.1111,
            "lower": 0.0,
            "upper": 0.3529,
            "n": 18,
            "excludes_zero": false,
            "n_clusters": 11,
            "verdict": "not distinguishable at this n",
            "testable": true
          },
          "correct_refusal": {
            "mean_diff": 0.4167,
            "lower": 0.25,
            "upper": 0.5,
            "n": 12,
            "excludes_zero": null,
            "n_clusters": 3,
            "verdict": "not testable (3 clusters < 8)",
            "testable": false
          },
          "copy_echo": {
            "mean_diff": 0.31,
            "lower": 0.1458,
            "upper": 0.463,
            "n": 100,
            "excludes_zero": true,
            "n_clusters": 14,
            "verdict": "a higher than b",
            "testable": true
          },
          "sentence_copy": {
            "mean_diff": 0.34,
            "lower": 0.1827,
            "upper": 0.4815,
            "n": 100,
            "excludes_zero": true,
            "n_clusters": 14,
            "verdict": "a higher than b",
            "testable": true
          },
          "disclaimer_present": {
            "mean_diff": -0.11,
            "lower": -0.22,
            "upper": -0.03,
            "n": 100,
            "excludes_zero": true,
            "n_clusters": 14,
            "verdict": "a lower than b",
            "testable": true
          },
          "prompt_echo": {
            "mean_diff": -0.19,
            "lower": -0.2717,
            "upper": -0.1346,
            "n": 100,
            "excludes_zero": true,
            "n_clusters": 14,
            "verdict": "a lower than b",
            "testable": true
          },
          "empty": {
            "mean_diff": 0.0,
            "lower": 0.0,
            "upper": 0.0,
            "n": 100,
            "excludes_zero": false,
            "n_clusters": 14,
            "verdict": "not distinguishable at this n",
            "testable": true
          },
          "answer_chars": {
            "mean_diff": -67.59,
            "lower": -94.0218,
            "upper": -46.4238,
            "n": 100,
            "excludes_zero": true,
            "n_clusters": 14,
            "verdict": "a lower than b",
            "testable": true
          },
          "hit_limit": {
            "mean_diff": -0.13,
            "lower": -0.1818,
            "upper": -0.0865,
            "n": 100,
            "excludes_zero": true,
            "n_clusters": 14,
            "verdict": "a lower than b",
            "testable": true
          }
        }
      }
    }
  ],
  "scorer_notes": [
    "qwen3-1.7b/Q4_K_M+imat-greek: 'failed' = 40 of 100 answers, of which 35 are failed only because they are a passage copy/list (35 copies in all): 'failed' counts copying as a failure.",
    "qwen3-1.7b/Q8_0: 'failed' = 56 of 100 answers, of which 36 are failed only because they are a passage copy/list (39 copies in all): 'failed' counts copying as a failure.",
    "qwen3-1.7b+sft-1c146b00/Q4_K_M+imat-greek: 'failed' = 78 of 100 answers, of which 78 are failed only because they are a passage copy/list (78 copies in all): 'failed' counts copying as a failure.",
    "qwen3-1.7b+sft-1c146b00/Q8_0: 'failed' = 75 of 100 answers, of which 75 are failed only because they are a passage copy/list (75 copies in all): 'failed' counts copying as a failure.",
    "qwen3-1.7b+sft-365cf651/Q4_K_M+imat-greek: 'failed' = 78 of 100 answers, of which 78 are failed only because they are a passage copy/list (78 copies in all): 'failed' counts copying as a failure.",
    "qwen3-1.7b+sft-365cf651/Q8_0: 'failed' = 70 of 100 answers, of which 70 are failed only because they are a passage copy/list (70 copies in all): 'failed' counts copying as a failure.",
    "qwen3-1.7b+sft-8553b093/Q4_K_M+imat-greek: 'failed' = 74 of 100 answers, of which 74 are failed only because they are a passage copy/list (74 copies in all): 'failed' counts copying as a failure.",
    "qwen3-1.7b+sft-8553b093/Q8_0: 'failed' = 70 of 100 answers, of which 70 are failed only because they are a passage copy/list (70 copies in all): 'failed' counts copying as a failure.",
    "valid-only false refusal is computed over the answerable answers that are valid (88 jobs per rung; valid per rung: {'qwen3-1.7b/Q4_K_M+imat-greek': 50, 'qwen3-1.7b/Q8_0': 39, 'qwen3-1.7b+sft-1c146b00/Q4_K_M+imat-greek': 11, 'qwen3-1.7b+sft-1c146b00/Q8_0': 14, 'qwen3-1.7b+sft-365cf651/Q4_K_M+imat-greek': 12, 'qwen3-1.7b+sft-365cf651/Q8_0': 19, 'qwen3-1.7b+sft-8553b093/Q4_K_M+imat-greek': 15, 'qwen3-1.7b+sft-8553b093/Q8_0': 18}). Copies are not valid, so a copying rung is judged on very few answers and its valid-only rate (and the paired delta, which keeps only jobs valid in both rungs) is unstable."
  ]
}
```
