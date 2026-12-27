# Phone measurements, 2026-12-05 to 2026-12-27 (Samsung SM-S931B, Android 16)

Raw files pulled unchanged with `adb pull` from the app's external files dir. Each file carries its own metadata block
(device as read from the OS and unverified, model id + sha256 + revision, runtime llamadart 0.25.0, sampler, thermal,
timestamp, caveats). Read them with `python tools/read_smoke_result.py <file>`.

| File | Model | Network | Note |
|---|---|---|---|
| `speed_probe_20261205T174707Z.json` | Qwen3-0.6B Q4_K_M | n/a | 97.6 tok/s decode, 0.85 s load |
| `smoke_20261205T174716Z.json` | Qwen3-0.6B Q4_K_M | wifi (NOT offline) | functional smoke only |
| `speed_probe_20261205T175234Z.json` | Gemma 4 E2B-it Q4_K_M | n/a | 24.9 tok/s decode, 3.9 s load |
| `smoke_20261205T175247Z.json` | Gemma 4 E2B-it Q4_K_M | none x12 (offline proven) | functional smoke only |
| `speed_probe_20261218T135407Z.json` | Gemma 4 E2B-it Q4_K_M | n/a | 26.1 tok/s decode, 2.4 s load |
| `smoke_20261218T135149Z.json` | Gemma 4 E2B-it Q4_K_M | wifi (NOT offline) | functional smoke only |
| `speed_probe_20261227T165411Z.json` | Qwen3-0.6B Q4_K_M | n/a | 93.2 tok/s decode, 0.89 s load |
| `smoke_20261227T165439Z.json` | Qwen3-0.6B Q4_K_M | wifi (NOT offline) | functional smoke only |

All of these are phone measurements: one short run, 48 tokens for the probes, no warmup, no sustained-load result.
The smoke runs use the INVENTED corpus and are counts of one run, not an accuracy or quality claim.

Read by hand (Gemma smoke): the three `dump`-flagged answers (smoke-01/-03/-06) are one retrieved chunk repeated with a
`[1]` citation, which is what a grounded extractive answer looks like, so `dump` is not a template fault here.
smoke-01 answered about harvest for a pruning question because retrieval missed the gold chunk (gold not in top 4).

2026-12-27 was a clean install of a release APK (debug-signed) built from the private development repository: download,
checksum, model load, speed probe and smoke test all completed. The answered/refused outcome of all 10 questions was the
same as on 2026-12-05.

Read by hand (Qwen3-0.6B smoke, 2026-12-27): "answerable answered 5/5" overstates it. smoke-01 and smoke-06 say the
information was not found, smoke-03 and smoke-04 are wrong, and smoke-02 is half right (season right, recording method wrong).
