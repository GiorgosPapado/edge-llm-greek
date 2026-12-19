# Model card template (one card per shipped model tier)

Plan P7: "Model card per tier: intended use, Greek-only, measured limits with metadata, failure modes, not-found
behaviour, agronomic-advice disclaimer." Copy this file to `docs/model_cards/<model-id>.md` and fill it in.

## Rule that overrides everything below

**No section may state a number without a committed results file.** A number in a card is either copied from a committed
file that is named next to it (path, and the field it came from), or it reads `NOT MEASURED`. Not "about", not
"expected", not a vendor figure unless it is labelled `vendor-reported` and kept out of our tables (docs/REPORTING.md).
Desktop numbers say "desktop proxy, not a phone measurement". Nothing in this template has been measured yet: every
`NOT MEASURED` below stays until the named file exists and is committed.

## 1. Identity

| Field | Value |
|---|---|
| Card for | `<model id from the catalog, e.g. a Qwen3 / Gemma 4 / Llama-Krikri entry>` |
| File / quant | `<file name>` / `<quant>` (from the signed manifest) |
| SHA-256 | `<from the signed manifest; the app checks it at install>` |
| Model revision | `<40-hex commit from the manifest URL>` |
| App version, index version | `<appVersion>`, `<index_version of the smoke file>` |
| Runtime + version | `<llamadart x.y.z (llama.cpp ...)>` |
| Tier | `<A/B/C>`; tier boundaries are placeholders until `results/` holds a tier measurement: NOT MEASURED |
| Licence row | `<id in data/registry/licences.yaml>`, status `<copy>` (see section 7) |

## 2. Intended use

- Answer Greek questions about farming and farm employment from a **bundled public-source corpus**, offline, on the phone.
- Answers must come from retrieved passages; each answer shows its sources.
- Not for: veterinary, legal, tax or medical decisions; dosing or mixing of plant-protection products; anything
  where a wrong answer causes harm without a human check.

## 3. Language (Greek-only claim)

- Supported: Greek. Informal Greek without accents and Greeklish questions are normalised for retrieval only.
- English: NOT MEASURED for this model. No phone or model-level English result exists. The desktop gate study
  (`results/rag/gate_calibration.json`, invented corpus, desktop proxy) contains English questions (per-language
  score distributions under its `en` keys), but this template makes no English claim from it; cite a number only after
  reading the exact field. An English smoke question is reported apart from the Greek headline and is never a pass for
  the Greek-only product.
- Other languages: unsupported, no evidence.

## 4. Measured limits (each row needs its file)

Every row repeats the REPORTING metadata block: device, SoC, OS, runtime + version, model + revision + quant, ctx,
threads, prompt length, run count, date, git sha, source results file.

| Quantity | Value | Results file that must fill it | Label |
|---|---|---|---|
| Decode speed (tokens/s) | NOT MEASURED | `speed_probe_<stamp>.json` pulled from the phone, copied to `results/` and committed | phone measurement: single short run |
| Model load time (s) | NOT MEASURED | same speed_probe file (`result.load_seconds`) | as above |
| Time to first token on the app's real path | NOT MEASURED | `smoke_<stamp>.json` (`questions[].time_to_first_token_ms`), committed. **Caveat, to be printed next to any such value:** it includes retrieval and query embedding, uses a short prompt (far below 2k tokens), the first question is a cold start, and each value is one observation. It is NOT the plan's p50 <= 4 s at 2k tokens budget metric (the file says `ttft_comparable_to_budget: false`). | phone measurement: functional smoke, invented corpus, single run |
| Sustained speed / thermal behaviour | NOT MEASURED | a sustained-run results file (plan P3/P6, 10-minute run); the speed probe cannot see throttling | NOT MEASURED |
| Peak memory | NOT MEASURED | a runtime memory measurement file | NOT MEASURED |
| Retrieval recall@4 | NOT MEASURED on device | `results/rag/*` (desktop proxy: `embedder_study.md`); on-device needs its own file (plan gate G4) | desktop proxy, not a phone measurement |
| Not-found gate false-accept / false-reject | NOT MEASURED on device | `results/rag/gate_calibration.md` (desktop proxy, INVENTED corpus) | desktop proxy, not a phone measurement |
| Answer quality in Greek | NOT MEASURED | a committed Greek eval result for this model (none exists; the catalog has no quality scores on purpose) | NOT MEASURED |
| Offline answers | NOT MEASURED | `smoke_<stamp>.json` with `offline_label` = "offline answer proven" (airplane mode switched on by hand), committed. Quote it as "all N samples read none (point-in-time readings, not continuous)", with N from `network.sample_count`; it does not prove that no traffic happened between readings. | phone measurement |

The smoke file is a functional check on an invented corpus. Its counts (answered, refused, gold in top 4) are not an
accuracy and never go into this table as a quality figure. Gold-in-top-4 must be quoted with the chance level the file
records (`summary.gold_in_top4_chance`: 4 random chunks of the ~64-chunk invented index). `keywords_present_substring` is a
substring check and NOT a correctness check. English and in-sample rows are reported apart from the Greek headline.

## 5. Failure modes (qualitative; add a number only with a file)

Describe only what has been observed and where it was recorded; unobserved modes are listed as "not yet observed", not
as "does not happen".

- Wrong or invented content in an answer: guard flags `noOverlap` (answer shares no words with the sources),
  `dump` (copies the context), `repetition`, `nonGreek` exist in the app; their false-alarm and miss rates are NOT MEASURED.
- Gate accepts an out-of-corpus question (false accept) or refuses an in-corpus one: rates only from
  `results/rag/gate_calibration.md` / `.json` (desktop proxy, invented corpus); on device NOT MEASURED. Per-language
  behaviour: see the `en` keys of the JSON; no per-language statement is made here until the exact field is cited.
- Chat template mismatch: Gemma 4 and Llama 3 templates are UNVERIFIED against the real GGUF files (docs/APP_TEST_BUILD.md).
- Model fails to load (RAM, unsupported architecture): the app keeps or restores the previous model; frequency NOT MEASURED.
- Slow answers on low-RAM phones; throttling after minutes: NOT MEASURED.

## 6. Not-found behaviour

- The app refuses when the retrieval gate scores the question below its threshold and says the sources do not cover it;
  it then shows no model text.
- Gate in use: `<score name, threshold, status from the smoke/speed file `gate` block>`. Status `provisional_synthetic`
  means calibrated on an invented corpus only; `calibrated` is not allowed until a real-corpus result is committed.
- Observed on the phone: NOT MEASURED (fill from `smoke_<stamp>.json`: `not_found_refused` / `not_found_total`, as counts, with the invented-corpus caveat).

## 7. Licence obligations (copy from `data/registry/licences.yaml`; do not paraphrase away conditions)

Status of every row today: `unverified` (read by an AI agent from primary text, not confirmed by a human). A card may
not say "verified" until the row has `status: verified`, `verified_on`, a real `source_url` and `verifier`.

| Model family | Licence row | Status | Obligations to meet when shipping |
|---|---|---|---|
| Qwen3 0.6B / 1.7B / 4B / 8B | `qwen3-0.6b-1.7b-4b`, `qwen3-8b` | unverified | Apache-2.0: keep the licence text and notices in the app's licence screen |
| Gemma 4 E2B / E4B | `gemma-4-e2b`, `gemma-4-e4b` | unverified | read the Gemma terms in the row; pass-through restrictions and notice as the row says |
| Llama-Krikri-8B-Instruct | `llama-krikri-8b` | unverified | **"Built with Llama"** attribution shown in the app; the "Llama" name prefix (satisfied by the model name); the **NOTICE** text "Llama 3.1 is licensed under the Llama 3.1 Community License, Copyright (c) Meta Platforms, Inc. All Rights Reserved." bundled; the **Acceptable Use Policy** (https://llama.meta.com/llama3_1/use-policy) passed to users; the 700M MAU clause. The ilsp repos have no LICENSE file (card metadata only): applicability rests on that metadata. Outputs as training data: unchecked. `commercial_ok` stays conditional. |
| Runtime and plugins | `llamadart`, `llama.cpp`, `onnxruntime`, `flutter-onnxruntime` | unverified | notices of the bundled native archives must be read before shipping |

Before release (plan P7): `verified_on` within 90 days for every shipped artefact, NOTICE bundled, AUP passed on.

## 8. Agronomic-advice disclaimer (text the card and the app must carry)

The app's own text (`chat.disclaimer`, `app/lib/app/strings.dart`), reproduced verbatim, not weakened:

- Greek: "Δεν αποτελεί γεωπονική συμβουλή. Ελέγξτε την ετικέτα προϊόντος και συμβουλευτείτε γεωπόνο."
- English: "Not agronomic advice. Check the product label and consult an agronomist."

## 9. Checklist before the card is published

- [ ] Every number has a committed results file named next to it; every other value reads `NOT MEASURED`.
- [ ] Every number carries the REPORTING metadata block and the right label (phone / desktop proxy / STUB / vendor-reported).
- [ ] No quality claim anywhere (no "accurate", "reliable", "good Greek") without a committed Greek eval result.
- [ ] Section 7 matches `data/registry/licences.yaml` today, and no row is called verified unless it is.
- [ ] Section 8 disclaimer present.
