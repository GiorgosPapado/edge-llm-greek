# Android personal test build: how it is composed and what is still fake

Not a release. Nothing here has run on a phone yet. Licences of every model and library are UNVERIFIED
(`data/registry/licences.yaml`, rows `qwen3-gguf-repacks-test-build`, `pinenacl`, `flutter-onnxruntime`, ...).

## Composition (`app/lib/app/real_composition.dart`, used by `main.dart` on Android only)
Desktop runs and tests keep `demoServices` (all fakes, red DEMO banner).

| Part | Real composition |
|---|---|
| Runtime | `LlamaRuntime` (llama.cpp via llamadart), 4 threads, ctx 4096 |
| Device, network, free space | Android platform probes |
| Manifest | signed JSON bundled as asset `assets/manifest.json`, verified with Ed25519 (pinenacl 0.6.0); the public key is a DEV key constant in `lib/download/ed25519_verifier.dart` |
| Model download | `dart:io` HTTP client (connect/idle timeouts 30 s), ranged resume, SHA-256 check, A/B slots, self-test; URLs are `/resolve/<commit sha>/<file>` |
| Embedder | multilingual-e5-small int8 ONNX (flutter_onnxruntime), Dart tokenizer; copied from assets into app-private storage on first run |
| Index | bundle built by `build-index` (e5-small pinned revision, `passage: ` prefix, fp32 rows) from the INVENTED synthetic corpus `data/eval/synthetic_retrieval/passages.jsonl`; installed on first run through `IndexSync.installLocal`; embedder id/revision/normaliser checks stay active |

Banner (exactly what is still unmeasured or unverified): model catalog (placeholder numbers), index (invented sample
passages), DEV signing key, licences unverified, speed probe (needs an installed model).

If the embedder files are missing/corrupt, the index does not match, or the model does not load, the app shows an
explicit failed screen (`start.embedder.missing`, `start.embedder.load`, `start.index`, `start.runtime`) and never answers.

## Embedder assets: build approach
`app/assets/local/` is listed in pubspec and always exists (it holds a tracked README); its other content is gitignored.
* Clean clone: `flutter build apk --release --target-platform android-arm64` works (69 MB APK); the app then shows
  `start.embedder.missing` after a model is installed.
* Prepared tree: `python tools/prepare_local_assets.py` copies the int8 ONNX (118 MB) and `tokenizer.edgetok` (5.3 MB)
  from `models/` into `app/assets/local/` and writes `embedder.json` (SHA-256 + size, re-checked after the copy on the
  phone); the APK is then about 150 MB.
Reason for assets over a download: the int8 file is our own export and has no pinned public URL yet.

## Release builds run R8
Release builds minify with R8 (Flutter default); debug builds do not, so a stripped class only shows up on a release APK.
`app/android/app/proguard-rules.pro` keeps `ai.onnxruntime.**`: ONNX Runtime's native code finds those Java classes by name
through JNI. Without the file the release app aborts in `OrtSession.run` at the first embed (seen on the S25 on 2026-12-04:
`JNI DETECTED ERROR: java_class == null in GetMethodID`). After adding a plugin that uses JNI, run the release APK once.

## Not-found gate
The gate that refuses a question before any generation uses the MARGIN score S2 (best dense cosine minus the mean of the next
19, maximum over query variants; `src/edge_llm/rag/gate.py`, mirrored in `app/lib/rag/gate.dart`), with one threshold for all
scripts. Score kind, threshold, status and results file travel in the `gate` block of the bundled index `manifest.json`
(`build_app_assets.py index` writes it from `results/rag/gate_calibration.json`: dev threshold 0.023529981311998904 at
false-reject <= 5%, n = 330 dev questions in 57 clusters). The block also carries `corpus_fingerprint` (the index it was
chosen for), `results_sha256` (SHA-256 of the results file) and `n_clusters`; if the block's fingerprint is missing or differs
from the loaded bundle's, the app falls back to the placeholder 0.3 cosine gate and says so in the status text (chat and
Settings). The status is `provisional_synthetic`, never `calibrated`: the calibration corpus
is INVENTED and the owner decision (2026-12-04) is PROVISIONAL. What the committed study (desktop proxy, not a phone
measurement) does and does not show: on the test split S2 minus S1 AUC is +0.023 with a 95% CI (-0.0006, 0.0476) that
includes 0; test false-accept is 26.9% (CI 13.5-42.3%) at a false-reject of about 4%; English is weak (4 of 14 in-corpus
English questions are refused at the dev threshold). Nothing was measured on a phone; int8 and fp32 cosines differ (parity
0.98-0.99), so the threshold may shift on device. A bundle without a `gate` block still loads and keeps the old 0.3 cosine
rule with status `placeholder`; a block that claims `calibrated` without a results file and a non-synthetic corpus is refused
at load. The chat shows the score, threshold and "provisional gate, invented corpus" under every not-found message, and
Settings shows the same status. Python and Dart decide identically on `tests/fixtures/conformance/gate.json`.

Limits of this gate. FRR/FAR are descriptive of THIS invented test; real farmer questions are probably harder, so expect
more wrong refusals and wrong answers than the table says. The gate block lives in the bundled index `manifest.json`, which is
inside the APK asset: it is covered by the APK signature, NOT by the Ed25519 model-manifest signature (that signs only the
model download manifest). English questions are refused more often (4 of 14 in-corpus test English questions (results/rag/gate_calibration.json, results/test/chosen_score_per_language/en: false-reject 0.2857, n=14, 95% CI 0.07-0.57; a small sample)), so the app is
Greek-first. The threshold is specific to this embedder, quantisation, corpus and query transform and must not be reused for
another corpus. The test split is ledger-guarded (the ledger `runs/test_ledger.jsonl` is local and gitignored; its line hash is
in `results/rag/gate_calibration_ledger.txt`); "no out-of-corpus item changed after the first retrieval look" could not be
verified (see that file).

## Release signing (opt-in)
Without `app/android/key.properties` the release APK is signed with the Android DEBUG key: fine for a personal test build,
never for distribution. With the file, the release build uses your key (tested 2026-12-04 with a throwaway key: the APK
certificate changed from "CN=Android Debug" to the key's DN, then the throwaway key and file were deleted).
To create your key (outside the repo; `key.properties`, `*.jks` and `*.keystore` are gitignored):
```
keytool -genkeypair -keystore %USERPROFILE%\.edge-llm\release.jks -alias edge-llm -keyalg RSA -keysize 2048 -validity 10000
# app/android/key.properties (gitignored):
#   storeFile=<your-home>/.edge-llm/release.jks
#   storePassword=...   keyPassword=...   keyAlias=edge-llm
```
Back the keystore up: Android refuses to update an installed app signed with a different key, so a lost or replaced key
means uninstalling (and losing the app's downloaded model and index). Switching an installed debug-signed test build to a
release key also needs one uninstall.

## Smoke test (P6)
Plan P6: "install -> download -> checksum -> offline answer to 10 fixed questions in airplane mode". Typing Greek over adb is
unreliable, so the 10 questions live in the app (`app/assets/smoke_questions.json`, invented text; the gold passage ids are
passages of the invented corpus `data/eval/synthetic_retrieval/passages.jsonl`). Nothing has run on a phone yet: this
section describes the procedure, not a result.

Question set: 4 Greek answerable, 1 informal Greek (no accents) not-found, 1 Greeklish answerable, 1 English answerable,
2 off-topic not-found (Greek, English), 1 near-domain not-found (walnut trees, not in the corpus). All 10 are FRESH: none is
a line of any `data/eval` file (checked by folded exact match, `tests/unit/test_read_smoke_result.py`), each carries a
`source_overlap` note and `in_sample: false`. The gate threshold was calibrated on `data/eval/out_of_corpus`, so reusing
those questions would not test it; if a question ever is in-sample it must say `in_sample: true`, and the file then
reports it apart from the headline.

1. Install the build, finish onboarding, download the model (Wi-Fi) so the model and the index are installed and checked.
2. **Switch airplane mode on by hand** (and leave Wi-Fi off). The app cannot do this. The label "offline answer proven" is
   written only if ALL network readings were `none`: one before the run, one after each question, one after the run (12 for
   10 questions). They are point-in-time readings, not continuous monitoring, so traffic between readings is not excluded.
   Otherwise the file says "NOT offline: network was available" (or "network state unknown").
3. Settings > "Run smoke test (10 questions)". The questions run through the same chat path as typed ones (retrieval,
   not-found gate, runtime, prompt). The screen stays locked (no back, no chat, no other actions, no Delete) until it
   finishes. Each question has a 120 s time limit: a question that exceeds it is recorded as an error with reason `timeout`,
   the run stops, and a PARTIAL file is written (`run_status: timeout/partial`). The "Cancel test" button ends the run the
   same way (`run_status: cancelled/partial`, the cancelled question is recorded as `stopped`). Both restore the model and
   rebuild the chat. If the model cannot be restored afterwards the run is marked failed (`run_status: restore_failed`, a
   note in the file). The questions are removed from the chat afterwards.
4. The screen shows a short summary and the file path. The file is `smoke_<UTC stamp>.json`, next to the speed-probe file.
5. Pull it and read it:
```
adb pull /sdcard/Android/data/com.edgellm.edge_llm_app/files/smoke_<stamp>.json
python tools/read_smoke_result.py smoke_<stamp>.json
```
`read_smoke_result.py` validates the metadata block (sampler, repeat/warm-up runs, device specs, per-row prompt length and
cold-start flag, the TTFT caveat), the label rules and that the summary counts equal the rows (exit 1 on problems), and
prints one row per question, then the headline, English, in-sample and per-variant lines.
To use the file as evidence, copy it into `results/` and commit it with its metadata; until then no number from it may be quoted.

What the file is: a functional smoke on an INVENTED corpus, single run, label "phone measurement: functional smoke on an
INVENTED corpus, single run, not a quality evaluation" (a demo/stub composition is labelled "STUB BACKEND, not a measurement").
- Per question: the gate decision and score, the top-4 source ids and whether the expected passage is among them, the answer
  (cut at 600 characters), the guard flags, prompt length, `cold_start` (first question), and times.
- `keywords_present_substring`: whether the expected words occur in the answer (substring check after lowercasing and
  removing accents). It is NOT a correctness check: a wrong answer can contain the words, a right one can use others. A
  keyword that already occurs in the question is ignored.
- Time to first token starts at the beginning of retrieval (query embedding included), uses a short prompt, the first question is
  a cold start, and each value is one observation: it is NOT the plan's p50 <= 4 s at 2k tokens budget metric (the file says
  `ttft_comparable_to_budget: false`).
- `sampler`: temperature actually sent (0.0); top_p, top_k and seed are not set by the app, engine defaults apply, values not
  recorded. Also `repeat_runs: 1`, `warmup_runs: 0`, `device_specs: "as read, unverified"`; `is_emulator` is null (not read).
- Summary: the headline counts cover fresh Greek-script questions only (el, el_informal, greeklish). English, in-sample rows
  and each variant are reported apart. Gold-in-top-4 comes with its chance level (4 random chunks of the ~64-chunk index,
  about 6%): with this small corpus top-4 containment is weak evidence. None of it is an accuracy or a quality claim.
A failed model load or an unreadable question list shows a message and writes no file.

## Model list
`data/registry/app_models.yaml` (resolved 2026-12-04) pins seven Q4_K_M GGUF files by commit sha: Qwen3 0.6B / 1.7B / 4B / 8B,
Gemma 4 E2B / E4B (unsloth repacks) and Llama-Krikri-8B-Instruct (ilsp, Greek-specialised, Llama 3.1 licence).
Sizes and SHA-256 are Hugging Face LFS metadata, re-checked with `build_app_assets.py check`. The catalog tiers and
bits per weight are unmeasured placeholders; architecture fields come from each model's `config.json` (read from `main`,
not the pinned commit). Licences are UNVERIFIED: a research agent read the texts, no human did
(`data/registry/licences.yaml`). Gemma 4 and Krikri have not been run on a phone. Whether llamadart 0.25.0 (bundled llama.cpp
v1.1.0, commit 171527522610996f5f0acf12334e185156ca8f44) loads the `gemma4` architecture is UNVERIFIED. The app's
`PromptBuilder` templates were compared on 2026-12-05 with the `tokenizer.chat_template` read from the header of each
pinned GGUF (HTTP Range, about 8-16 MB per file, no weights downloaded; `tools/check_chat_templates.py`, jinja2 3.1.6
sandboxed render, `bos_token` empty because the app never writes the BOS). Our rendered prompts for invented Greek /
English / Greeklish / control-token messages are in `tests/fixtures/templates/golden.json` (template text is not stored,
only sha256 and length); `app/test/prompt/chat_template_golden_test.dart` asserts equality. Per model:
- Qwen3 0.6B (sha256 `5da44855...cb4`, 4905 chars), 1.7B (`8428c815...ccab`, 4761), 4B and 8B (identical,
  `57f1fd00...0361`, 4100): MATCH, with thinking off (empty think block).
- Gemma 4 E2B and E4B (identical, `241c50d8...00b7`, 18808 chars): MISMATCH, fixed. The template has a native `system`
  turn; the app had folded the system text into the user turn. Now `<|turn>system\n...<turn|>\n<|turn>user\n...`.
- Llama-Krikri-8B (`e10ca381...4b65`, 4614 chars): MISMATCH, fixed. The template prefixes the system turn with
  `Cutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n`; the app now does the same.
Full hashes are in the fixture. `make`-free re-check: `EDGE_LLM_NETWORK=1 pytest -m network tests/unit/test_chat_template_golden.py`
or `python tools/check_chat_templates.py verify`. Still UNVERIFIED: llama.cpp's own template engine (minja) was not run,
so the jinja render is a stand-in; and no model has been run on a phone with these prompts.

### Quality scores are absent on purpose
No catalog entry carries a `quality` score: none exists until a committed Greek eval result does (docs/REPORTING.md: no
claim without a committed results file). Consequences, all by design:
- First run: the recommender ranks only by what it can know and says so. The pick is the largest model that fits the
  device's RAM, storage and speed budgets, shown with the label "NO quality evidence"; it is not a quality ranking.
- Every model stays selectable (first-run list and model manager) with the warning "no quality score ..." and the
  "Not scored for quality" tag. Nothing is refused for lacking a score; real budget failures are still shown as warnings.
- RAM estimate: weights are `max(params x bits/8, GGUF file size)`. Gemma 4 E2B/E4B are 3.1 / 5.0 GB on disk (per-layer
  embeddings) although their "effective" size is 2 / 4 B. The tier envelope (params 0.5-4 B) is unchanged, so 8B models
  still warn as extrapolation.
- To add scores later: put `quality` in `data/registry/app_models.yaml` only from a committed eval file, then rerun the
  `manifest` step below.

## Rebuilding the committed assets
```
pip install cryptography
python tools/sign_manifest.py keygen          # once; key in ~/.edge-llm/ (outside the repo); prints the public key
python tools/build_app_assets.py check        # re-verify sizes and SHA-256 of the pinned files on Hugging Face
python tools/build_app_assets.py manifest     # signed manifest + placeholder catalog
python tools/build_app_assets.py index        # bundle (needs the embed extra and models/embed/multilingual-e5-small)
```
A new key means updating `devManifestPublicKeyHex`; `tests/unit/test_app_assets.py` checks key and signature agree.
