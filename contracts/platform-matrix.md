# Platform matrix

Status: draft, open fields marked OPEN.

- Android arm64: tiers A/B/C, see docs/DEVICE_MATRIX.md. OS versions: OPEN (Q1).
- iOS arm64: OPEN (Q1, Q6). Jetsam limits and increased-memory-limit entitlement: to verify.
- Windows x86 laptop: desktop proxy only; never quoted as a phone number.
- Windows x86 laptop, compression/adaptation experiments (plan X0): llama.cpp b13024 CPU/CUDA 12.4 builds, bitsandbytes 4-bit and WSL2 are checked by `tools/toolchain_check.py` (desktop proxy, not a phone measurement; results in `runs/toolchain.json`). Native 4-bit and WSL GPU passthrough are untested until that capture says otherwise.
- Runtime per platform: OPEN until P3 measurements (plan: runtime decision matrix).
- Android first or both: OPEN (Q6).
- Android minSdk: 33 (Android 13+), a placeholder from plan Q1 until Q1 closes; set in `app/android/app/build.gradle.kts` and enforced in `AndroidDeviceProbe`. Not tested on a real phone.
- Android backup/network hygiene: `allowBackup=false`, backup and data-extraction rules exclude all domains, cleartext traffic disabled, permissions limited to INTERNET + ACCESS_NETWORK_STATE.
