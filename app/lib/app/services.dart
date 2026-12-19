import 'dart:io';

import 'package:http/http.dart' as http;

import '../device/device_info.dart';
import '../device/recommender.dart';
import '../download/interfaces.dart';
import '../licences/licence_notices.dart';
import '../rag/bundle.dart';
import '../rag/dense.dart';
import '../rag/pipeline.dart';
import '../runtime/llm_runtime.dart';

/// Explicit opt-out: retrieve with the question as typed (no Greeklish step).
/// The default is NOT this: see [AppServices.queryTransform].
Future<List<String>> identityQueryTransform(String q) async => [q];

/// App version recorded in result files; must equal `version:` in pubspec.yaml (a test checks it).
const String appVersion = '0.1.0+1';

/// Manifest/file name for a catalog candidate (names must pass `isSafeName`).
String entryNameFor(Candidate c) =>
    '${c.id.replaceAll(RegExp(r'[^A-Za-z0-9]+'), '-').replaceAll(RegExp(r'^-+|-+$'), '')}.gguf';

/// Everything the app needs from the outside world, injected once at the
/// composition root (`main.dart`). Nothing in lib/ui reaches for a global.
class AppServices {
  AppServices({
    required this.dataDir,
    required this.deviceProbe,
    required this.speedProbe,
    required this.catalog,
    required this.runtime,
    required this.verifier,
    required this.httpClient,
    required this.manifestUrl,
    required this.connectivity,
    required this.freeSpace,
    required this.loadBundle,
    required this.embedder,
    required this.loadLicences,
    this.queryTransform,
    this.fakes = const [],
    this.bannerKey = 'demo.banner',
    this.wifiOnly = true,
    this.externalDir,
    this.thermalSample,
    this.loadSmokeQuestions,
    this.runtimeMeta = const {'runtime': 'fake runtime', 'threads': null, 'ctx': null},
    this.measuresOnDevice = false,
  });

  /// Directory a speed-probe result file is written to (real: the app's external files dir, readable with adb
  /// `/sdcard/Android/data/<pkg>/files`). Null function or null result: the file cannot be written and the UI says so.
  final Future<Directory?> Function()? externalDir;

  /// One thermal/battery reading (`thermal_status`, `battery_temp_c`, `battery_percent`), null fields when unreported.
  final Future<Map<String, Object?>?> Function()? thermalSample;

  /// The fixed smoke-test question list (JSON text of `assets/smoke_questions.json`). Null: the smoke test is unavailable.
  final Future<String> Function()? loadSmokeQuestions;

  /// Runtime facts for the result metadata: `runtime` (name+version), `threads`, `ctx`.
  final Map<String, Object?> runtimeMeta;

  /// True only when runtime and probe are real on-device parts. Otherwise the result file says
  /// "STUB BACKEND, not a measurement".
  final bool measuresOnDevice;

  final Directory dataDir;
  final DeviceProbe deviceProbe;
  final SpeedProbe speedProbe;
  final CandidateCatalog catalog;
  final LlmRuntime runtime;
  final Verifier verifier;
  final http.Client httpClient;
  final Uri manifestUrl;
  final ConnectivityProbe connectivity;
  final FreeSpaceProvider freeSpace;

  /// Loads the installed index bundle (real: `IndexSync` + `loadBundleDir`).
  final Future<Bundle> Function(Directory dataDir) loadBundle;
  final Embedder embedder;
  final Future<LicenceNotices> Function() loadLicences;

  /// Query rewriting for retrieval. When null (the default) the Greeklish
  /// transform (`lib/text`) is built from the vocabulary of the loaded index
  /// chunks, so Greeklish questions are transliterated for matching only.
  final QueryTransform? queryTransform;
  final bool wifiOnly;

  /// Names of every fake in this composition. Non-empty means the UI shows the
  /// persistent DEMO banner.
  final List<String> fakes;

  /// String-table key of the banner headline: `demo.banner` (fakes) or `demo.bannerReal` (real parts, with the
  /// unmeasured/placeholder ones named in [fakes]).
  final String bannerKey;

  bool get isDemo => fakes.isNotEmpty;
}

/// Raised by a composition when something the app needs to answer cannot start (embedder assets missing or failing
/// to load, index not installable). The controller shows [key] as an explicit error state; it never falls back to a
/// fake answer.
class StartupFailure implements Exception {
  StartupFailure(this.key, [this.detail = '']);
  final String key;
  final String detail;
  @override
  String toString() => 'StartupFailure($key) $detail';
}

/// Raised by a speed probe that cannot run yet (for example no model installed before the first download). The
/// controller then shows no speed line instead of a number.
class SpeedProbeUnavailable implements Exception {
  SpeedProbeUnavailable([this.reason = '']);
  final String reason;
  @override
  String toString() => 'SpeedProbeUnavailable $reason';
}
