import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:flutter/foundation.dart';

import '../device/device_info.dart';
import '../device/recommender.dart';
import '../prompt/prompt_builder.dart' show ChatTemplates;
import '../download/atomic_file.dart';
import '../download/interfaces.dart';
import '../download/manifest.dart';
import '../download/model_slots.dart';
import '../runtime/llm_runtime.dart';
import '../text/greeklish.dart' show Vocabulary;
import '../text/query_transform.dart';
import '../rag/gate.dart' show GateConfig;
import 'chat_controller.dart';
import 'progress_client.dart';
import 'smoke.dart';
import 'services.dart';
import 'strings.dart';

part 'app_controller_model_change.dart';
part 'app_controller_records.dart';
part 'app_controller_smoke.dart';
part 'app_controller_speed_probe.dart';

/// First-run state machine:
/// onboarding -> probing -> recommendation -> downloading <-> paused ->
/// selfTest -> ready (chat). Any step can end in [failed].
enum AppPhase { loading, onboarding, probing, recommendation, downloading, paused, selfTest, ready, failed }

enum AppTheme { system, light, dark }

enum ModelChangeStatus { idle, preparing, downloading, selfTest, done, failed }

enum SpeedProbeStatus { idle, running, done, unavailable, failed }

enum SmokeStatus { idle, running, done, unavailable, failed }

/// One row of the model manager: a catalog candidate with its predicted fit on this device.
class ModelOption {
  const ModelOption({
    required this.candidate,
    required this.evaluation,
    required this.recommended,
    required this.installed,
    required this.warnings,
  });
  final Candidate candidate;

  /// Null when the recommender could not evaluate anything (device RAM below every measured tier).
  final Evaluation? evaluation;
  final bool recommended;
  final bool installed;

  /// Predicted failures (RAM, storage, speed, extrapolation) plus the unscored warning. Shown, never hidden.
  final List<String> warnings;

  bool get fitKnown => evaluation != null;
  bool get fits => evaluation?.feasible ?? false;

  /// Never scored for quality: selectable here, but only after an explicit warning (no number is invented).
  bool get unscored => candidate.quality == null;
}

/// Label written into every speed-probe result file when the numbers come from a real phone run.
const String speedProbeLabelPhone =
    'phone measurement: single short run, unverified device specs, not a sustained result';
const String speedProbeLabelStub = 'STUB BACKEND, not a measurement';

/// The pinned commit of a model download URL (`.../resolve/<40 hex>/<file>`), or null when the URL has none.
String? modelRevisionFromUrl(String url) =>
    RegExp(r'/resolve/([0-9a-fA-F]{40})/').firstMatch(url)?.group(1)?.toLowerCase();

class AppController extends ChangeNotifier {
  AppController(this.services, {ModelSlots? slots}) {
    _client = ProgressClient(services.httpClient, onProgress: _onBytes);
    _manager = StashingDownloadManager(
      client: _client,
      connectivity: services.connectivity,
      freeSpace: services.freeSpace,
      stash: Directory('${services.dataDir.path}/stash'),
      wifiOnly: services.wifiOnly,
      // DownloadManager retries a short stream after a backoff sleep; an
      // interrupt (pause/cancel) must abort there instead of retrying.
      sleep: (d) async {
        if (_client.interrupted) throw _client.interruption;
        await Future<void>.delayed(d);
        if (_client.interrupted) throw _client.interruption;
      },
    );
    _slots = slots ?? ModelSlots(Directory('${services.dataDir.path}/models'));
  }

  final AppServices services;
  late final ProgressClient _client;
  late final StashingDownloadManager _manager;
  late final ModelSlots _slots;

  AppPhase phase = AppPhase.loading;
  AppLang lang = AppLang.el;
  AppTheme theme = AppTheme.system;
  bool telemetryOptIn = false; // opt-in, off by default; nothing is ever sent
  bool _onboarded = false;

  DeviceInfo? device;
  SpeedProbeResult? speed;
  Recommendation? recommendation;
  String? selectedId;
  List<String> selectionWarnings = const [];
  bool selectionRefused = false;

  int downloadedBytes = 0;
  int totalBytes = 0;

  /// String-table key describing why [phase] is [AppPhase.failed].
  String? failureKey;
  AppPhase _retryPhase = AppPhase.probing;

  ChatController? chat;
  String? installedModelId;

  /// True when the installed model id matched no template rule and the chat uses [ChatTemplates.fallback]. Surfaced
  /// (not silent) so the UI/tests can warn that answers may be malformed for that model.
  bool chatTemplateFallback = false;

  /// True when the app could not load the active model at startup and went back to the previous one (shown in
  /// Settings; the user is never left on a different model silently).
  bool restoredPreviousModel = false;
  int? installedModelBytes;
  String? indexVersion;

  /// Number of chunks of the loaded index (for the top-4 chance level in result files).
  int? indexChunkCount;

  /// The not-found gate of the loaded bundle (null before the chat is ready).
  GateConfig? gate;

  /// Why [gate] is the placeholder although the index carries a gate block (null when the block is in use).
  String? gateFallback;

  // ---- model manager (Settings) ----
  ModelChangeStatus modelChangeStatus = ModelChangeStatus.idle;
  List<ModelOption> modelOptions = const [];
  bool modelOptionsFailed = false;
  String? modelChangeTargetId;

  /// String-table key of why the last model change failed (`dl.fail.*`, `model.change.*`).
  String? modelChangeFailureKey;

  // ---- speed probe (Settings) ----
  SpeedProbeStatus speedProbeStatus = SpeedProbeStatus.idle;
  SpeedProbeResult? probeResult;
  String? probeFilePath;

  /// Why the probe has no number (`speed.unavailable`, `speed.failed`), or why the file was not written.
  String? probeProblemKey;
  Map<String, Object?>? probeRecord;

  // ---- smoke test (Settings) ----
  SmokeStatus smokeStatus = SmokeStatus.idle;
  Map<String, Object?>? smokeRecord;
  String? smokeFilePath;

  /// Why the smoke test has no result (`smoke.*`), or why its file was not written.
  String? smokeProblemKey;

  /// 0-based index of the question being run, and how many there are (progress line).
  int smokeProgress = 0;
  int smokeTotal = 0;

  /// Longest a single smoke question may take (retrieval + generation). A question that exceeds it is recorded as an
  /// error with reason `timeout`, the run ends as `timeout/partial`, and the chat is rebuilt. Tests shorten it.
  Duration smokeQuestionTimeout = const Duration(seconds: 120);

  bool _smokeCancel = false;

  bool _disposed = false;

  /// Anything that owns the single runtime (or replaces the model) is running: the composer, back navigation and the
  /// other long actions must wait.
  bool get heavyBusy => modelChangeBusy || speedProbeStatus == SpeedProbeStatus.running || smokeStatus == SmokeStatus.running;

  Strings get s => Strings(lang);

  void _changed() {
    if (!_disposed) notifyListeners();
  }

  @override
  void dispose() {
    _disposed = true;
    chat?.dispose();
    super.dispose();
  }

  File get _settingsFile => File('${services.dataDir.path}/settings.json');

  Future<void> _saveSettings() => writeJsonAtomic(_settingsFile, {
        'lang': lang.name,
        'theme': theme.name,
        'telemetry': telemetryOptIn,
        'onboarded': _onboarded,
        // The installed model id is NOT stored here: it lives in the model pointer (active.json), written in the
        // same atomic step as the slot flip, so the two cannot disagree after a kill.
      });

  /// Reads saved settings and resumes at the right phase.
  Future<void> start() async {
    final j = await readJson(_settingsFile);
    String? legacyModel;
    if (j != null) {
      lang = AppLang.values.asNameMap()[j['lang']] ?? AppLang.el;
      theme = AppTheme.values.asNameMap()[j['theme']] ?? AppTheme.system;
      telemetryOptIn = j['telemetry'] == true;
      _onboarded = j['onboarded'] == true;
      legacyModel = j['model'] as String?; // only for installs made before the id moved into the pointer
    }
    if (!_onboarded) {
      phase = AppPhase.onboarding;
      _changed();
      return;
    }
    if (await _slots.activeFile() != null) {
      installedModelId = await _slots.activeModelId() ?? legacyModel;
      try {
        await _enterReady();
        await _sweepSlots();
        return;
      } on StartupFailure catch (e) {
        if (e.key == 'start.runtime' && await _fallBackToPreviousModel()) return;
        _fail(e.key, AppPhase.loading);
        return;
      } on Object {
        // fall through: reinstall flow
      }
    }
    await probeDevice();
  }

  /// Removes slots the pointer does not name (a kill between the flip and the old slot's deletion leaves one) and the
  /// `previous` record. Only called once the active model is loaded.
  Future<void> _sweepSlots() async {
    try {
      final removed = await _slots.sweepOrphans();
      if (removed.isNotEmpty) debugPrint('removed leftover model slots: $removed');
      await _slots.clearPrevious();
    } on Object catch (e) {
      debugPrint('slot sweep failed: $e'); // harmless: tried again at the next start
    }
  }

  /// The active model did not load. If the pointer still records a previous model whose file is on disk (it was
  /// verified when it was installed), point back at it and load that, and say so ([restoredPreviousModel]).
  Future<bool> _fallBackToPreviousModel() async {
    final prev = await _slots.previousPointer();
    final current = await _slots.readPointer();
    if (prev == null || current == null) return false;
    final failedId = installedModelId;
    try {
      await _slots.restorePointer({for (final k in ['active', 'file', 'version', 'model']) if (prev[k] != null) k: prev[k]});
      installedModelId = prev['model'] as String?;
      await _enterReady();
    } on Object {
      await _slots.restorePointer(current); // changes nothing, so the explicit failure screen shows
      installedModelId = failedId;
      return false;
    }
    restoredPreviousModel = true;
    await _sweepSlots(); // deletes the slot that did not load
    _changed();
    return true;
  }

  Future<void> setLang(AppLang l) async {
    lang = l;
    _changed();
    await _saveSettings();
  }

  Future<void> setTheme(AppTheme t) async {
    theme = t;
    _changed();
    await _saveSettings();
  }

  Future<void> setTelemetry(bool v) async {
    telemetryOptIn = v;
    _changed();
    await _saveSettings();
  }

  Future<void> acceptOnboarding() async {
    _onboarded = true;
    await _saveSettings();
    await probeDevice();
  }

  Future<void> probeDevice() async {
    phase = AppPhase.probing;
    _changed();
    try {
      device = await services.deviceProbe.readDeviceInfo();
      try {
        speed = await services.speedProbe.run();
      } on SpeedProbeUnavailable {
        speed = null; // no number is shown rather than an invented one
      }
    } on Object {
      _fail('probe.failed', AppPhase.probing);
      return;
    }
    recommendation = Recommender(services.catalog).recommend(device!);
    selectedId = recommendation!.chosen?.id;
    selectionWarnings = const [];
    selectionRefused = false;
    phase = AppPhase.recommendation;
    _changed();
  }

  /// User override. Any catalog candidate is allowed with its failures shown as
  /// warnings, never hidden (an unscored one carries the unscored warning).
  void select(String candidateId) {
    final r = recommendation;
    if (r == null) return;
    final o = r.override(candidateId);
    selectionWarnings = o.warnings;
    selectionRefused = !o.allowed;
    if (o.allowed) selectedId = candidateId;
    _changed();
  }

  Candidate? get selected {
    for (final c in services.catalog.candidates) {
      if (c.id == selectedId) return c;
    }
    return null;
  }

  // ---- download / self-test -------------------------------------------

  void _onBytes(int received) {
    downloadedBytes = received;
    _changed();
  }

  Future<void> startDownload() async {
    final c = selected;
    if (c == null) return;
    _client.reset();
    downloadedBytes = 0;
    await _manager.discardStash();
    await _runInstall(c);
  }

  Future<void> resumeDownload() async {
    final c = selected;
    if (c == null || phase != AppPhase.paused) return;
    _client.clearInterrupt();
    await _runInstall(c);
  }

  void pauseDownload() {
    if (phase == AppPhase.downloading) _client.requestPause();
  }

  Future<void> cancelDownload() async {
    if (phase == AppPhase.downloading) {
      _client.requestCancel();
    } else if (phase == AppPhase.paused) {
      await _manager.discardStash();
      phase = AppPhase.recommendation;
      _changed();
    }
  }

  Future<void> _runInstall(Candidate c) async {
    phase = AppPhase.downloading;
    _changed();
    try {
      final entry = await _fetchEntry(c);
      totalBytes = entry.size;
      final result = await _slots.install(_manager, entry, _selfTest, modelId: c.id);
      if (result == InstallResult.rolledBack) {
        _fail('dl.fail.selfTest', AppPhase.recommendation);
        return;
      }
      installedModelId = c.id;
      await _enterReady();
    } on DownloadInterrupted catch (e) {
      if (e.cancelled) {
        await _manager.discardStash();
        phase = AppPhase.recommendation;
      } else {
        phase = AppPhase.paused;
      }
      _changed();
    } on StartupFailure catch (e) {
      _fail(e.key, AppPhase.recommendation);
    } on DownloadException catch (e) {
      _fail('dl.fail.${e.failure.name}', AppPhase.recommendation);
    } on Object {
      _fail('dl.fail.other', AppPhase.recommendation);
    }
  }

  Future<ManifestEntry> _fetchEntry(Candidate c) async {
    final resp = await services.httpClient.get(services.manifestUrl).timeout(const Duration(seconds: 30));
    if (resp.statusCode != 200) throw DownloadException(DownloadFailure.badManifest, 'http ${resp.statusCode}');
    final m = Manifest.parseSigned(resp.body, services.verifier);
    return m.entry(entryNameFor(c));
  }

  /// Loads the freshly installed model and answers a fixed prompt. During a model change from Settings the phase
  /// stays [AppPhase.ready] (the chat screen remains underneath); [modelChangeStatus] carries the progress instead.
  Future<bool> _selfTest(File installed) async {
    if (modelChangeStatus == ModelChangeStatus.idle || modelChangeStatus == ModelChangeStatus.failed) {
      phase = AppPhase.selfTest;
    } else {
      modelChangeStatus = ModelChangeStatus.selfTest;
    }
    _changed();
    final rt = services.runtime;
    await rt.unload();
    await rt.load(installed.path);
    var out = '';
    await for (final t in rt.generate(const GenerationRequest(prompt: 'Καλημέρα', maxTokens: 8))) {
      out += t;
    }
    await rt.unload();
    return out.trim().isNotEmpty;
  }

  Future<void> _enterReady() async {
    final file = await _slots.activeFile();
    if (file == null) throw StateError('no active model');
    final rt = services.runtime;
    await rt.unload();
    try {
      await rt.load(file.path);
    } on RuntimeFailure catch (e) {
      throw StartupFailure('start.runtime', e.message);
    }
    final bundle = await services.loadBundle(services.dataDir);
    chat?.dispose();
    final template = ChatTemplates.forModelId(installedModelId);
    chatTemplateFallback = template == null;
    if (chatTemplateFallback) debugPrint('no chat template for model "$installedModelId", using ${ChatTemplates.fallback}');
    chat = ChatController(
      chatTemplate: template ?? ChatTemplates.fallback,
      runtime: rt,
      bundle: bundle,
      embedder: services.embedder,
      queryTransform: services.queryTransform ?? greeklishQueryTransform(Vocabulary.fromTexts([for (final c in bundle.chunks) c.text])),
    );
    installedModelBytes = await file.length();
    indexChunkCount = bundle.chunks.length;
    final fp = bundle.manifest.corpusFingerprint;
    gate = chat!.gate;
    gateFallback = chat!.gateFallback;
    indexVersion = 'v${bundle.manifest.bundleVersion}-${fp.substring(0, fp.length < 8 ? fp.length : 8)}';
    phase = AppPhase.ready;
    _changed();
  }

  void _fail(String key, AppPhase retryPhase) {
    failureKey = key;
    _retryPhase = retryPhase;
    phase = AppPhase.failed;
    _changed();
  }

  /// Leaves [AppPhase.failed]: probes again or returns to the recommendation.
  Future<void> dismissFailure() async {
    if (_retryPhase == AppPhase.loading) {
      await start();
    } else if (_retryPhase == AppPhase.probing) {
      await probeDevice();
    } else {
      phase = AppPhase.recommendation;
      _changed();
    }
  }

  // ---- model manager -----------------------------------------------------

  bool get modelChangeBusy =>
      modelChangeStatus == ModelChangeStatus.preparing ||
      modelChangeStatus == ModelChangeStatus.downloading ||
      modelChangeStatus == ModelChangeStatus.selfTest;

  // Model list/change: app_controller_model_change.dart. Speed probe: app_controller_speed_probe.dart.
  // Smoke test: app_controller_smoke.dart. Result-file records and writer: app_controller_records.dart.

  /// Deletes model, index, stash and settings, then returns to onboarding.
  Future<void> deleteAllData() async {
    if (heavyBusy) return; // the runtime and the chat are in use
    await services.runtime.cancel();
    await services.runtime.unload();
    chat?.dispose();
    chat = null;
    final dir = services.dataDir;
    if (await dir.exists()) {
      await for (final e in dir.list()) {
        await deleteIfExists(e);
      }
    }
    installedModelId = null;
    installedModelBytes = null;
    modelChangeStatus = ModelChangeStatus.idle;
    modelOptions = const [];
    speedProbeStatus = SpeedProbeStatus.idle;
    smokeStatus = SmokeStatus.idle;
    smokeRecord = null;
    smokeFilePath = null;
    smokeProblemKey = null;
    probeResult = null;
    probeFilePath = null;
    probeRecord = null;
    indexVersion = null;
    gate = null;
    gateFallback = null;
    telemetryOptIn = false;
    theme = AppTheme.system;
    _onboarded = false;
    recommendation = null;
    selectedId = null;
    phase = AppPhase.onboarding;
    _changed();
  }
}
