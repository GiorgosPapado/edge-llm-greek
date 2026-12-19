// Model manager and Settings speed probe, on FAKES (fake runtime, server, probes). Nothing here measures a real model
// or touches a phone; the speed numbers in these tests are the fake probe's constants.
import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:edge_llm_app/app/app_controller.dart';
import 'package:edge_llm_app/app/demo.dart';
import 'package:edge_llm_app/app/services.dart';
import 'package:edge_llm_app/app/strings.dart';
import 'package:edge_llm_app/device/device_info.dart';
import 'package:edge_llm_app/download/interfaces.dart';
import 'package:edge_llm_app/download/model_slots.dart';
import 'package:edge_llm_app/rag/bundle.dart';
import 'package:edge_llm_app/prompt/prompt_builder.dart';
import 'package:edge_llm_app/runtime/llm_runtime.dart';
import 'package:flutter_test/flutter_test.dart';

/// Runtime with switches: empty output (self-test fails), or a load that fails the second time a path is loaded
/// after [armLoadFailure] (self-test loads the new file once, the real load is the second).
class SwitchRuntime implements LlmRuntime {
  bool emptyOutput = false;
  bool _arm = false;
  RuntimeState _state = RuntimeState.unloaded;
  final loads = <String>[];

  void armLoadFailure() {
    _arm = true;
    _count.clear();
  }

  @override
  RuntimeState get state => _state;
  @override
  int get peakMemoryBytes => 0;
  @override
  Future<void> load(String modelPath, {int contextTokens = 4096}) async {
    if (_state != RuntimeState.unloaded) throw RuntimeFailure('already loaded');
    if (failPaths.any(modelPath.contains)) throw RuntimeFailure('cannot load $modelPath');
    if (_arm) {
      final n = _count[modelPath] = (_count[modelPath] ?? 0) + 1;
      if (n == 2 && !oldPaths.contains(modelPath)) throw RuntimeFailure('cannot load $modelPath');
    }
    loads.add(modelPath);
    _state = RuntimeState.loaded;
  }

  final Set<String> oldPaths = {};
  final Map<String, int> _count = {};

  @override
  Stream<String> generate(GenerationRequest request) {
    if (_state == RuntimeState.unloaded) throw RuntimeFailure('not loaded');
    return emptyOutput ? const Stream.empty() : Stream.fromIterable(const ['ok', ' ', 'kalimera']);
  }

  /// One-shot failure switches for cancel() and unload() (the latter fails AFTER the model is gone).
  bool throwOnCancel = false;
  bool throwAfterUnload = false;

  /// Loading a path that contains one of these fails (a model that cannot load).
  final Set<String> failPaths = {};

  @override
  Future<void> cancel() async {
    if (throwOnCancel) {
      throwOnCancel = false;
      throw RuntimeFailure('cancel exploded');
    }
  }

  @override
  Future<void> unload() async {
    _state = RuntimeState.unloaded;
    if (throwAfterUnload) {
      throwAfterUnload = false;
      throw RuntimeFailure('unload exploded');
    }
  }
}

/// Probe that waits for [gate] (when set) so a test can hold the probe "running".
class GatedProbe implements SpeedProbe {
  Completer<void>? gate;
  @override
  Future<SpeedProbeResult> run({Duration timeout = const Duration(seconds: 10)}) async {
    await gate?.future;
    return const SpeedProbeResult(decodeTps: 12, loadSeconds: 1.5);
  }
}

/// Slot store whose old-slot delete fails (a locked file, a full disk).
class ThrowingDeleteSlots extends ModelSlots {
  ThrowingDeleteSlots(super.root);
  bool failDelete = true;
  @override
  Future<void> deleteSlot(String slot) async {
    if (failDelete) throw const FileSystemException('cannot delete');
    await super.deleteSlot(slot);
  }
}

AppServices withLoadBundle(AppServices b, Future<Bundle> Function(Directory) loadBundle) => AppServices(
      dataDir: b.dataDir,
      deviceProbe: b.deviceProbe,
      speedProbe: b.speedProbe,
      catalog: b.catalog,
      runtime: b.runtime,
      verifier: b.verifier,
      httpClient: b.httpClient,
      manifestUrl: b.manifestUrl,
      connectivity: b.connectivity,
      freeSpace: b.freeSpace,
      loadBundle: loadBundle,
      embedder: b.embedder,
      loadLicences: b.loadLicences,
      fakes: b.fakes,
      externalDir: b.externalDir,
      thermalSample: b.thermalSample,
      loadSmokeQuestions: b.loadSmokeQuestions,
    );

/// Serves the same signed manifest but with commit-pinned `/resolve/<sha>/` URLs, like the real one.
class ResolveUrlServer extends FakeModelServer {
  ResolveUrlServer(super.catalog);
  static const sha = '0123456789abcdef0123456789abcdef01234567';
  @override
  String get manifestEnvelope {
    final env = jsonDecode(super.manifestEnvelope) as Map<String, dynamic>;
    final payload = (env['payload'] as String).replaceAll('demo.invalid/models/', 'demo.invalid/org/repo/resolve/$sha/');
    final sig = FakeVerifier.signatureFor(Uint8List.fromList(utf8.encode(payload)));
    return jsonEncode({'payload': payload, 'signature': base64.encode(sig)});
  }
}

/// Succeeds (like the first-run probe) until [error] is set.
class ThrowingProbe implements SpeedProbe {
  Object? error;
  @override
  Future<SpeedProbeResult> run({Duration timeout = const Duration(seconds: 10)}) async =>
      error != null ? throw error! : const SpeedProbeResult(decodeTps: 12, loadSeconds: 1.5);
}

void main() {
  late Directory dir;
  late Directory external;
  setUp(() {
    dir = Directory.systemTemp.createTempSync('edge_llm_mm_');
    external = Directory.systemTemp.createTempSync('edge_llm_ext_');
  });
  tearDown(() {
    dir.deleteSync(recursive: true);
    external.deleteSync(recursive: true);
  });

  DeviceInfo dev(double ram) =>
      DeviceInfo(ramGb: ram, freeStorageGb: 50, soc: 'fake-soc', osVersion: 'fake-os', model: 'Fake Phone 1');

  Future<(AppController, FakeConnectivity, FakeFreeSpace)> ready({
    String? catalogJson,
    LlmRuntime? runtime,
    FakeModelServer? server,
    SpeedProbe? speedProbe,
    double ram = 8,
    ModelSlots? slots,
    Future<Bundle> Function(Directory)? loadBundle,
  }) async {
    final conn = FakeConnectivity();
    final space = FakeFreeSpace();
    var services = demoServices(
      dir,
      device: dev(ram),
      runtime: runtime,
      catalogJson: catalogJson,
      server: server,
      connectivity: conn,
      freeSpace: space,
      speedProbe: speedProbe,
      externalDir: () async => external,
      thermalSample: () async => {'thermal_status': 0, 'battery_temp_c': 30.5, 'battery_percent': 80.0},
    );
    if (loadBundle != null) services = withLoadBundle(services, loadBundle);
    final c = AppController(services, slots: slots);
    await c.start();
    await c.acceptOnboarding();
    await c.startDownload();
    expect(c.phase, AppPhase.ready);
    return (c, conn, space);
  }

  String other(AppController c, {String? not}) =>
      c.services.catalog.candidates.map((x) => x.id).firstWhere((id) => id != c.installedModelId && id != not);

  List<String> slotDirs() => Directory('${dir.path}/models')
      .listSync()
      .whereType<Directory>()
      .map((d) => d.uri.pathSegments.where((s) => s.isNotEmpty).last)
      .toList();

  group('model manager', () {
    test('lists every catalog candidate with size, predicted fit, recommended and installed flags', () async {
      final (c, _, _) = await ready();
      await c.loadModelOptions();
      expect(c.modelOptions.length, c.services.catalog.candidates.length);
      expect(c.modelOptions.where((o) => o.installed).map((o) => o.candidate.id), [c.installedModelId]);
      expect(c.modelOptions.where((o) => o.recommended), hasLength(1));
      final huge = c.modelOptions.firstWhere((o) => o.candidate.id == 'huge-7b-Q4');
      expect(huge.fits, isFalse);
      expect(huge.warnings, isNotEmpty); // shown, not hidden
      expect(huge.candidate.downloadGb, 4.2);
      expect(c.modelOptions.firstWhere((o) => o.candidate.id == 'unscored-1p5b-Q4').unscored, isTrue);
    });

    test('a device below every tier still lists the candidates, fit unknown with the reason', () async {
      final (c, _, _) = await ready();
      final low = AppController(demoServices(dir, device: dev(1)));
      await low.loadModelOptions();
      expect(low.modelOptions, isNotEmpty);
      expect(low.modelOptions.every((o) => !o.fitKnown && o.warnings.single.contains('not feasible')), isTrue);
      expect(c.phase, AppPhase.ready);
    });

    test('success: new model active, old deleted, index and settings kept, chat works on the new model', () async {
      final (c, _, _) = await ready();
      await c.setLang(AppLang.en);
      final oldId = c.installedModelId!;
      final oldSlot = (await Directory('${dir.path}/models').list().toList()).length; // active.json + one slot
      expect(oldSlot, 2);
      final index = c.indexVersion;
      final target = other(c);
      await c.changeModel(target);
      expect(c.modelChangeStatus, ModelChangeStatus.done);
      expect(c.installedModelId, target);
      expect(c.installedModelId, isNot(oldId));
      expect(slotDirs(), hasLength(1)); // only the new model remains
      expect(c.indexVersion, index);
      expect(c.phase, AppPhase.ready);
      await c.chat!.ask('Ποιος ο δάκος της ελιάς;');
      expect(c.chat!.messages.last.text, isNotEmpty);

      final again = AppController(demoServices(dir, device: dev(8)));
      await again.start();
      expect(again.installedModelId, target);
      expect(again.lang, AppLang.en);
    });

    test('chat template follows the installed model id, also after Change model; unknown id falls back and is surfaced', () async {
      // Demo catalog with real catalog model names (still synthetic numbers) so the id -> template mapping is exercised.
      final json = demoCatalogJson
          .replaceAll('tiny-el', 'Qwen3-1.7B')
          .replaceAll('mid-ellinika', 'gemma-4-E2B-it')
          .replaceAll('big-3b', 'Llama-Krikri-8B-Instruct');
      final (c, _, _) = await ready(catalogJson: json);
      Future<void> switchTo(String id, String template, {required bool fallback}) async {
        if (c.installedModelId != id) await c.changeModel(id);
        expect(c.installedModelId, id);
        expect(c.chat!.chatTemplate, template, reason: id);
        expect(c.chatTemplateFallback, fallback, reason: id);
      }

      final first = c.installedModelId!;
      expect(c.chat!.chatTemplate, ChatTemplates.forModelId(first) ?? ChatTemplates.fallback);
      await switchTo('Qwen3-1.7B-Q4', ChatTemplates.qwen3, fallback: false);
      await switchTo('gemma-4-E2B-it-Q4', ChatTemplates.gemma4, fallback: false);
      await switchTo('Llama-Krikri-8B-Instruct-Q4', ChatTemplates.llama3, fallback: false);
      await switchTo('unscored-1p5b-Q4', ChatTemplates.qwen3, fallback: true); // unknown id: safe default, flagged
      await switchTo('gemma-4-E2B-it-Q4', ChatTemplates.gemma4, fallback: false);
    });

    test('a candidate without a quality score can be chosen (warning shown, not a dead end)', () async {
      final (c, _, _) = await ready();
      await c.loadModelOptions();
      final o = c.modelOptions.firstWhere((o) => o.candidate.id == 'unscored-1p5b-Q4');
      expect(o.warnings.join(' '), contains('no quality score'));
      await c.changeModel(o.candidate.id);
      expect(c.modelChangeStatus, ModelChangeStatus.done);
      expect(c.installedModelId, 'unscored-1p5b-Q4');
    });

    test('self-test failure: old model stays active and loaded, nothing deleted, retry possible', () async {
      final rt = SwitchRuntime();
      final (c, _, _) = await ready(runtime: rt);
      final oldId = c.installedModelId!;
      final target = other(c);
      rt.emptyOutput = true;
      await c.changeModel(target);
      expect(c.modelChangeStatus, ModelChangeStatus.failed);
      expect(c.modelChangeFailureKey, 'dl.fail.selfTest');
      expect(c.installedModelId, oldId);
      expect(c.phase, AppPhase.ready);
      expect(rt.state, RuntimeState.loaded); // old model reloaded
      expect(slotDirs(), hasLength(1));
      expect(Strings.englishKeys, contains(c.modelChangeFailureKey));

      rt.emptyOutput = false;
      await c.retryModelChange();
      expect(c.modelChangeStatus, ModelChangeStatus.done);
      expect(c.installedModelId, target);
    });

    test('new model passes the self-test but fails to load: pointer restored to the old model', () async {
      final rt = SwitchRuntime();
      final (c, _, _) = await ready(runtime: rt);
      final oldId = c.installedModelId!;
      final oldFile = rt.loads.last;
      rt.oldPaths.add(oldFile);
      rt.armLoadFailure();
      await c.changeModel(other(c));
      expect(c.modelChangeStatus, ModelChangeStatus.failed);
      expect(c.modelChangeFailureKey, 'model.change.loadFailed');
      expect(c.installedModelId, oldId);
      expect(rt.state, RuntimeState.loaded);
      expect(rt.loads.last, oldFile); // reloaded the old file
      expect(slotDirs(), hasLength(1));
      // a restart still finds the old model
      final again = AppController(demoServices(dir, device: dev(8)));
      await again.start();
      expect(again.phase, AppPhase.ready);
      expect(again.installedModelId, oldId);
      c.dismissModelChange();
      expect(c.modelChangeStatus, ModelChangeStatus.idle);
    });

    test('mobile network and low space are refused before anything is touched', () async {
      final (c, conn, space) = await ready();
      final oldId = c.installedModelId!;
      conn.type = NetworkType.mobile;
      await c.changeModel(other(c));
      expect(c.modelChangeFailureKey, 'dl.fail.wifiRequired');
      expect(c.installedModelId, oldId);
      c.dismissModelChange();

      conn.type = NetworkType.wifi;
      space.bytes = 1000;
      await c.changeModel(other(c));
      expect(c.modelChangeFailureKey, 'dl.fail.lowSpace');
      expect(c.installedModelId, oldId);
      expect(slotDirs(), hasLength(1));
    });

    test('cancel during the download keeps the old model and clears the partial file', () async {
      final catalog = demoServices(dir).catalog;
      final server = FakeModelServer(catalog, modelBytes: 60000, chunkBytes: 3000, chunkDelay: const Duration(milliseconds: 15));
      final (c, _, _) = await ready(server: server);
      final oldId = c.installedModelId!;
      final run = c.changeModel(other(c));
      final end = DateTime.now().add(const Duration(seconds: 10));
      while (c.downloadedBytes == 0) {
        if (DateTime.now().isAfter(end)) fail('no progress');
        await Future<void>.delayed(const Duration(milliseconds: 5));
      }
      c.cancelModelChange();
      await run;
      expect(c.modelChangeStatus, ModelChangeStatus.idle);
      expect(c.installedModelId, oldId);
      expect(Directory('${dir.path}/stash').existsSync(), isFalse);
      expect(slotDirs(), hasLength(1));
      expect(c.services.runtime.state, RuntimeState.loaded);
    });

    test('the installed model is shown with its file size', () async {
      final (c, _, _) = await ready();
      expect(c.installedModelBytes, 40000); // fake server model size
    });
  });

  group('speed probe', () {
    test('runs on the installed model, shows the result and writes the metadata file', () async {
      final (c, _, _) = await ready();
      await c.runSpeedProbe();
      expect(c.speedProbeStatus, SpeedProbeStatus.done);
      expect(c.probeResult!.decodeTps, 12);
      expect(c.services.runtime.state, RuntimeState.loaded); // chat runtime restored
      final f = File(c.probeFilePath!);
      expect(f.parent.path, external.path);
      final j = jsonDecode(f.readAsStringSync()) as Map<String, dynamic>;
      // demo composition: every part is fake, so the file must say so and never claim a phone measurement
      expect(j['label'], speedProbeLabelStub);
      expect(j['app_version'], appVersion);
      expect(j['device']['model'], 'Fake Phone 1');
      expect(j['device']['ram_gb'], 8);
      expect(j['device']['soc'], 'fake-soc');
      expect(j['model']['id'], c.installedModelId);
      expect(j['model']['sha256'], hasLength(64));
      expect(j['model']['size_bytes'], 40000);
      expect(j['warmup_runs'], 0);
      expect(j['repeat_runs'], 1);
      expect(j['timestamp_utc'], isNotEmpty);
      expect(j['thermal_before']['battery_percent'], 80.0);
      expect(j['caveats'].join(' '), contains('charging'));
      expect(j['result']['decode_tps'], 12);
      for (final k in ['threads', 'ctx']) {
        expect(j['runtime'], contains(k));
      }
    });

    test('a real-device composition labels the file as the single short phone run', () async {
      final base = demoServices(dir, device: dev(8), externalDir: () async => external);
      final real = AppServices(
        dataDir: base.dataDir,
        deviceProbe: base.deviceProbe,
        speedProbe: base.speedProbe,
        catalog: base.catalog,
        runtime: base.runtime,
        verifier: base.verifier,
        httpClient: base.httpClient,
        manifestUrl: base.manifestUrl,
        connectivity: base.connectivity,
        freeSpace: base.freeSpace,
        loadBundle: base.loadBundle,
        embedder: base.embedder,
        loadLicences: base.loadLicences,
        externalDir: () async => external,
        runtimeMeta: const {'runtime': 'x', 'threads': 4, 'ctx': 4096},
        measuresOnDevice: true,
      );
      final c = AppController(real);
      await c.start();
      await c.acceptOnboarding();
      await c.startDownload();
      await c.runSpeedProbe();
      final j = jsonDecode(File(c.probeFilePath!).readAsStringSync()) as Map<String, dynamic>;
      expect(j['label'], speedProbeLabelPhone);
      expect(j['label'], 'phone measurement: single short run, unverified device specs, not a sustained result');
      expect(j['runtime']['threads'], 4);
      expect(j['runtime']['ctx'], 4096);
      expect(j['thermal_note'], isNotNull); // no thermal source in this composition: said, not invented
    });

    test('unavailable probe: visible message, no number, no file', () async {
      final probe = ThrowingProbe();
      final (c, _, _) = await ready(speedProbe: probe);
      probe.error = SpeedProbeUnavailable('no model');
      await c.runSpeedProbe();
      expect(c.speedProbeStatus, SpeedProbeStatus.unavailable);
      expect(c.probeResult, isNull);
      expect(c.probeProblemKey, 'speed.unavailable');
      expect(c.probeFilePath, isNull);
      expect(external.listSync(), isEmpty);
      expect(c.services.runtime.state, RuntimeState.loaded);
    });

    test('failing probe: visible message, no number, runtime restored', () async {
      final probe = ThrowingProbe();
      final (c, _, _) = await ready(speedProbe: probe);
      probe.error = RuntimeFailure('boom');
      await c.runSpeedProbe();
      expect(c.speedProbeStatus, SpeedProbeStatus.failed);
      expect(c.probeResult, isNull);
      expect(c.probeProblemKey, 'speed.failed');
      expect(external.listSync(), isEmpty);
      expect(c.services.runtime.state, RuntimeState.loaded);
    });

    test('no external dir: the result is shown and the missing file is said', () async {
      final c = AppController(demoServices(dir, device: dev(8)));
      await c.start();
      await c.acceptOnboarding();
      await c.startDownload();
      await c.runSpeedProbe();
      expect(c.speedProbeStatus, SpeedProbeStatus.done);
      expect(c.probeResult, isNotNull);
      expect(c.probeFilePath, isNull);
      expect(c.probeProblemKey, 'speed.fileNotWritten');
    });

    test('without an installed model the probe is unavailable', () async {
      final c = AppController(demoServices(dir, device: dev(8)));
      await c.start();
      await c.runSpeedProbe();
      expect(c.speedProbeStatus, SpeedProbeStatus.unavailable);
      expect(c.probeResult, isNull);
    });
  });

  Map<String, dynamic> pointer() => jsonDecode(File('${dir.path}/models/active.json').readAsStringSync()) as Map<String, dynamic>;

  group('crash windows of the model change', () {
    test('the model id is written into the same atomic pointer as the slot flip', () async {
      final (c, _, _) = await ready();
      expect(pointer()['model'], c.installedModelId);
      final target = other(c);
      await c.changeModel(target);
      expect(pointer()['model'], target);
      expect(pointer().containsKey('previous'), isFalse); // confirmed: the previous record is dropped
      expect(File('${dir.path}/settings.json').readAsStringSync(), isNot(contains('"model"')));
    });

    test('a stale settings.json cannot disagree with the pointer after a kill (pointer is the source of truth)', () async {
      final (c, _, _) = await ready();
      final oldId = c.installedModelId!;
      final target = other(c);
      await c.changeModel(target);
      // Simulate the old order of writes: settings still names the old model.
      final f = File('${dir.path}/settings.json');
      final j = jsonDecode(f.readAsStringSync()) as Map<String, dynamic>;
      f.writeAsStringSync(jsonEncode({...j, 'model': oldId}));
      final again = AppController(demoServices(dir, device: dev(8)));
      await again.start();
      expect(again.phase, AppPhase.ready);
      expect(again.installedModelId, target);
    });

    test('startup sweeps a slot the pointer does not name (a kill before the old slot was deleted)', () async {
      final (c, _, _) = await ready();
      final active = pointer()['active'] as String;
      final leaked = active == 'A' ? 'B' : 'A';
      Directory('${dir.path}/models/slot_$leaked').createSync(recursive: true);
      File('${dir.path}/models/slot_$leaked/old.gguf').writeAsBytesSync([1, 2, 3]);
      final again = AppController(demoServices(dir, device: dev(8)));
      await again.start();
      expect(again.phase, AppPhase.ready);
      expect(slotDirs(), ['slot_$active']);
      expect(c.phase, AppPhase.ready);
    });

    Future<String> craftBrokenNewModel() async {
      // State after a kill between the flip and the confirmation: pointer names a new slot whose model cannot load,
      // and records the previous (intact) model.
      final p = pointer();
      final newSlot = (p['active'] as String) == 'A' ? 'B' : 'A';
      Directory('${dir.path}/models/slot_$newSlot').createSync(recursive: true);
      File('${dir.path}/models/slot_$newSlot/new.gguf').writeAsBytesSync([9, 9, 9]);
      File('${dir.path}/models/active.json').writeAsStringSync(jsonEncode({
        'active': newSlot,
        'file': 'new.gguf',
        'version': '2',
        'model': 'unscored-1p5b-Q4',
        'previous': p,
      }));
      return newSlot;
    }

    test('active model cannot load but the previous one is intact: falls back to it and says so', () async {
      final (c, _, _) = await ready();
      final oldId = c.installedModelId!;
      final oldSlot = pointer()['active'] as String;
      final newSlot = await craftBrokenNewModel();
      final rt = SwitchRuntime()..failPaths.add('slot_$newSlot');
      final again = AppController(demoServices(dir, device: dev(8), runtime: rt));
      await again.start();
      expect(again.phase, AppPhase.ready);
      expect(again.installedModelId, oldId);
      expect(again.restoredPreviousModel, isTrue);
      expect(rt.state, RuntimeState.loaded);
      expect(pointer()['active'], oldSlot);
      expect(slotDirs(), ['slot_$oldSlot']); // the broken slot is gone
      expect(c.phase, AppPhase.ready);
    });

    test('active model cannot load and there is no previous model: explicit failure, pointer untouched', () async {
      final (c, _, _) = await ready();
      final oldSlot = pointer()['active'] as String;
      final p = pointer()..remove('model');
      final rt = SwitchRuntime()..failPaths.add('slot_$oldSlot');
      File('${dir.path}/models/active.json').writeAsStringSync(jsonEncode(p));
      final again = AppController(demoServices(dir, device: dev(8), runtime: rt));
      await again.start();
      expect(again.phase, AppPhase.failed);
      expect(again.failureKey, 'start.runtime');
      expect(again.restoredPreviousModel, isFalse);
      expect(pointer()['active'], oldSlot);
      expect(c.phase, AppPhase.ready);
    });

    test('a failing delete of the old slot does not turn a successful change into a failure', () async {
      final slots = ThrowingDeleteSlots(Directory('${dir.path}/models'));
      final (c, _, _) = await ready(slots: slots);
      final oldSlot = pointer()['active'] as String;
      final target = other(c);
      await c.changeModel(target);
      expect(c.modelChangeStatus, ModelChangeStatus.done);
      expect(c.modelChangeFailureKey, isNull);
      expect(c.installedModelId, target);
      expect(pointer()['model'], target);
      expect(slotDirs(), hasLength(2)); // old slot leaked
      expect(slotDirs(), contains('slot_$oldSlot'));
      final again = AppController(demoServices(dir, device: dev(8)));
      await again.start();
      expect(again.installedModelId, target);
      expect(slotDirs(), ['slot_${pointer()['active']}']); // swept
    });
  });

  group('rollback when the chat rebuild fails after the new model loaded', () {
    test('runtime is unloaded and reloaded on the old model, a new chat is attached to it', () async {
      final rt = SwitchRuntime();
      var failOnce = false;
      final (c, _, _) = await ready(
        runtime: rt,
        loadBundle: (d) async {
          if (failOnce) {
            failOnce = false;
            throw StartupFailure('start.index', 'boom');
          }
          return demoBundle(d);
        },
      );
      final oldId = c.installedModelId!;
      final oldFile = rt.loads.last;
      final oldChat = c.chat;
      failOnce = true;
      await c.changeModel(other(c));
      expect(c.modelChangeStatus, ModelChangeStatus.failed);
      expect(c.modelChangeFailureKey, 'model.change.loadFailed');
      expect(c.installedModelId, oldId);
      expect(rt.state, RuntimeState.loaded);
      expect(rt.loads.last, oldFile, reason: 'the runtime must not keep holding the deleted new model');
      expect(c.chat, isNot(same(oldChat)));
      expect(c.phase, AppPhase.ready);
      expect(slotDirs(), hasLength(1));
      await c.chat!.ask('Ποιος ο δάκος της ελιάς;');
      expect(c.chat!.messages.last.text, isNotEmpty);
    });
  });

  group('model change and speed probe exclude each other', () {
    test('changeModel is refused while the probe runs; the probe then completes normally', () async {
      final probe = GatedProbe();
      final (c, _, _) = await ready(speedProbe: probe);
      final oldId = c.installedModelId!;
      probe.gate = Completer<void>();
      final run = c.runSpeedProbe();
      expect(c.speedProbeStatus, SpeedProbeStatus.running);
      await c.changeModel(other(c));
      expect(c.modelChangeStatus, ModelChangeStatus.idle);
      expect(c.modelChangeTargetId, isNull);
      expect(c.installedModelId, oldId);
      probe.gate!.complete();
      await run;
      expect(c.speedProbeStatus, SpeedProbeStatus.done);
      expect(c.services.runtime.state, RuntimeState.loaded);
    });

    test('the probe is refused while a model change runs', () async {
      final catalog = demoServices(dir).catalog;
      final server = FakeModelServer(catalog, modelBytes: 60000, chunkBytes: 3000, chunkDelay: const Duration(milliseconds: 15));
      final (c, _, _) = await ready(server: server);
      final run = c.changeModel(other(c));
      final end = DateTime.now().add(const Duration(seconds: 10));
      while (c.downloadedBytes == 0) {
        if (DateTime.now().isAfter(end)) fail('no progress');
        await Future<void>.delayed(const Duration(milliseconds: 5));
      }
      await c.runSpeedProbe();
      expect(c.speedProbeStatus, SpeedProbeStatus.idle);
      c.cancelModelChange();
      await run;
      expect(c.services.runtime.state, RuntimeState.loaded);
    });
  });

  group('speed probe failure windows', () {
    test('a throwing cancel() still ends in "failed" with the model restored', () async {
      final rt = SwitchRuntime();
      final (c, _, _) = await ready(runtime: rt);
      rt.throwOnCancel = true;
      await c.runSpeedProbe();
      expect(c.speedProbeStatus, SpeedProbeStatus.failed);
      expect(c.probeProblemKey, 'speed.failed');
      expect(c.probeResult, isNull);
      expect(rt.state, RuntimeState.loaded);
      expect(c.phase, AppPhase.ready);
      await c.chat!.ask('Ποιος ο δάκος της ελιάς;');
      expect(c.chat!.messages.last.text, isNotEmpty);
    });

    test('a throwing unload() (after the model is gone) still ends in "failed" with the model reloaded', () async {
      final rt = SwitchRuntime();
      final (c, _, _) = await ready(runtime: rt);
      rt.throwAfterUnload = true;
      await c.runSpeedProbe();
      expect(c.speedProbeStatus, SpeedProbeStatus.failed);
      expect(c.probeProblemKey, 'speed.failed');
      expect(rt.state, RuntimeState.loaded);
      expect(c.phase, AppPhase.ready);
      await c.runSpeedProbe(); // not stuck: runs again
      expect(c.speedProbeStatus, SpeedProbeStatus.done);
    });
  });

  group('speed-probe record: model identity and runtime settings', () {
    test('modelRevisionFromUrl parses only a pinned 40-hex commit', () {
      expect(modelRevisionFromUrl('https://huggingface.co/o/r/resolve/${ResolveUrlServer.sha}/m.gguf'), ResolveUrlServer.sha);
      expect(modelRevisionFromUrl('https://huggingface.co/o/r/resolve/main/m.gguf'), isNull);
      expect(modelRevisionFromUrl('https://demo.invalid/models/m.gguf'), isNull);
    });

    test('the file carries quant and the commit pinned in the manifest URL', () async {
      final catalog = demoServices(dir).catalog;
      final (c, _, _) = await ready(server: ResolveUrlServer(catalog));
      await c.runSpeedProbe();
      final j = jsonDecode(File(c.probeFilePath!).readAsStringSync()) as Map<String, dynamic>;
      expect(j['model']['quant'], 'Q4');
      expect(j['model']['model_revision'], ResolveUrlServer.sha);
    });

    test('without a pinned URL the revision is null and the file says why', () async {
      final (c, _, _) = await ready();
      await c.runSpeedProbe();
      final j = jsonDecode(File(c.probeFilePath!).readAsStringSync()) as Map<String, dynamic>;
      expect(j['model']['quant'], 'Q4');
      expect(j['model']['model_revision'], isNull);
      expect(j['model']['model_revision_note'], contains('no commit-pinned'));
    });
  });

  test('appVersion equals the pubspec version', () {
    final line = File('pubspec.yaml').readAsLinesSync().firstWhere((l) => l.startsWith('version:'));
    expect(line.split(':').last.trim(), appVersion);
  });

  test('new strings exist in Greek and English', () {
    for (final k in ['model.change.failed', 'model.change.loadFailed', 'speed.unavailable', 'speed.failed', 'speed.fileNotWritten']) {
      expect(Strings.greekKeys, contains(k));
      expect(Strings.englishKeys, contains(k));
    }
    expect(const Strings(AppLang.el).t('model.change.confirmTitle', {'name': 'Qwen3-4B-Q4_K_M'}), contains('Qwen3-4B-Q4_K_M'));
    expect(const Strings(AppLang.en).t('model.change.failed', {'why': 'x'}), contains('stays active'));
  });
}
