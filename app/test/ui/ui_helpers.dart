// Shared helpers for widget tests. Controller steps that touch the file system
// or timers run inside tester.runAsync (real async); the widget tree is then
// pumped. Everything is FAKE (see lib/app/demo.dart).
import 'dart:io';

import 'package:edge_llm_app/app/app_controller.dart';
import 'package:edge_llm_app/app/demo.dart';
import 'package:edge_llm_app/app/services.dart';
import 'package:edge_llm_app/device/device_info.dart';
import 'package:edge_llm_app/licences/licence_notices.dart';
import 'package:edge_llm_app/runtime/llm_runtime.dart';
import 'dart:async';
import 'package:edge_llm_app/ui/app_root.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

const sampleLicences = '''
{"rows": [
 {"id":"a","name":"Model A","kind":"llm","licence_id":"Apache-2.0 (reported)","obligations":[],"status":"unverified","decision":"candidate"},
 {"id":"b","name":"Model B","kind":"llm","licence_id":"Llama 3.2 Community","obligations":["Built with Llama"],"status":"verified","verified_on":"2026-11-01","decision":"candidate"}
]}
''';

AppServices servicesFor(
  Directory dir, {
  double ram = 8,
  FakeModelServer? server,
  LlmRuntime? runtime,
  bool demo = true,
}) {
  final base = demoServices(
    dir,
    device: DeviceInfo(ramGb: ram, freeStorageGb: 50, soc: 'fake', osVersion: 'fake'),
    server: server,
    runtime: runtime,
    loadLicences: () async => LicenceNotices.parse(sampleLicences),
  );
  if (demo) return base;
  return AppServices(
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
  );
}

/// Waits for [cond]. Alternates real async (file IO) with fake-zone pumping
/// (timers and microtasks started by taps), so both kinds of work progress.
Future<void> waitFor(WidgetTester t, bool Function() cond, {String what = 'condition'}) async {
  final end = DateTime.now().add(const Duration(seconds: 15));
  while (!cond()) {
    if (DateTime.now().isAfter(end)) fail('timed out waiting for $what');
    await t.runAsync(() => Future<void>.delayed(const Duration(milliseconds: 5)));
    await t.pump(const Duration(milliseconds: 20));
  }
  await t.pump();
}

Future<void> runReal(WidgetTester t, Future<void> Function() f) async {
  await t.runAsync(f);
  await t.pump();
}

void phoneSize(WidgetTester t) {
  t.view.physicalSize = const Size(420, 1800);
  t.view.devicePixelRatio = 1.0;
  addTearDown(t.view.reset);
}

Future<void> show(WidgetTester t, AppController c) async {
  phoneSize(t);
  await t.pumpWidget(AppRoot(controller: c));
  await t.pump();
}

/// Drives a controller to [target] without UI, then shows it.
Future<AppController> bootTo(
  WidgetTester t,
  AppServices services, {
  AppPhase target = AppPhase.onboarding,
}) async {
  final c = AppController(services);
  await t.runAsync(() async {
    await c.start();
    if (target.index >= AppPhase.recommendation.index) await c.acceptOnboarding();
    if (target == AppPhase.ready) await c.startDownload();
  });
  expect(c.phase, target);
  await show(t, c);
  return c;
}

/// Runtime whose tokens are emitted by the test, so streaming is deterministic.
/// Until [gated] is set it behaves like a one-token fake (used by the self-test).
class GatedRuntime implements LlmRuntime {
  bool gated = false;
  RuntimeState _state = RuntimeState.unloaded;
  StreamController<String>? _out;

  void emit(String token) => _out!.add(token);
  void finish() => _out!.close();

  @override
  RuntimeState get state => _state;
  @override
  int get peakMemoryBytes => 0;
  @override
  Future<void> load(String modelPath, {int contextTokens = 4096}) async => _state = RuntimeState.loaded;
  @override
  Future<void> unload() async => _state = RuntimeState.unloaded;
  @override
  Future<void> cancel() async {
    await _out?.close();
  }

  @override
  Stream<String> generate(GenerationRequest request) {
    if (_state == RuntimeState.unloaded) throw RuntimeFailure('not loaded');
    if (!gated) return Stream.value('ok');
    _out = StreamController<String>();
    return _out!.stream;
  }
}
