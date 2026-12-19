// Settings "Run smoke test" action. All FAKE (demo composition, fake runtime, fake connectivity).
import 'dart:async';
import 'dart:io';

import 'package:edge_llm_app/app/app_controller.dart';
import 'package:edge_llm_app/app/demo.dart';
import 'package:edge_llm_app/app/smoke.dart';
import 'package:edge_llm_app/download/interfaces.dart';
import 'package:edge_llm_app/licences/licence_notices.dart';
import 'package:edge_llm_app/runtime/llm_runtime.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

import 'ui_helpers.dart';

class _GateRuntime implements LlmRuntime {
  RuntimeState _state = RuntimeState.unloaded;
  Completer<void>? gate;
  @override
  RuntimeState get state => _state;
  @override
  int get peakMemoryBytes => 0;
  @override
  Future<void> load(String modelPath, {int contextTokens = 4096}) async => _state = RuntimeState.loaded;
  bool generating = false;
  bool _cancelled = false;
  @override
  Stream<String> generate(GenerationRequest request) async* {
    generating = true;
    await gate?.future;
    generating = false;
    if (_cancelled) {
      _cancelled = false;
      return;
    }
    yield 'Δοκιμαστική απάντηση.';
  }

  @override
  Future<void> cancel() async {
    if (generating && gate != null && !gate!.isCompleted) {
      _cancelled = true;
      gate!.complete();
    }
  }
  @override
  Future<void> unload() async => _state = RuntimeState.unloaded;
}

const _questions = '''
{"questions": [
  {"id": "q1", "variant": "el", "text": "Ποιος ο δάκος της ελιάς;", "expected_kind": "answerable", "gold_id": "demo-doc-1", "keywords": ["δοκιμαστικ"], "source_overlap": "test"},
  {"id": "q2", "variant": "en", "text": "How do I change a bicycle tyre?", "expected_kind": "not_found", "source_overlap": "test"}
]}
''';

void main() {
  late Directory dir;
  late Directory external;
  setUp(() {
    dir = Directory.systemTemp.createTempSync('edge_llm_ui_smoke_');
    external = Directory.systemTemp.createTempSync('edge_llm_ui_smoke_ext_');
  });
  tearDown(() {
    for (final d in [dir, external]) {
      try {
        d.deleteSync(recursive: true);
      } on FileSystemException {
        // ignore
      }
    }
  });

  Future<(AppController, _GateRuntime, FakeConnectivity)> settings(WidgetTester t, {bool loader = true}) async {
    final rt = _GateRuntime();
    final conn = FakeConnectivity();
    final c = await bootTo(
      t,
      demoServices(
        dir,
        runtime: rt,
        connectivity: conn,
        loadLicences: () async => LicenceNotices.parse(sampleLicences),
        externalDir: () async => external,
        loadSmokeQuestions: loader ? () async => _questions : null,
      ),
      target: AppPhase.ready,
    );
    conn.type = NetworkType.none;
    await t.tap(find.byKey(const Key('open-settings')));
    await t.pumpAndSettle();
    return (c, rt, conn);
  }

  testWidgets('the action runs the smoke test and shows summary, offline status, honest label and file path', (t) async {
    final (c, _, _) = await settings(t);
    expect(find.byKey(const Key('smoke-hint')), findsOneWidget);
    await t.ensureVisible(find.byKey(const Key('settings-smoke-run')));
    await t.tap(find.byKey(const Key('settings-smoke-run')));
    await waitFor(t, () => c.smokeStatus == SmokeStatus.done, what: 'smoke done');
    await t.pumpAndSettle();
    await t.ensureVisible(find.byKey(const Key('smoke-summary')));
    expect(find.byKey(const Key('smoke-summary')), findsOneWidget);
    expect(find.textContaining('Απάντησε 1/1'), findsOneWidget);
    expect(t.widget<Text>(find.byKey(const Key('smoke-offline'))).data, contains(offlineProvenLabel));
    expect(find.textContaining('ΕΦΕΥΡΕΜΕΝΟ'), findsOneWidget);
    expect(find.byKey(const Key('smoke-file')), findsOneWidget);
    expect(File(c.smokeFilePath!).existsSync(), isTrue);
  });

  testWidgets('while it runs: no way back, other actions and the composer disabled; afterwards all enabled', (t) async {
    final (c, rt, _) = await settings(t);
    rt.gate = Completer<void>();
    await t.ensureVisible(find.byKey(const Key('settings-smoke-run')));
    await t.tap(find.byKey(const Key('settings-smoke-run')));
    await waitFor(t, () => c.smokeStatus == SmokeStatus.running, what: 'smoke running');
    await t.pump();
    expect(find.byKey(const Key('smoke-running')), findsOneWidget);
    expect(t.widget<OutlinedButton>(find.byKey(const Key('settings-smoke-run'))).onPressed, isNull);
    expect(t.widget<OutlinedButton>(find.byKey(const Key('settings-speed-run'))).onPressed, isNull);
    expect(t.widget<OutlinedButton>(find.byKey(const Key('settings-change-model'))).onPressed, isNull);
    expect(t.widget<OutlinedButton>(find.byKey(const Key('settings-delete'))).onPressed, isNull);
    expect(find.byKey(const Key('smoke-cancel')), findsOneWidget);
    expect(t.widget<TextField>(find.byKey(const Key('chat-input'), skipOffstage: false)).enabled, isFalse);
    await Navigator.of(t.element(find.byKey(const Key('settings-model')))).maybePop();
    await t.pumpAndSettle();
    expect(find.byKey(const Key('settings-model')), findsOneWidget, reason: 'back is blocked while the smoke test runs');

    rt.gate!.complete();
    await waitFor(t, () => c.smokeStatus == SmokeStatus.done, what: 'smoke done');
    await t.pumpAndSettle();
    expect(t.widget<OutlinedButton>(find.byKey(const Key('settings-smoke-run'))).onPressed, isNotNull);
    expect(t.widget<TextField>(find.byKey(const Key('chat-input'), skipOffstage: false)).enabled, isTrue);
  });

  testWidgets('without a question list the message is visible and no result is shown', (t) async {
    final (c, _, _) = await settings(t, loader: false);
    await t.ensureVisible(find.byKey(const Key('settings-smoke-run')));
    await t.tap(find.byKey(const Key('settings-smoke-run')));
    await waitFor(t, () => c.smokeStatus == SmokeStatus.unavailable, what: 'unavailable');
    await t.pumpAndSettle();
    expect(find.byKey(const Key('smoke-problem')), findsOneWidget);
    expect(find.byKey(const Key('smoke-summary')), findsNothing);
  });

  testWidgets('Cancel ends the run with a partial result and a visible message', (t) async {
    final (c, rt, _) = await settings(t);
    rt.gate = Completer<void>();
    await t.ensureVisible(find.byKey(const Key('settings-smoke-run')));
    await t.tap(find.byKey(const Key('settings-smoke-run')));
    await waitFor(t, () => rt.generating, what: 'generation held');
    await t.pump();
    await t.ensureVisible(find.byKey(const Key('smoke-cancel')));
    await t.tap(find.byKey(const Key('smoke-cancel')));
    await waitFor(t, () => c.smokeStatus == SmokeStatus.done, what: 'smoke ended');
    await t.pumpAndSettle();
    expect(c.smokeRecord!['run_status'], 'cancelled/partial');
    expect(find.byKey(const Key('smoke-cancel')), findsNothing);
    expect(find.textContaining('cancelled/partial'), findsOneWidget);
  });
}
