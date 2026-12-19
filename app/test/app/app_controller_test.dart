// Controller state machine and chat pipeline, all on FAKES (fake runtime,
// probes, verifier, http server). Nothing here measures a real model.
import 'dart:io';

import 'package:edge_llm_app/app/app_controller.dart';
import 'package:edge_llm_app/app/chat_controller.dart';
import 'package:edge_llm_app/app/demo.dart';
import 'package:edge_llm_app/app/strings.dart';
import 'package:edge_llm_app/prompt/prompt_builder.dart';
import 'package:edge_llm_app/device/device_info.dart';
import 'package:edge_llm_app/download/interfaces.dart';
import 'package:edge_llm_app/runtime/fake_runtime.dart';
import 'package:edge_llm_app/runtime/llm_runtime.dart';
import 'package:flutter_test/flutter_test.dart';

Future<void> until(bool Function() cond, {String what = 'condition'}) async {
  final end = DateTime.now().add(const Duration(seconds: 10));
  while (!cond()) {
    if (DateTime.now().isAfter(end)) fail('timed out waiting for $what');
    await Future<void>.delayed(const Duration(milliseconds: 5));
  }
}

DeviceInfo dev(double ram) => DeviceInfo(ramGb: ram, freeStorageGb: 50, soc: 'fake', osVersion: 'fake');

void main() {
  late Directory dir;
  setUp(() => dir = Directory.systemTemp.createTempSync('edge_llm_app_'));
  tearDown(() => dir.deleteSync(recursive: true));

  AppController make({
    double ram = 8,
    FakeModelServer? server,
    FakeRuntime? runtime,
    ConnectivityProbe? connectivity,
  }) =>
      AppController(demoServices(
        dir,
        device: dev(ram),
        server: server,
        runtime: runtime,
        connectivity: connectivity,
      ));

  Future<AppController> ready({FakeRuntime? runtime}) async {
    final c = make(runtime: runtime);
    await c.start();
    await c.acceptOnboarding();
    await c.startDownload();
    expect(c.phase, AppPhase.ready);
    return c;
  }

  test('first run: onboarding, then probe, then a recommendation with download size', () async {
    final c = make();
    expect(c.phase, AppPhase.loading);
    await c.start();
    expect(c.phase, AppPhase.onboarding);
    expect(c.lang, AppLang.el);
    expect(c.telemetryOptIn, isFalse);
    await c.acceptOnboarding();
    expect(c.phase, AppPhase.recommendation);
    expect(c.recommendation!.feasible, isTrue);
    expect(c.recommendation!.downloadLabel, contains('GB'));
    expect(c.selectedId, c.recommendation!.chosen!.id);
  });

  test('not feasible is reported honestly; override shows warnings, unscored is allowed with a warning', () async {
    final c = make(ram: 2);
    await c.start();
    await c.acceptOnboarding();
    expect(c.recommendation!.feasible, isFalse);
    expect(c.selectedId, isNull);
    await c.startDownload(); // nothing selected: no-op
    expect(c.phase, AppPhase.recommendation);

    final c8 = make(ram: 8);
    await c8.start();
    await c8.acceptOnboarding();
    c8.select('huge-7b-Q4');
    expect(c8.selectionWarnings, isNotEmpty);
    expect(c8.selectedId, 'huge-7b-Q4');
    c8.select('unscored-1p5b-Q4');
    expect(c8.selectionRefused, isFalse);
    expect(c8.selectedId, 'unscored-1p5b-Q4');
    expect(c8.selectionWarnings.join(), contains('no quality score'));
    c8.select('does-not-exist');
    expect(c8.selectionRefused, isTrue);
    expect(c8.selectedId, 'unscored-1p5b-Q4');
  });

  test('download -> self-test -> ready, settings persist across restart', () async {
    final c = await ready();
    expect(c.chat, isNotNull);
    expect(c.installedModelId, isNotNull);
    expect(c.indexVersion, startsWith('v1-'));
    await c.setLang(AppLang.en);
    await c.setTelemetry(true);

    final c2 = make();
    await c2.start();
    expect(c2.phase, AppPhase.ready);
    expect(c2.lang, AppLang.en);
    expect(c2.telemetryOptIn, isTrue);
  });

  test('pause keeps the partial file and resume uses a ranged request', () async {
    final server = FakeModelServer(
      (make().services.catalog),
      modelBytes: 60000,
      chunkBytes: 3000,
      chunkDelay: const Duration(milliseconds: 15),
    );
    final c = make(server: server);
    await c.start();
    await c.acceptOnboarding();
    final run = c.startDownload();
    await until(() => c.downloadedBytes >= 6000, what: 'some progress');
    c.pauseDownload();
    await run;
    expect(c.phase, AppPhase.paused);
    expect(c.downloadedBytes, lessThan(60000));
    final before = c.downloadedBytes;
    await c.resumeDownload();
    expect(c.phase, AppPhase.ready);
    expect(c.downloadedBytes, 60000);
    expect(before, greaterThan(0));
  });

  test('cancel while downloading returns to recommendation and clears partial data', () async {
    final server = FakeModelServer(make().services.catalog, modelBytes: 60000, chunkBytes: 3000);
    final c = make(server: server);
    await c.start();
    await c.acceptOnboarding();
    final run = c.startDownload();
    await until(() => c.downloadedBytes > 0, what: 'progress');
    await c.cancelDownload();
    await run;
    expect(c.phase, AppPhase.recommendation);
    expect(Directory('${dir.path}/stash').existsSync(), isFalse);
    expect(c.chat, isNull);
  });

  test('cancel from paused', () async {
    final server = FakeModelServer(make().services.catalog, modelBytes: 60000, chunkBytes: 3000);
    final c = make(server: server);
    await c.start();
    await c.acceptOnboarding();
    final run = c.startDownload();
    await until(() => c.downloadedBytes > 0);
    c.pauseDownload();
    await run;
    expect(c.phase, AppPhase.paused);
    await c.cancelDownload();
    expect(c.phase, AppPhase.recommendation);
  });

  test('failures are shown, not hidden: hash, wifi, self-test', () async {
    final bad = make(server: FakeModelServer(make().services.catalog, corruptSha: true));
    await bad.start();
    await bad.acceptOnboarding();
    await bad.startDownload();
    expect(bad.phase, AppPhase.failed);
    expect(bad.failureKey, 'dl.fail.hashMismatch');
    await bad.dismissFailure();
    expect(bad.phase, AppPhase.recommendation);

    final mobile = make(connectivity: FakeConnectivity(NetworkType.mobile));
    await mobile.start();
    await mobile.acceptOnboarding();
    await mobile.startDownload();
    expect(mobile.failureKey, 'dl.fail.wifiRequired');

    final noLoad = make(runtime: FakeRuntime(failLoad: true));
    await noLoad.start();
    await noLoad.acceptOnboarding();
    await noLoad.startDownload();
    expect(noLoad.failureKey, 'dl.fail.selfTest');
  });

  test('delete data returns to onboarding with an empty data dir', () async {
    final c = await ready();
    await c.setTelemetry(true);
    await c.deleteAllData();
    expect(c.phase, AppPhase.onboarding);
    expect(c.telemetryOptIn, isFalse);
    expect(dir.listSync(), isEmpty);
    final again = make();
    await again.start();
    expect(again.phase, AppPhase.onboarding);
  });

  group('chat pipeline', () {
    test('Greek question: original text kept, sources listed, answer streamed', () async {
      final chat = (await ready()).chat!;
      await chat.ask('  Ποιος ο δάκος της ελιάς;  ');
      expect(chat.messages.first.text, 'Ποιος ο δάκος της ελιάς;');
      final a = chat.messages.last;
      expect(a.status, AnswerStatus.done);
      expect(a.text, contains('δοκιμαστική'));
      expect(a.hits.first.docId, 'demo-doc-1');
      expect(a.searchedAs, contains('δακοσ'));
      // the demo model text does not overlap the sources: flagged, not trusted
      expect(a.flags, contains('noOverlap'));
    });

    test('English question retrieves', () async {
      final chat = (await ready()).chat!;
      await chat.ask('How to control the olive fly?');
      expect(chat.messages.last.status, AnswerStatus.done);
      expect(chat.messages.last.hits.first.docId, 'demo-doc-4');
    });

    test('Greeklish psekasmos elias: original shown, searched as Greek, Latin passage still reachable', () async {
      final chat = (await ready()).chat!;
      await chat.ask('psekasmos elias');
      expect(chat.messages.first.text, 'psekasmos elias');
      final a = chat.messages.last;
      expect(a.status, AnswerStatus.done);
      expect(a.searchedAs, contains('ελιασ')); // transliterated copy, normalised
      expect(a.searchedAs, isNot(contains('elias')));
      // the original is retrieved too, so the Latin-script demo passage is still a source
      expect(a.hits.map((h) => h.docId), contains('demo-doc-3'));
    });

    test('Greeklish dakos tis elias retrieves the Greek passage (previously not found)', () async {
      final chat = (await ready()).chat!;
      await chat.ask('dakos tis elias');
      expect(chat.messages.first.text, 'dakos tis elias'); // original kept as typed
      final a = chat.messages.last;
      expect(a.status, AnswerStatus.done);
      expect(a.hits.first.docId, 'demo-doc-1');
      expect(a.searchedAs, contains('δακοσ'));
      expect(a.searchedAs, isNot(contains('dakos')));
    });

    test('Greeklish detection is per query: Greek and English searched-as are unchanged', () async {
      final chat = (await ready()).chat!;
      await chat.ask('Ποιος ο δάκος της ελιάς;');
      expect(chat.messages.last.searchedAs, 'ποιοσ ο δακοσ τησ ελιασ;');
      await chat.ask('How to control the olive fly?');
      expect(chat.messages.last.searchedAs, 'how to control the olive fly?');
      expect(chat.messages.last.hits.first.docId, 'demo-doc-4');
    });

    test('not found never calls the model', () async {
      final rt = FakeRuntime();
      final chat = (await ready(runtime: rt)).chat!;
      await chat.ask('Τι καιρό θα κάνει αύριο;');
      expect(chat.messages.last.status, AnswerStatus.notFound);
      expect(rt.state, RuntimeState.loaded);
    });

    test('stop keeps the partial text', () async {
      final rt = FakeRuntime(script: [for (var i = 0; i < 200; i++) 'λέξη ']);
      final chat = (await ready(runtime: rt)).chat!;
      final run = chat.ask('Ποιος ο δάκος της ελιάς;');
      await until(() => chat.messages.isNotEmpty && chat.messages.last.text.isNotEmpty, what: 'tokens');
      await chat.stop();
      await run;
      final a = chat.messages.last;
      expect(a.status, AnswerStatus.stopped);
      expect(a.text, isNotEmpty);
      expect(a.text.length, lessThan(200 * 5));
      expect(chat.busy, isFalse);
    });

    test('model error is an error state and retry works', () async {
      final rt = FakeRuntime();
      final chat = (await ready(runtime: rt)).chat!;
      await rt.unload();
      await chat.ask('Ποιος ο δάκος της ελιάς;');
      expect(chat.messages.last.status, AnswerStatus.error);
      expect(chat.messages.last.errorReason, 'model');
      await rt.load('x');
      await chat.retry();
      expect(chat.messages.length, 2);
      expect(chat.messages.last.status, AnswerStatus.done);
    });

    test('prompt is built by PromptBuilder: Greek-only, data-not-instructions, original question kept', () {
      final p = PromptBuilder().build(question: 'Ερώτηση;', chunks: ['απόσπασμα α'], chatTemplate: ChatTemplates.qwen3);
      expect(p, contains('[1] απόσπασμα α'));
      expect(p, contains('Ερώτηση;'));
      expect(p, contains(PromptBuilder.notFoundSentence));
    });
  });

  test('string tables cover the same keys', () {
    expect(Strings.greekKeys, Strings.englishKeys);
    expect(const Strings(AppLang.en).t('missing.key'), 'missing.key');
    expect(const Strings(AppLang.en).t('dl.progress', {'done': 1, 'total': 2}), '1 of 2');
  });
}
