// Settings: model manager and speed probe screens. All FAKE (demo composition).
import 'dart:async';
import 'dart:io';

import 'package:edge_llm_app/app/app_controller.dart';
import 'package:edge_llm_app/app/demo.dart';
import 'package:edge_llm_app/app/strings.dart';
import 'package:edge_llm_app/device/device_info.dart';
import 'package:edge_llm_app/download/interfaces.dart';
import 'package:edge_llm_app/licences/licence_notices.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

import 'ui_helpers.dart';

/// Probe that waits for [gate] (when set), so the test can hold the probe "running".
class _GatedProbe implements SpeedProbe {
  Completer<void>? gate;
  @override
  Future<SpeedProbeResult> run({Duration timeout = const Duration(seconds: 10)}) async {
    await gate?.future;
    return const SpeedProbeResult(decodeTps: 12, loadSeconds: 1.5);
  }
}

void main() {
  late Directory dir;
  late Directory external;
  setUp(() {
    dir = Directory.systemTemp.createTempSync('edge_llm_ui_mm_');
    external = Directory.systemTemp.createTempSync('edge_llm_ui_ext_');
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

  Future<AppController> settings(WidgetTester t) async {
    final c = await bootTo(
      t,
      demoServices(
        dir,
        device: const DeviceInfo(ramGb: 8, freeStorageGb: 50, soc: 'fake', osVersion: 'fake', model: 'Fake Phone'),
        loadLicences: () async => LicenceNotices.parse(sampleLicences),
        externalDir: () async => external,
      ),
      target: AppPhase.ready,
    );
    await t.tap(find.byKey(const Key('open-settings')));
    await t.pumpAndSettle();
    return c;
  }

  testWidgets('settings show the installed model with its size and a Change model action', (t) async {
    final c = await settings(t);
    expect(find.byKey(const Key('settings-model-size')), findsOneWidget);
    expect(find.textContaining('Μέγεθος αρχείου'), findsOneWidget);
    expect(find.byKey(const Key('settings-change-model')), findsOneWidget);
    expect(c.installedModelId, isNotNull);
  });

  testWidgets('change model: list with sizes, recommended badge, confirmation names size and deletion, then switches', (t) async {
    final c = await settings(t);
    await t.tap(find.byKey(const Key('settings-change-model')));
    await t.pumpAndSettle();
    await runReal(t, () => Future<void>.delayed(const Duration(milliseconds: 20)));
    await t.pumpAndSettle();
    expect(find.byKey(const Key('option-huge-7b-Q4')), findsOneWidget);
    expect(find.textContaining('4.2 GB'), findsWidgets);
    expect(find.textContaining('Προβλέπεται ότι δεν χωράει'), findsWidgets);
    expect(find.byKey(const Key('unscored-unscored-1p5b-Q4')), findsOneWidget);
    expect(find.byType(Chip), findsWidgets); // recommended + installed badges

    final old = c.installedModelId!;
    final target = c.modelOptions.firstWhere((o) => !o.installed && o.candidate.quality != null).candidate.id;
    await t.ensureVisible(find.byKey(Key('option-$target')));
    await t.tap(find.byKey(Key('option-$target')));
    await t.pumpAndSettle();
    expect(find.textContaining('θα διαγραφεί μόνο αν το νέο λειτουργήσει'), findsOneWidget);
    expect(find.textContaining('GB'), findsWidgets);
    // cancel leaves everything alone
    await t.tap(find.byKey(const Key('change-no')));
    await t.pumpAndSettle();
    expect(c.installedModelId, old);

    await t.tap(find.byKey(Key('option-$target')));
    await t.pumpAndSettle();
    await t.tap(find.byKey(const Key('change-yes')));
    await waitFor(t, () => c.modelChangeStatus == ModelChangeStatus.done, what: 'model change');
    await t.pumpAndSettle();
    expect(c.installedModelId, target);
    expect(find.byKey(const Key('change-done')), findsOneWidget);
  });

  testWidgets('a failed change is said on screen with retry and keep-current actions', (t) async {
    final conn = FakeConnectivity();
    final c = await bootTo(
      t,
      demoServices(dir, connectivity: conn, loadLicences: () async => LicenceNotices.parse(sampleLicences)),
      target: AppPhase.ready,
    );
    conn.type = NetworkType.mobile;
    await t.tap(find.byKey(const Key('open-settings')));
    await t.pumpAndSettle();
    await t.tap(find.byKey(const Key('settings-change-model')));
    await t.pumpAndSettle();
    await runReal(t, () => Future<void>.delayed(const Duration(milliseconds: 20)));
    await t.pumpAndSettle();
    final target = c.modelOptions.firstWhere((o) => !o.installed).candidate.id;
    await t.ensureVisible(find.byKey(Key('option-$target')));
    await t.tap(find.byKey(Key('option-$target')));
    await t.pumpAndSettle();
    await t.tap(find.byKey(const Key('change-yes')));
    await waitFor(t, () => c.modelChangeStatus == ModelChangeStatus.failed, what: 'failure');
    await t.pumpAndSettle();
    expect(find.byKey(const Key('change-failed')), findsOneWidget);
    expect(find.textContaining('απαιτείται Wi-Fi'), findsOneWidget);
    expect(find.textContaining('δεν διαγράφηκε και παραμένει ενεργό'), findsOneWidget);
    expect(find.byKey(const Key('change-retry')), findsOneWidget);
    await t.tap(find.byKey(const Key('change-keep')));
    await t.pumpAndSettle();
    expect(c.modelChangeStatus, ModelChangeStatus.idle);
    expect(c.phase, AppPhase.ready);
  });

  testWidgets('speed probe button shows the result, the honest label and the file path', (t) async {
    final c = await settings(t);
    await t.ensureVisible(find.byKey(const Key('settings-speed-run')));
    await t.tap(find.byKey(const Key('settings-speed-run')));
    await waitFor(t, () => c.speedProbeStatus == SpeedProbeStatus.done, what: 'probe');
    await t.pumpAndSettle();
    expect(find.byKey(const Key('speed-result')), findsOneWidget);
    expect(find.textContaining('12.0 tokens/s'), findsOneWidget);
    expect(find.byKey(const Key('speed-label')), findsOneWidget);
    expect(find.byKey(const Key('speed-file')), findsOneWidget);
    expect(find.textContaining(external.path), findsOneWidget);
  });

  testWidgets('an unknown model id shows the template-fallback warning in Settings (el + en); a known id does not', (t) async {
    final c = await settings(t); // demo catalog ids match no template rule
    expect(c.chatTemplateFallback, isTrue);
    expect(find.byKey(const Key('settings-template-fallback')), findsOneWidget);
    expect(find.textContaining('Άγνωστο μοντέλο'), findsOneWidget);
    await runReal(t, () => c.setLang(AppLang.en));
    await t.pumpAndSettle();
    expect(find.text('Unknown model: using the Qwen3 template; answers may be malformed.'), findsOneWidget);
  });

  testWidgets('a model with a template rule shows no fallback warning', (t) async {
    final json = demoCatalogJson
        .replaceAll('tiny-el', 'Qwen3-1.7B')
        .replaceAll('mid-ellinika', 'Qwen3-4B')
        .replaceAll('unscored-1p5b', 'Qwen3-0.6B')
        .replaceAll('big-3b', 'Qwen3-8B')
        .replaceAll('huge-7b', 'Qwen3-14B');
    final c = await bootTo(
      t,
      demoServices(dir, catalogJson: json, loadLicences: () async => LicenceNotices.parse(sampleLicences)),
      target: AppPhase.ready,
    );
    await t.tap(find.byKey(const Key('open-settings')));
    await t.pumpAndSettle();
    expect(c.chatTemplateFallback, isFalse);
    expect(find.byKey(const Key('settings-template-fallback')), findsNothing);
  });

  testWidgets('while the speed probe runs: no way back to the chat, no model change, composer disabled', (t) async {
    final probe = _GatedProbe();
    final c = await bootTo(
      t,
      demoServices(dir, speedProbe: probe, loadLicences: () async => LicenceNotices.parse(sampleLicences)),
      target: AppPhase.ready,
    );
    await t.tap(find.byKey(const Key('open-settings')));
    await t.pumpAndSettle();
    probe.gate = Completer<void>();
    await t.ensureVisible(find.byKey(const Key('settings-speed-run')));
    await t.tap(find.byKey(const Key('settings-speed-run')));
    await waitFor(t, () => c.speedProbeStatus == SpeedProbeStatus.running, what: 'probe running');
    await t.pump();

    expect(t.widget<OutlinedButton>(find.byKey(const Key('settings-change-model'))).onPressed, isNull);
    expect(t.widget<TextField>(find.byKey(const Key('chat-input'), skipOffstage: false)).enabled, isFalse);
    await Navigator.of(t.element(find.byKey(const Key('settings-model')))).maybePop();
    await t.pumpAndSettle();
    expect(find.byKey(const Key('settings-model')), findsOneWidget, reason: 'back is blocked while the probe runs');

    probe.gate!.complete();
    await waitFor(t, () => c.speedProbeStatus == SpeedProbeStatus.done, what: 'probe done');
    await t.pumpAndSettle();
    expect(t.widget<OutlinedButton>(find.byKey(const Key('settings-change-model'))).onPressed, isNotNull);
    expect(t.widget<TextField>(find.byKey(const Key('chat-input'), skipOffstage: false)).enabled, isTrue);
    await Navigator.of(t.element(find.byKey(const Key('settings-model')))).maybePop();
    await t.pumpAndSettle();
    expect(find.byKey(const Key('settings-model')), findsNothing);
  });

  testWidgets('English strings render for the new screens', (t) async {
    final c = await settings(t);
    await runReal(t, () => c.setLang(AppLang.en));
    await t.pumpAndSettle();
    expect(find.text('Change model'), findsOneWidget);
    expect(find.text('Run speed probe'), findsOneWidget);
  });
}
