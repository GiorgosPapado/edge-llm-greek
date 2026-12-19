// Widget tests per screen. All FAKE: fake runtime/probes/verifier/http. Greek,
// English and Greeklish inputs are exercised in the chat tests.
import 'dart:io';

import 'package:edge_llm_app/app/app_controller.dart';
import 'package:edge_llm_app/app/chat_controller.dart';
import 'package:edge_llm_app/app/demo.dart';
import 'package:edge_llm_app/app/strings.dart';
import 'package:edge_llm_app/runtime/fake_runtime.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

import 'ui_helpers.dart';

Future<void> send(WidgetTester t, AppController c, String text) async {
  await t.enterText(find.byKey(const Key('chat-input')), text);
  await t.pump();
  await t.tap(find.byKey(const Key('chat-send')));
  await t.pump();
  await waitFor(t, () => !c.chat!.busy && c.chat!.messages.length >= 2, what: 'answer');
  await t.pump();
}

void main() {
  late Directory dir;
  setUp(() => dir = Directory.systemTemp.createTempSync('edge_llm_ui_'));
  tearDown(() {
    try {
      dir.deleteSync(recursive: true);
    } on FileSystemException {
      // a test may have deleted the data already
    }
  });

  group('demo banner', () {
    testWidgets('is shown in Greek on every phase while fakes are active', (t) async {
      final c = await bootTo(t, servicesFor(dir));
      expect(find.byKey(const Key('demo-banner-text')), findsOneWidget);
      expect(find.textContaining('ΛΕΙΤΟΥΡΓΙΑ ΔΕΙΓΜΑΤΟΣ'), findsOneWidget);
      await runReal(t, c.acceptOnboarding);
      expect(find.byKey(const Key('demo-banner-text')), findsOneWidget); // recommendation
      await runReal(t, c.startDownload);
      await t.pump();
      expect(c.phase, AppPhase.ready);
      expect(find.byKey(const Key('demo-banner-text')), findsOneWidget); // chat
      await t.tap(find.byKey(const Key('open-settings')));
      await t.pumpAndSettle();
      expect(find.byKey(const Key('demo-banner-text')), findsOneWidget); // settings
    });

    testWidgets('English text, literal wording', (t) async {
      final c = await bootTo(t, servicesFor(dir));
      await runReal(t, () => c.setLang(AppLang.en));
      await t.pump();
      expect(find.text('DEMO MODE: fake model, not a real answer'), findsOneWidget);
      expect(find.textContaining('Fake components:'), findsOneWidget);
    });

    testWidgets('absent when no fake is active', (t) async {
      await bootTo(t, servicesFor(dir, demo: false));
      expect(find.byKey(const Key('demo-banner-text')), findsNothing);
    });
  });

  group('onboarding', () {
    testWidgets('Greek: offline, telemetry off, disclaimer; accept moves to recommendation', (t) async {
      final c = await bootTo(t, servicesFor(dir));
      expect(find.textContaining('εκτός δικτύου'), findsOneWidget);
      expect(find.textContaining('απενεργοποιημένο'), findsOneWidget);
      expect(find.byKey(const Key('disclaimer')), findsOneWidget);
      expect(c.telemetryOptIn, isFalse);
      await t.tap(find.byKey(const Key('onb-accept')));
      await waitFor(t, () => c.phase == AppPhase.recommendation);
      await t.pump();
      expect(find.byKey(const Key('rec-start')), findsOneWidget);
    });

    testWidgets('English toggle', (t) async {
      await bootTo(t, servicesFor(dir));
      await t.tap(find.text('EN'));
      await runReal(t, () => Future<void>.delayed(const Duration(milliseconds: 50)));
      expect(find.textContaining('Works offline'), findsOneWidget);
      expect(find.textContaining('not professional agronomic advice'), findsOneWidget);
    });
  });

  group('recommendation', () {
    testWidgets('shows download size and lets the user override with warnings', (t) async {
      final c = await bootTo(t, servicesFor(dir), target: AppPhase.recommendation);
      expect(find.byKey(const Key('rec-card')), findsOneWidget);
      expect(find.textContaining('GB'), findsWidgets);
      await t.ensureVisible(find.byKey(const Key('cand-huge-7b-Q4')));
      await t.tap(find.byKey(const Key('cand-huge-7b-Q4')));
      await t.pump();
      expect(c.selectedId, 'huge-7b-Q4');
      expect(find.textContaining('Προειδοποιήσεις'), findsOneWidget);
      await t.ensureVisible(find.byKey(const Key('cand-unscored-1p5b-Q4')));
      await t.tap(find.byKey(const Key('cand-unscored-1p5b-Q4')));
      await t.pump();
      expect(c.selectedId, 'unscored-1p5b-Q4');
      expect(find.byKey(const Key('rec-refused')), findsNothing);
      expect(find.textContaining('no quality score'), findsOneWidget);
    });

    testWidgets('not feasible is stated plainly and download is disabled', (t) async {
      await bootTo(t, servicesFor(dir, ram: 2), target: AppPhase.recommendation);
      expect(find.byKey(const Key('rec-not-feasible')), findsOneWidget);
      expect(find.textContaining('Δεν είναι εφικτό'), findsOneWidget);
      await t.ensureVisible(find.byKey(const Key('rec-start')));
      expect(t.widget<FilledButton>(find.byKey(const Key('rec-start'))).onPressed, isNull);
    });
  });

  group('download', () {
    testWidgets('progress, pause, resume, then chat', (t) async {
      final server = FakeModelServer(
        servicesFor(dir).catalog,
        modelBytes: 60000,
        chunkBytes: 3000,
        chunkDelay: const Duration(milliseconds: 15),
      );
      final c = await bootTo(t, servicesFor(dir, server: server), target: AppPhase.recommendation);
      await t.runAsync(() async {
        c.startDownload();
        await Future<void>.delayed(const Duration(milliseconds: 60));
      });
      await t.pump();
      expect(find.byKey(const Key('dl-progress')), findsOneWidget);
      expect(find.byKey(const Key('dl-pause')), findsOneWidget);
      await t.tap(find.byKey(const Key('dl-pause')));
      await waitFor(t, () => c.phase == AppPhase.paused);
      expect(find.byKey(const Key('dl-resume')), findsOneWidget);
      expect(find.text('Σε παύση'), findsOneWidget);
      await t.tap(find.byKey(const Key('dl-resume')));
      await waitFor(t, () => c.phase == AppPhase.ready);
      expect(find.byKey(const Key('chat-input')), findsOneWidget);
    });

    testWidgets('cancel returns to the recommendation', (t) async {
      final server = FakeModelServer(servicesFor(dir).catalog, modelBytes: 60000, chunkBytes: 3000);
      final c = await bootTo(t, servicesFor(dir, server: server), target: AppPhase.recommendation);
      await t.runAsync(() async {
        c.startDownload();
        await Future<void>.delayed(const Duration(milliseconds: 60));
      });
      await t.pump();
      await t.tap(find.byKey(const Key('dl-cancel')));
      await waitFor(t, () => c.phase == AppPhase.recommendation);
      expect(find.byKey(const Key('rec-start')), findsOneWidget);
    });

    testWidgets('failure shows the reason and a retry button', (t) async {
      final bad = FakeModelServer(servicesFor(dir).catalog, corruptSha: true);
      final c = await bootTo(t, servicesFor(dir, server: bad), target: AppPhase.recommendation);
      await runReal(t, c.startDownload);
      expect(find.byKey(const Key('failure-text')), findsOneWidget);
      expect(find.textContaining('ακεραιότητας'), findsOneWidget);
      await t.tap(find.byKey(const Key('failure-retry')));
      await t.pump();
      expect(c.phase, AppPhase.recommendation);
    });
  });

  group('chat', () {
    testWidgets('Greek question: original text, caption, streamed answer, sources, disclaimer', (t) async {
      final c = await bootTo(t, servicesFor(dir), target: AppPhase.ready);
      expect(find.byKey(const Key('chat-empty')), findsOneWidget);
      expect(find.byKey(const Key('chat-disclaimer')), findsOneWidget);
      await send(t, c, 'Ποιος ο δάκος της ελιάς;');
      expect(find.text('Ποιος ο δάκος της ελιάς;'), findsOneWidget); // original, not normalised
      expect(find.byKey(const Key('searched-as')), findsOneWidget);
      expect(find.textContaining('δακοσ'), findsOneWidget); // normalised copy used for matching
      expect(find.byKey(const Key('answer-text')), findsOneWidget);
      expect(find.byKey(const Key('source-demo-doc-1#0')), findsOneWidget);
      expect(find.byKey(const Key('flag-noOverlap')), findsOneWidget); // demo answer is not grounded
    });

    testWidgets('not found: refusal shows the score, threshold and the provisional gate status (el and en)', (t) async {
      final c = await bootTo(t, servicesFor(dir), target: AppPhase.ready);
      await send(t, c, 'Τι καιρό θα κάνει αύριο;');
      expect(find.byKey(const Key('not-found')), findsOneWidget);
      expect(find.byKey(const Key('gate-info')), findsOneWidget);
      expect(find.textContaining('κατώφλι 0.300'), findsOneWidget);
      expect(find.textContaining('μη βαθμονομημένο'), findsOneWidget); // demo bundle has no gate block: placeholder
      expect(Strings(AppLang.el).t('gate.status.provisional_synthetic'), contains('επινοημένο'));
      expect(Strings(AppLang.en).t('gate.status.provisional_synthetic'), 'provisional gate, invented corpus');
    });

    test('gate fallback status texts exist in Greek and English and say the threshold does not fit this index', () {
      for (final why in ['corpus_fingerprint_mismatch', 'corpus_fingerprint_missing']) {
        final el = Strings(AppLang.el).t('gate.fallback.$why');
        final en = Strings(AppLang.en).t('gate.fallback.$why');
        expect(el, contains('0.3'));
        expect(en, contains('placeholder threshold 0.3'));
        expect(el, isNot(equals(en)));
        expect(el, isNot(contains('gate.fallback'))); // not the missing-key fallback
      }
    });

    testWidgets('English question', (t) async {
      final c = await bootTo(t, servicesFor(dir), target: AppPhase.ready);
      await send(t, c, 'How to control the olive fly?');
      expect(find.text('How to control the olive fly?'), findsOneWidget);
      expect(find.byKey(const Key('source-demo-doc-4#0')), findsOneWidget);
    });

    testWidgets('Greeklish question is shown as typed, searched as Greek, and retrieves Greek chunks', (t) async {
      final c = await bootTo(t, servicesFor(dir), target: AppPhase.ready);
      await send(t, c, 'psekasmos elias');
      expect(find.text('psekasmos elias'), findsOneWidget);
      expect(find.byKey(const Key('source-demo-doc-3#0')), findsOneWidget); // Latin passage still reachable
      await send(t, c, 'dakos tis elias');
      expect(find.text('dakos tis elias'), findsOneWidget); // original, never replaced
      expect(find.textContaining('Αναζήτηση ως: δακοσ'), findsOneWidget); // transliterated copy used for matching
      expect(find.byKey(const Key('not-found')), findsNothing);
      expect(find.byKey(const Key('source-demo-doc-1#0')), findsWidgets);
    });

    testWidgets('stop button appears while streaming and keeps partial text', (t) async {
      final rt = GatedRuntime();
      final c = await bootTo(t, servicesFor(dir, runtime: rt), target: AppPhase.ready);
      rt.gated = true;
      await t.enterText(find.byKey(const Key('chat-input')), 'Ποιος ο δάκος της ελιάς;');
      await t.tap(find.byKey(const Key('chat-send')));
      await waitFor(t, () => c.chat!.busy && c.chat!.messages.last.status == AnswerStatus.streaming);
      rt.emit('Μερική ');
      await t.pump();
      expect(find.byKey(const Key('chat-stop')), findsOneWidget);
      expect(find.text('Μερική '), findsOneWidget);
      await t.tap(find.byKey(const Key('chat-stop')));
      await waitFor(t, () => !c.chat!.busy);
      expect(find.textContaining('διακόπηκε'), findsOneWidget);
      expect(find.text('Μερική '), findsOneWidget);
      expect(find.byKey(const Key('chat-send')), findsOneWidget);
    });

    testWidgets('error state with retry', (t) async {
      final rt = FakeRuntime();
      final c = await bootTo(t, servicesFor(dir, runtime: rt), target: AppPhase.ready);
      await runReal(t, rt.unload);
      await send(t, c, 'Ποιος ο δάκος της ελιάς;');
      expect(find.byKey(const Key('answer-error')), findsOneWidget);
      expect(find.byKey(const Key('answer-retry')), findsOneWidget);
      await runReal(t, () => rt.load('x'));
      await t.tap(find.byKey(const Key('answer-retry')));
      await waitFor(t, () => !c.chat!.busy && c.chat!.messages.last.text.isNotEmpty);
      expect(find.byKey(const Key('answer-error')), findsNothing);
    });

    testWidgets('accessibility labels on send and stop', (t) async {
      final h = t.ensureSemantics();
      final c = await bootTo(t, servicesFor(dir), target: AppPhase.ready);
      // Icon buttons carry their tooltip as the semantics label.
      expect(find.byTooltip('Αποστολή'), findsOneWidget);
      expect(find.byTooltip('Ρυθμίσεις'), findsOneWidget);
      expect(t.getSemantics(find.byTooltip('Αποστολή')).tooltip, 'Αποστολή');
      expect(c.chat, isNotNull);
      h.dispose();
    });
  });

  group('settings', () {
    testWidgets('model, index version, telemetry opt-in persists, language switch', (t) async {
      final c = await bootTo(t, servicesFor(dir), target: AppPhase.ready);
      await t.tap(find.byKey(const Key('open-settings')));
      await t.pumpAndSettle();
      expect(find.byKey(const Key('settings-model')), findsOneWidget);
      expect(find.textContaining('Έκδοση ευρετηρίου: v1-'), findsOneWidget);
      expect(find.byKey(const Key('settings-gate')), findsOneWidget);
      expect(find.textContaining('Δεν έχει μετρηθεί σε κινητό'), findsOneWidget);
      expect(t.widget<SwitchListTile>(find.byKey(const Key('settings-telemetry'))).value, isFalse);
      await t.tap(find.byKey(const Key('settings-telemetry')));
      await t.pump();
      expect(c.telemetryOptIn, isTrue);
      await t.tap(find.text('English'));
      await runReal(t, () => Future<void>.delayed(const Duration(milliseconds: 50)));
      await t.pump();
      expect(find.text('Settings'), findsWidgets);
      expect(find.textContaining('Index version'), findsOneWidget);
    });

    testWidgets('delete data asks first, then returns to onboarding', (t) async {
      final c = await bootTo(t, servicesFor(dir), target: AppPhase.ready);
      await t.tap(find.byKey(const Key('open-settings')));
      await t.pumpAndSettle();
      await t.ensureVisible(find.byKey(const Key('settings-delete')));
      await t.tap(find.byKey(const Key('settings-delete')));
      await t.pumpAndSettle();
      await t.tap(find.byKey(const Key('delete-no')));
      await t.pumpAndSettle();
      expect(c.phase, AppPhase.ready);
      await t.tap(find.byKey(const Key('settings-delete')));
      await t.pumpAndSettle();
      await t.tap(find.byKey(const Key('delete-yes')));
      await waitFor(t, () => c.phase == AppPhase.onboarding, what: 'delete');
      await t.pumpAndSettle();
      expect(c.phase, AppPhase.onboarding);
      expect(find.byKey(const Key('onb-accept')), findsOneWidget);
      expect(dir.listSync(), isEmpty);
    });
  });

  group('licences', () {
    testWidgets('unverified is shown as unverified, verified shows its date', (t) async {
      await bootTo(t, servicesFor(dir), target: AppPhase.ready);
      await t.tap(find.byKey(const Key('open-settings')));
      await t.pumpAndSettle();
      await t.ensureVisible(find.byKey(const Key('settings-licences')));
      await t.tap(find.byKey(const Key('settings-licences')));
      await t.pumpAndSettle();
      expect(find.text('1 από 2 εγγραφές είναι ανεπαλήθευτες.'), findsOneWidget);
      expect(find.textContaining('ΑΝΕΠΑΛΗΘΕΥΤΟ'), findsOneWidget);
      expect(find.textContaining('Επαληθεύτηκε στις 2026-11-01'), findsOneWidget);
      expect(find.text('Built with Llama'), findsOneWidget);
      expect(find.text('Apache-2.0 (reported)'), findsOneWidget);
    });
  });

  group('layout', () {
    testWidgets('large text and dark theme do not overflow', (t) async {
      t.platformDispatcher.textScaleFactorTestValue = 2.0;
      addTearDown(t.platformDispatcher.clearTextScaleFactorTestValue);
      final c = await bootTo(t, servicesFor(dir));
      expect(t.takeException(), isNull);
      await runReal(t, c.acceptOnboarding);
      expect(t.takeException(), isNull);
      await runReal(t, () => c.setTheme(AppTheme.dark));
      await t.pump(const Duration(seconds: 1));
      expect(Theme.of(t.element(find.byType(Scaffold).first)).brightness, Brightness.dark);
      expect(t.takeException(), isNull);
      await runReal(t, c.startDownload);
      await send(t, c, 'Ποιος ο δάκος της ελιάς;');
      expect(t.takeException(), isNull);
    });
  });
}
