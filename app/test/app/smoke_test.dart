// On-device smoke test, on FAKES (fake runtime, demo index, fake connectivity). Nothing here runs a real model or
// touches a phone; the answers are the fake runtime's constant text.
import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:edge_llm_app/app/app_controller.dart';
import 'package:edge_llm_app/app/demo.dart';
import 'package:edge_llm_app/app/services.dart' show appVersion;
import 'package:edge_llm_app/app/smoke.dart';
import 'package:edge_llm_app/app/strings.dart';
import 'package:edge_llm_app/device/device_info.dart';
import 'package:edge_llm_app/download/interfaces.dart';
import 'package:edge_llm_app/runtime/llm_runtime.dart';
import 'package:flutter_test/flutter_test.dart';

/// Runtime with switches for the failure paths and a gate that holds a generation open.
class SmokeRuntime implements LlmRuntime {
  RuntimeState _state = RuntimeState.unloaded;
  int failNextLoads = 0;
  bool throwOnCancel = false;
  bool failGenerate = false;
  Completer<void>? gate;
  int loads = 0;
  bool generating = false;

  /// Arms [failNextLoads] when the first generation starts (a model that cannot be restored after the run).
  bool breakLoadsOnGenerate = false;

  @override
  RuntimeState get state => _state;
  @override
  int get peakMemoryBytes => 0;
  @override
  Future<void> load(String modelPath, {int contextTokens = 4096}) async {
    if (failNextLoads > 0) {
      failNextLoads--;
      throw RuntimeFailure('cannot load');
    }
    if (_state != RuntimeState.unloaded) throw RuntimeFailure('already loaded');
    loads++;
    _state = RuntimeState.loaded;
  }

  @override
  Stream<String> generate(GenerationRequest request) async* {
    if (_state == RuntimeState.unloaded) throw RuntimeFailure('not loaded');
    if (failGenerate) throw RuntimeFailure('generate exploded');
    if (breakLoadsOnGenerate) failNextLoads = 1000;
    generating = true;
    try {
      await gate?.future;
      if (_cancelled) {
        _cancelled = false;
        return;
      }
      yield 'Αυτή ';
      yield 'είναι δοκιμαστική απάντηση.';
    } finally {
      generating = false;
    }
  }

  bool _cancelled = false;

  /// A cancel while a generation is held open ends it (like the real runtime); otherwise it does nothing.
  @override
  Future<void> cancel() async {
    if (throwOnCancel) {
      throwOnCancel = false;
      throw RuntimeFailure('cancel exploded');
    }
    if (generating && gate != null && !gate!.isCompleted) {
      _cancelled = true;
      gate!.complete();
    }
  }

  @override
  Future<void> unload() async => _state = RuntimeState.unloaded;
}

/// Reports [first] network types in order, then [rest] forever; or throws when [broken].
class ScriptedConnectivity implements ConnectivityProbe {
  ScriptedConnectivity(this.rest, {this.first = const [], this.broken = false});
  final NetworkType rest;
  final List<NetworkType> first;
  final bool broken;
  int calls = 0;
  @override
  Future<NetworkType> current() async {
    if (broken) throw StateError('probe broke');
    final i = calls++;
    return i < first.length ? first[i] : rest;
  }
}

/// Wi-Fi while the model is installed (the download is Wi-Fi only), then [target] for the smoke run.
class SwitchedConnectivity implements ConnectivityProbe {
  ConnectivityProbe? target;
  @override
  Future<NetworkType> current() async => target == null ? NetworkType.wifi : target!.current();
}

/// Questions over the DEMO index (chunks demo-doc-1..4); Greek, informal Greek, Greeklish and English.
const String demoQuestions = '''
{"version": 1, "questions": [
  {"id": "q1", "variant": "el", "text": "Ποιος ο δάκος της ελιάς;", "expected_kind": "answerable", "gold_id": "demo-doc-1", "keywords": ["δοκιμαστικ", "καλοκαιρ"], "source_overlap": "test fixture"},
  {"id": "q2", "variant": "el_informal", "text": "ποιοσ ο δακοσ τησ ελιασ", "expected_kind": "answerable", "gold_id": "demo-doc-1", "keywords": ["απαντηση"], "source_overlap": "test fixture"},
  {"id": "q3", "variant": "greeklish", "text": "pote o dakos tis elias", "expected_kind": "answerable", "gold_id": "demo-doc-1", "keywords": ["απαντηση"], "source_overlap": "test fixture"},
  {"id": "q4", "variant": "en", "text": "Olive fly control", "expected_kind": "answerable", "gold_id": "demo-doc-4", "keywords": ["answer|απαντηση"], "source_overlap": "test fixture"},
  {"id": "q5", "variant": "el", "text": "Ποια η πρωτεύουσα της Γαλλίας;", "expected_kind": "not_found", "source_overlap": "test fixture"},
  {"id": "q6", "variant": "en", "text": "How do I change a bicycle tyre?", "expected_kind": "not_found", "source_overlap": "test fixture"}
]}
''';

void main() {
  late Directory dir;
  late Directory external;
  setUp(() {
    dir = Directory.systemTemp.createTempSync('edge_llm_smoke_');
    external = Directory.systemTemp.createTempSync('edge_llm_smoke_ext_');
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

  Future<AppController> ready({
    LlmRuntime? runtime,
    ConnectivityProbe? connectivity,
    Future<String> Function()? questions,
    bool onDevice = true,
    bool noQuestionLoader = false,
  }) async {
    final conn = SwitchedConnectivity();
    final services = demoServices(
      dir,
      device: const DeviceInfo(ramGb: 8, freeStorageGb: 50, soc: 'fake-soc', osVersion: 'fake-os', model: 'Fake Phone 1'),
      runtime: runtime,
      connectivity: conn,
      externalDir: () async => external,
      thermalSample: () async => {'thermal_status': 0, 'battery_temp_c': 30.5, 'battery_percent': 80.0},
      loadSmokeQuestions: noQuestionLoader ? null : (questions ?? () async => demoQuestions),
      measuresOnDevice: onDevice,
    );
    final c = AppController(services);
    await c.start();
    await c.acceptOnboarding();
    await c.startDownload();
    expect(c.phase, AppPhase.ready);
    conn.target = connectivity;
    return c;
  }

  Map<String, dynamic> readFile(AppController c) => jsonDecode(File(c.smokeFilePath!).readAsStringSync()) as Map<String, dynamic>;

  group('smoke question list', () {
    test('the shipped asset: 10 questions, the planned mix, gold ids exist in the shipped index', () {
      final qs = parseSmokeQuestions(File('assets/smoke_questions.json').readAsStringSync());
      expect(qs, hasLength(10));
      expect(qs.where((q) => q.answerable), hasLength(6));
      expect(qs.where((q) => !q.answerable), hasLength(4));
      expect({for (final q in qs) q.variant}, {'el', 'el_informal', 'greeklish', 'en'});
      expect(qs.where((q) => q.variant == 'greeklish' && q.answerable), hasLength(1));
      expect(qs.where((q) => q.variant == 'el' && q.answerable).map((q) => q.goldId), ['syn-001', 'syn-002', 'syn-003', 'syn-019']);
      final chunks = jsonDecode(File('assets/index/chunks.json').readAsStringSync()) as List;
      final ids = {for (final c in chunks) (c as Map)['doc_id']};
      for (final q in qs.where((q) => q.answerable)) {
        expect(ids, contains(q.goldId));
        expect(q.keywords.length, inInclusiveRange(1, 2));
        expect(q.sourceOverlap, isNotEmpty);
        expect(q.inSample, isFalse);
        // No expected keyword may already be in the question (the check would be vacuous).
        expect(keywordCheck('', q.keywords, question: q.text).ignored, isEmpty, reason: q.id);
        final passage = (chunks.firstWhere((c) => (c as Map)['doc_id'] == q.goldId) as Map)['text'] as String;
        for (final k in q.keywords) {
          expect(keywordCheck(passage, [k]).missing, isEmpty, reason: '${q.id}: keyword $k is not in the gold passage');
        }
      }
    });

    test('malformed lists are rejected, never half used', () {
      expect(() => parseSmokeQuestions('nope'), throwsFormatException);
      expect(() => parseSmokeQuestions('{"questions": []}'), throwsFormatException);
      const dup = '{"questions":[{"id":"a","variant":"el","text":"x","expected_kind":"not_found"},{"id":"a","variant":"el","text":"y","expected_kind":"not_found"}]}';
      expect(() => parseSmokeQuestions(dup), throwsFormatException);
      const noGold = '{"questions":[{"id":"a","variant":"el","text":"x","expected_kind":"answerable","keywords":["k"]}]}';
      expect(() => parseSmokeQuestions(noGold), throwsFormatException);
      const badKind = '{"questions":[{"id":"a","variant":"el","text":"x","expected_kind":"maybe"}]}';
      expect(() => parseSmokeQuestions(badKind), throwsFormatException);
    });
  });

  group('keyword check (diacritic-folded, lowercase, substring)', () {
    test('Greek with accents and capitals', () {
      final r = keywordCheck('Η ΚΛΑΔΕΨΗ γίνεται τον Χειμώνα.', ['χειμων', 'κλαδ', 'καλοκαιρ']);
      expect(r.found, ['χειμων', 'κλαδ']);
      expect(r.missing, ['καλοκαιρ']);
    });
    test('informal Greek (no accents, final sigma as s)', () {
      expect(keywordCheck('o δακοσ εμφανιζεται το καλοκαιρι', ['δακος']).missing, isEmpty);
    });
    test('Greeklish question, Greek answer: the keyword is the Greek stem', () {
      expect(keywordCheck('Κλαδεύετε τον χειμώνα.', ['χειμων', 'κλαδ']).missing, isEmpty);
    });
    test('English with alternatives', () {
      expect(keywordCheck('Prune in winter.', ['χειμων|winter', 'κλαδ|prun']).missing, isEmpty);
      expect(keywordCheck('Prune in spring.', ['χειμων|winter']).missing, ['χειμων|winter']);
    });
    test('an empty answer finds nothing', () {
      expect(keywordCheck('', ['κλαδ']).found, isEmpty);
    });
  });

  group('result file', () {
    test('schema: metadata, summary, one record per question, nothing left in the user chat', () async {
      final c = await ready(connectivity: FakeConnectivity(NetworkType.none));
      await c.chat!.ask('Ποιος ο δάκος της ελιάς;');
      final before = c.chat!.messages.length;
      await c.runSmokeTest();
      expect(c.smokeStatus, SmokeStatus.done);
      expect(c.smokeProblemKey, isNull);
      expect(c.chat!.messages.length, before, reason: 'smoke questions must not stay in the chat');
      expect(c.services.runtime.state, RuntimeState.loaded);
      final f = File(c.smokeFilePath!);
      expect(f.path, matches(RegExp(r'smoke_\d{8}T\d{6}Z\.json$')));
      expect(f.parent.path, external.path);
      final j = readFile(c);
      for (final k in [
        'label', 'app_version', 'timestamp_utc', 'device', 'model', 'runtime', 'gate', 'index_version', 'network', 'offline_label',
        'model_load_seconds', 'thermal_before', 'thermal_after', 'summary', 'questions', 'caveats', 'chat',
      ]) {
        expect(j, contains(k));
      }
      expect(j['label'], smokeLabelPhone);
      expect(j['label'], contains('INVENTED corpus'));
      expect(j['label'], contains('not a quality evaluation'));
      expect(j['app_version'], appVersion);
      expect(j['device']['model'], 'Fake Phone 1');
      expect(j['model'], containsPair('id', c.installedModelId));
      expect((j['model'] as Map).keys, containsAll(['file', 'sha256', 'model_revision', 'quant']));
      expect(j['gate']['score_name'], isNotNull);
      expect(j['gate']['threshold'], isA<num>());
      expect(j['gate']['status'], isNotNull);
      final qs = (j['questions'] as List).cast<Map<String, dynamic>>();
      expect(qs.map((q) => q['id']), ['q1', 'q2', 'q3', 'q4', 'q5', 'q6']);
      for (final q in qs) {
        expect(q.keys, containsAll([
          'id', 'variant', 'expected_kind', 'outcome', 'retrieval', 'top4_ids', 'gold_in_top4', 'answer', 'guard_flags',
          'keywords_present_substring', 'time_to_first_token_ms', 'total_ms',
        ]));
        expect((q['retrieval'] as Map).keys, containsAll(['gate_decision', 'gate_score_name', 'score', 'threshold', 'status', 'fallback']));
        expect((q['guard_flags'] as Map).keys, ['nonGreek', 'repetition', 'dump', 'noOverlap']);
        expect((q['answer'] as String).length, lessThanOrEqualTo(smokeAnswerMaxChars));
      }
      final q1 = qs.first;
      expect(q1['outcome'], 'answered');
      expect(q1['gold_in_top4'], isTrue);
      expect(q1['top4_ids'], contains('demo-doc-1'));
      expect(q1['time_to_first_token_ms'], isA<int>());
      expect(q1['total_ms'], isA<int>());
      expect(q1['keywords_missing'], ['καλοκαιρ']); // the fake answer has no such word: reported, not hidden
      expect(q1['keywords_present_substring'], isFalse);
      final q5 = qs[4];
      expect(q5['outcome'], 'refused');
      expect(q5['retrieval']['gate_decision'], 'refuse');
      expect(q5['answer'], '');
      expect(q5['top4_ids'], isNotEmpty, reason: 'retrieval result is kept (diagnostics) even when the gate refused');
      expect(q5['keywords_present_substring'], isNull);
      final sum = j['summary'] as Map<String, dynamic>;
      expect(sum['answerable_total'], 3, reason: 'English is reported apart');
      expect(sum['not_found_total'], 1);
      expect(sum['not_found_refused'], 1);
      expect(sum['english']['answerable_total'], 1);
      expect(sum['english']['not_found_total'], 1);
      expect(sum['not_found_answered'], 0);
      expect(sum['answerable_answered'] + sum['answerable_refused'] + sum['errors'], 3);
      expect(sum['note'], contains('not a quality claim'));
    });

    test('informal Greek, Greeklish and English questions run the same real path and are recorded', () async {
      final c = await ready(connectivity: FakeConnectivity(NetworkType.none));
      await c.runSmokeTest();
      final qs = {for (final q in (readFile(c)['questions'] as List).cast<Map<String, dynamic>>()) q['id']: q};
      for (final id in ['q2', 'q3', 'q4']) {
        expect(qs[id]!['outcome'], 'answered', reason: id);
        expect(qs[id]!['gold_in_top4'], isTrue, reason: id);
        expect(qs[id]!['keywords_present_substring'], isTrue, reason: id);
      }
      expect(qs['q3']!['variant'], 'greeklish');
    });

    test('a long answer is truncated to 600 characters and says so', () async {
      final long = FakeLong();
      final c = await ready(runtime: long, connectivity: FakeConnectivity(NetworkType.none));
      await c.runSmokeTest();
      final q = (readFile(c)['questions'] as List).first as Map<String, dynamic>;
      expect((q['answer'] as String).length, smokeAnswerMaxChars);
      expect(q['answer_truncated'], isTrue);
    });

    test('a demo/stub composition is labelled STUB, not a phone measurement', () async {
      final c = await ready(onDevice: false, connectivity: FakeConnectivity(NetworkType.none));
      await c.runSmokeTest();
      expect(readFile(c)['label'], smokeLabelStub);
    });
  });

  group('offline label', () {
    test('every reading none: "offline answer proven"', () async {
      final conn = ScriptedConnectivity(NetworkType.none);
      final c = await ready(connectivity: conn);
      await c.runSmokeTest();
      final j = readFile(c);
      expect(j['network']['offline'], isTrue);
      expect(j['offline_label'], offlineProvenLabel);
      expect((j['network']['samples'] as List).toSet(), {'none'});
      expect(conn.calls, greaterThanOrEqualTo(8)); // before, after each of 6 questions, after the run
    });

    test('wifi at the start: NOT offline', () async {
      final c = await ready(connectivity: FakeConnectivity(NetworkType.wifi));
      await c.runSmokeTest();
      final j = readFile(c);
      expect(j['network']['offline'], isFalse);
      expect(j['offline_label'], notOfflineLabel);
    });

    test('mobile data that appears only mid-run (one reading) makes it NOT offline', () async {
      final conn = ScriptedConnectivity(NetworkType.none, first: [NetworkType.none, NetworkType.none, NetworkType.mobile]);
      final c = await ready(connectivity: conn);
      await c.runSmokeTest();
      expect(readFile(c)['network']['offline'], isFalse);
      expect(readFile(c)['offline_label'], notOfflineLabel);
    });

    test('a probe that cannot be read never proves offline', () {
      expect((NetworkWatch()..add(null)).offlineProven, isFalse);
      expect((NetworkWatch()..add(null)).label, networkUnknownLabel);
      expect((NetworkWatch()..add(NetworkType.none)..add(null)).offlineProven, isFalse);
      expect((NetworkWatch()..add(NetworkType.wifi)..add(null)).label, notOfflineLabel);
      expect(NetworkWatch().offlineProven, isFalse); // no reading at all
    });
  });

  group('failure paths', () {
    test('no question loader: unavailable, no file, no results', () async {
      final c = await ready(noQuestionLoader: true);
      await c.runSmokeTest();
      expect(c.smokeStatus, SmokeStatus.unavailable);
      expect(c.smokeProblemKey, 'smoke.unavailable');
      expect(c.smokeRecord, isNull);
      expect(external.listSync(), isEmpty);
    });

    test('an unreadable or malformed question list: visible message, no results', () async {
      final c = await ready(questions: () async => '{"questions": []}');
      await c.runSmokeTest();
      expect(c.smokeStatus, SmokeStatus.failed);
      expect(c.smokeProblemKey, 'smoke.noQuestions');
      expect(c.smokeRecord, isNull);
      expect(external.listSync(), isEmpty);
      expect(c.services.runtime.state, RuntimeState.loaded);
    });

    test('the model does not load: message, no invented results, the model is restored afterwards', () async {
      final rt = SmokeRuntime();
      final c = await ready(runtime: rt);
      rt.failNextLoads = 1;
      await c.runSmokeTest();
      expect(c.smokeStatus, SmokeStatus.unavailable);
      expect(c.smokeProblemKey, 'smoke.loadFailed');
      expect(c.smokeRecord, isNull);
      expect(c.smokeFilePath, isNull);
      expect(external.listSync(), isEmpty);
      expect(rt.state, RuntimeState.loaded);
      expect(c.phase, AppPhase.ready);
    });

    test('a throwing cancel() ends in failed, runtime reloaded, chat usable, run again works', () async {
      final rt = SmokeRuntime();
      final c = await ready(runtime: rt, connectivity: FakeConnectivity(NetworkType.none));
      rt.throwOnCancel = true;
      await c.runSmokeTest();
      expect(c.smokeStatus, SmokeStatus.failed);
      expect(c.smokeProblemKey, 'smoke.failed');
      expect(c.smokeRecord, isNull);
      expect(rt.state, RuntimeState.loaded);
      expect(c.phase, AppPhase.ready);
      await c.chat!.ask('Ποιος ο δάκος της ελιάς;');
      expect(c.chat!.messages.last.text, isNotEmpty);
      await c.runSmokeTest();
      expect(c.smokeStatus, SmokeStatus.done);
      expect(c.smokeProblemKey, isNull);
    });

    test('a generation that fails is recorded as an error row, not hidden and not invented', () async {
      final rt = SmokeRuntime();
      final c = await ready(runtime: rt, connectivity: FakeConnectivity(NetworkType.none));
      rt.failGenerate = true;
      await c.runSmokeTest();
      expect(c.smokeStatus, SmokeStatus.done);
      final j = readFile(c);
      final qs = (j['questions'] as List).cast<Map<String, dynamic>>();
      final answerable = qs.where((q) => q['expected_kind'] == 'answerable');
      expect(answerable.every((q) => q['outcome'] == 'error' && q['answer'] == '' && q['error_reason'] == 'model'), isTrue);
      expect(j['summary']['errors'], 3);
    });

    test('no external dir: result shown, file not written, message says so', () async {
      final services = demoServices(dir,
          loadSmokeQuestions: () async => demoQuestions);
      final c = AppController(services);
      await c.start();
      await c.acceptOnboarding();
      await c.startDownload();
      await c.runSmokeTest();
      expect(c.smokeStatus, SmokeStatus.done);
      expect(c.smokeRecord, isNotNull);
      expect(c.smokeFilePath, isNull);
      expect(c.smokeProblemKey, 'smoke.fileNotWritten');
    });
  });

  group('mutual exclusion', () {
    test('while the smoke test runs: probe, model change, a second smoke run and the composer are refused', () async {
      final rt = SmokeRuntime();
      final c = await ready(runtime: rt, connectivity: FakeConnectivity(NetworkType.none));
      final other = c.services.catalog.candidates.map((x) => x.id).firstWhere((id) => id != c.installedModelId);
      rt.gate = Completer<void>();
      final run = c.runSmokeTest();
      await _until(() => c.smokeStatus == SmokeStatus.running && rt.state == RuntimeState.loaded && c.chat!.busy);
      expect(c.heavyBusy, isTrue);
      await c.runSpeedProbe();
      expect(c.speedProbeStatus, SpeedProbeStatus.idle);
      await c.changeModel(other);
      expect(c.modelChangeStatus, ModelChangeStatus.idle);
      final loadsBefore = rt.loads;
      await c.runSmokeTest(); // returns at once
      expect(rt.loads, loadsBefore);
      rt.gate!.complete();
      await run;
      expect(c.smokeStatus, SmokeStatus.done);
      expect(c.heavyBusy, isFalse);
      expect(rt.state, RuntimeState.loaded);
    });

    test('while the speed probe runs the smoke test is refused', () async {
      final probeStub = _GatedProbe();
      final services = demoServices(dir,
          speedProbe: probeStub, externalDir: () async => external, loadSmokeQuestions: () async => demoQuestions);
      final c = AppController(services);
      await c.start();
      await c.acceptOnboarding();
      await c.startDownload();
      final gate = probeStub.gate = Completer<void>();
      final probe = c.runSpeedProbe();
      expect(c.speedProbeStatus, SpeedProbeStatus.running);
      await c.runSmokeTest();
      expect(c.smokeStatus, SmokeStatus.idle);
      gate.complete();
      await probe;
      expect(c.speedProbeStatus, SpeedProbeStatus.done);
    });

    test('status is never left "running" and the runtime is back after a mid-run failure', () async {
      final rt = SmokeRuntime();
      final c = await ready(runtime: rt);
      rt.throwOnCancel = true;
      await c.runSmokeTest();
      expect(c.smokeStatus, isNot(SmokeStatus.running));
      expect(c.heavyBusy, isFalse);
    });
  });

  group('review fixes', () {
    test('a keyword that is already in the question is ignored, not counted as found', () {
      final r = keywordCheck('Κλαδεύετε τον χειμώνα.', ['κλαδ', 'χειμων'], question: 'Πότε κλαδεύω την ελιά;');
      expect(r.ignored, ['κλαδ']);
      expect(r.found, ['χειμων']);
      expect(r.missing, isEmpty);
      final all = keywordCheck('Κλαδεύετε.', ['κλαδ'], question: 'Πότε κλαδεύω;');
      expect(all.found, isEmpty);
      expect(all.missing, isEmpty);
    });

    test('summary: English, in-sample rows and variants are reported apart from the headline', () {
      Map<String, Object?> row(String id, String variant, String kind, String outcome, {bool inSample = false, bool? gold}) => {
            'id': id,
            'variant': variant,
            'expected_kind': kind,
            'outcome': outcome,
            'in_sample': inSample,
            'gold_in_top4': gold,
            'keywords_present_substring': kind == 'answerable' && outcome == 'answered' ? true : null,
            'guard_flags': {'nonGreek': false, 'repetition': false, 'dump': false, 'noOverlap': false},
          };
      final sum = smokeSummary([
        row('a', 'el', 'answerable', 'answered', gold: true),
        row('b', 'greeklish', 'answerable', 'refused', gold: false),
        row('c', 'en', 'answerable', 'answered', gold: true),
        row('d', 'el', 'not_found', 'refused'),
        row('e', 'el_informal', 'not_found', 'answered', inSample: true),
        row('f', 'en', 'not_found', 'refused'),
      ], chunkCount: 64);
      expect(sum['answerable_total'], 2);
      expect(sum['answerable_answered'], 1);
      expect(sum['not_found_total'], 1);
      expect(sum['not_found_answered'], 0, reason: 'the in-sample answered row must not enter the headline');
      expect(sum['gold_in_top4'], '1/2');
      expect((sum['english'] as Map)['answerable_answered'], 1);
      expect((sum['english'] as Map)['not_found_refused'], 1);
      expect((sum['in_sample'] as List).single, containsPair('id', 'e'));
      expect((sum['per_variant'] as Map).keys, {'el', 'greeklish', 'en', 'el_informal'});
      expect(sum['answered_with_keywords_present_substring'], 1);
      expect((sum['gold_in_top4_chance'] as Map)['random_chance_per_question'], 4 / 64);
      expect(sum['note'], contains('NOT a correctness check'));
    });

    test('the file records sampler, prompt length, cold start, repeats and the TTFT caveat', () async {
      final c = await ready(connectivity: FakeConnectivity(NetworkType.none));
      await c.runSmokeTest();
      final j = readFile(c);
      expect(j['run_status'], 'complete');
      expect(j['sampler'], containsPair('temperature', 0.0));
      expect((j['sampler'] as Map).keys, containsAll(['top_p', 'top_k', 'seed', 'greedy', 'note']));
      expect(j['repeat_runs'], 1);
      expect(j['warmup_runs'], 0);
      expect(j['device_specs'], 'as read, unverified');
      expect(j.containsKey('is_emulator'), isTrue);
      expect(j['ttft_comparable_to_budget'], isFalse);
      expect(j['ttft_note'], allOf(contains('retrieval'), contains('cold start'), contains('NOT')));
      expect(j['index_chunks'], 4);
      expect(j['summary']['gold_in_top4_chance']['index_chunks'], 4);
      final qs = (j['questions'] as List).cast<Map<String, dynamic>>();
      expect(qs.first['cold_start'], isTrue);
      expect(qs.skip(1).every((q) => q['cold_start'] == false), isTrue);
      expect(qs.first['prompt_chars'], isA<int>());
      expect(qs[4]['prompt_chars'], isNull, reason: 'a refused question never reaches the model');
      expect(j['network']['sample_count'], 8);
      expect(j['network']['note'], allOf(contains('point-in-time'), contains('all 8')));
    });

    test('a question that never completes: timeout row, partial file, model restored, chat rebuilt', () async {
      final rt = SmokeRuntime();
      final c = await ready(runtime: rt, connectivity: FakeConnectivity(NetworkType.none));
      final oldChat = c.chat;
      c.smokeQuestionTimeout = const Duration(milliseconds: 300);
      rt.gate = Completer<void>(); // never completed by the test; cancel() ends it like a real runtime
      rt.breakLoadsOnGenerate = false;
      await c.runSmokeTest();
      expect(c.smokeStatus, SmokeStatus.done);
      expect(c.smokeProblemKey, 'smoke.timeout');
      final j = readFile(c);
      expect(j['run_status'], 'timeout/partial');
      expect(j['questions_run'], lessThan(j['questions_planned']));
      final last = (j['questions'] as List).last as Map<String, dynamic>;
      expect(last['outcome'], 'error');
      expect(last['error_reason'], 'timeout');
      expect(rt.state, RuntimeState.loaded);
      expect(c.phase, AppPhase.ready);
      expect(c.chat, isNot(same(oldChat)));
      expect(c.heavyBusy, isFalse);
    });

    test('Cancel stops the run, writes a PARTIAL file labelled cancelled/partial and restores the model', () async {
      final rt = SmokeRuntime();
      final c = await ready(runtime: rt, connectivity: FakeConnectivity(NetworkType.none));
      rt.gate = Completer<void>();
      final run = c.runSmokeTest();
      await _until(() => rt.generating);
      await c.cancelSmokeTest();
      await run;
      expect(c.smokeStatus, SmokeStatus.done);
      expect(c.smokeProblemKey, 'smoke.cancelled');
      final j = readFile(c);
      expect(j['run_status'], 'cancelled/partial');
      expect(j['questions_run'], 1);
      expect(((j['questions'] as List).first as Map)['outcome'], 'stopped');
      expect(rt.state, RuntimeState.loaded);
      expect(c.phase, AppPhase.ready);
      await c.cancelSmokeTest(); // not running: no effect
      expect(c.smokeStatus, SmokeStatus.done);
    });

    test('a failed restore after the run marks the run failed and says so in the record', () async {
      final rt = SmokeRuntime();
      final c = await ready(runtime: rt, connectivity: FakeConnectivity(NetworkType.none));
      c.smokeQuestionTimeout = const Duration(milliseconds: 300);
      rt.gate = Completer<void>();
      rt.breakLoadsOnGenerate = true; // the rebuild after the timeout cannot load the model
      await c.runSmokeTest();
      expect(c.phase, AppPhase.failed);
      expect(c.smokeStatus, SmokeStatus.failed);
      expect(c.smokeProblemKey, 'smoke.restoreFailed');
      expect(c.smokeRecord!['run_status'], 'restore_failed');
      expect(c.smokeRecord!['note'], contains('could not be restored'));
    });

    test('a second tap while the questions are still loading is ignored', () async {
      final gate = Completer<String>();
      var calls = 0;
      final c = await ready(connectivity: FakeConnectivity(NetworkType.none), questions: () {
        calls++;
        return gate.future;
      });
      final first = c.runSmokeTest();
      expect(c.smokeStatus, SmokeStatus.running);
      await c.runSmokeTest();
      expect(calls, 1);
      gate.complete(demoQuestions);
      await first;
      expect(c.smokeStatus, SmokeStatus.done);
    });

    test('a chat answer still streaming when the test starts is stopped and awaited first', () async {
      final rt = SmokeRuntime();
      final c = await ready(runtime: rt, connectivity: FakeConnectivity(NetworkType.none));
      rt.gate = Completer<void>();
      final ask = c.chat!.ask('Ποιος ο δάκος της ελιάς;');
      await _until(() => rt.generating);
      final run = c.runSmokeTest();
      await ask;
      rt.gate = null;
      await run;
      expect(c.smokeStatus, SmokeStatus.done);
      expect(readFile(c)['run_status'], 'complete');
    });

    test('deleteAllData is refused while the smoke test runs', () async {
      final rt = SmokeRuntime();
      final c = await ready(runtime: rt, connectivity: FakeConnectivity(NetworkType.none));
      rt.gate = Completer<void>();
      final run = c.runSmokeTest();
      await _until(() => rt.generating);
      await c.deleteAllData();
      expect(c.phase, AppPhase.ready);
      expect(c.installedModelId, isNotNull);
      rt.gate!.complete();
      await run;
      expect(c.smokeStatus, SmokeStatus.done);
    });

    test('a question without source_overlap is rejected', () {
      const bad = '{"questions":[{"id":"a","variant":"el","text":"x","expected_kind":"not_found"}]}';
      expect(() => parseSmokeQuestions(bad), throwsFormatException);
    });
  });

  test('smoke strings exist in Greek and English', () {
    for (final k in [
      'settings.smoke.run', 'settings.smoke.running', 'settings.smoke.hint', 'settings.smoke.summary', 'settings.smoke.label',
      'settings.smoke.offline', 'settings.smoke.file', 'smoke.unavailable', 'smoke.noQuestions', 'smoke.loadFailed', 'smoke.failed',
      'smoke.fileNotWritten', 'settings.smoke.cancel', 'smoke.cancelled', 'smoke.timeout', 'smoke.restoreFailed',
    ]) {
      expect(Strings.greekKeys, contains(k));
      expect(Strings.englishKeys, contains(k));
    }
    expect(const Strings(AppLang.en).t('settings.smoke.hint', {'n': 12}), allOf(contains('airplane mode'), contains('all 12'), contains('point-in-time')));
  });
}

class FakeLong extends SmokeRuntime {
  @override
  Stream<String> generate(GenerationRequest request) async* {
    yield 'α' * 900;
  }
}

class _GatedProbe implements SpeedProbe {
  Completer<void>? gate;
  @override
  Future<SpeedProbeResult> run({Duration timeout = const Duration(seconds: 10)}) async {
    await gate?.future;
    return const SpeedProbeResult(decodeTps: 12, loadSeconds: 1.5);
  }
}

Future<void> _until(bool Function() ok) async {
  final end = DateTime.now().add(const Duration(seconds: 10));
  while (!ok()) {
    if (DateTime.now().isAfter(end)) fail('condition not reached');
    await Future<void>.delayed(const Duration(milliseconds: 5));
  }
}
