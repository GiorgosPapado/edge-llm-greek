// Pins the not-found gate: conformance with the Python reference (tests/fixtures/conformance/gate.json), config
// status semantics (accepted and rejected), and that the committed bundled index carries the provisional S2 block.
// Needs nothing (pure Dart + the committed asset files). Run: flutter test test/rag/gate_test.dart
import 'dart:convert';
import 'dart:io';

import 'package:crypto/crypto.dart';
import 'package:edge_llm_app/rag/bundle.dart';
import 'package:edge_llm_app/rag/gate.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  final fx = jsonDecode(File('../tests/fixtures/conformance/gate.json').readAsStringSync()) as Map<String, dynamic>;
  final configs = {
    for (final e in (fx['configs'] as Map<String, dynamic>).entries) e.key: GateConfig.fromJson(e.value as Map<String, dynamic>),
  };
  final cases = (fx['cases'] as List).cast<Map<String, dynamic>>();

  List<List<double>> variants(Map<String, dynamic> c) => [
        for (final v in c['variants'] as List) [for (final x in v as List) (x as num).toDouble()],
      ];

  test('conformance: configs parse to the same score kind, status and threshold', () {
    expect(configs['placeholder_cosine']!.status, statusPlaceholder);
    expect(configs['provisional_margin']!.score, scoreMargin);
    expect(configs['provisional_margin']!.status, statusProvisional);
    expect(configs['provisional_margin']!.calibrated, isFalse);
  });

  test('conformance: S1/S2/S3 over variants equal Python (1e-9), Greek, informal Greek, English, Greeklish', () {
    expect(cases.map((c) => c['name'] as String), containsAll(['el_in_corpus', 'en_off_topic', 'greeklish_two_variants_second_wins']));
    expect(cases.any((c) => (c['name'] as String).contains('ποια_η_πρωτευουσα_τησ_γαλλιασ')), isTrue);
    for (final c in cases) {
      final v = variants(c);
      for (final (key, fn) in <(String, double? Function(List<double>))>[('s1', bestCosine), ('s2', margin), ('s3', zscore)]) {
        final got = bestOverVariants([for (final x in v) fn(x)]);
        final want = (c[key] as num?)?.toDouble();
        if (want == null) {
          expect(got, isNull, reason: '${c['name']} $key');
        } else {
          expect(got, isNotNull, reason: '${c['name']} $key');
          expect(got!, closeTo(want, 1e-9), reason: '${c['name']} $key');
        }
      }
    }
  });

  test('conformance: gate decisions equal Python for every config and case', () {
    for (final c in cases) {
      final want = c['refuses'] as Map<String, dynamic>;
      expect(want.keys.toSet(), configs.keys.toSet());
      for (final e in configs.entries) {
        final score = e.value.scoreOf(variants(c));
        expect(refuses(score, e.value.threshold), want[e.key], reason: '${c['name']} / ${e.key}');
      }
    }
  });

  group('status semantics', () {
    final accepted = <Map<String, dynamic>>[
      {'score': 'margin', 'threshold': 0.02, 'status': 'provisional_synthetic', 'results_file': 'r.json', 'calibration_corpus': 'INVENTED'},
      {
        'score': 'cosine', 'threshold': 0.5, 'status': 'calibrated', 'results_file': 'results/real.json',
        'calibration_corpus': 'real Greek sources', 'results_sha256': 'ab' * 32, 'n_clusters': 120, 'corpus_fingerprint': 'cd' * 32,
      },
      {'score': 'margin', 'threshold': 0.0001, 'status': 'placeholder'}, // bounds: margin 0 < t < 0.5
      {'score': 'margin', 'threshold': 0.499, 'status': 'placeholder'},
      {'score': 'cosine', 'threshold': 1.0, 'status': 'placeholder'}, // cosine 0 < t <= 1
      {'score': 'cosine', 'threshold': 0.0001, 'status': 'placeholder'},
      {'score': 'cosine', 'threshold': 0.3, 'status': 'placeholder'},
    ];
    final rejected = <Map<String, dynamic>>[
      {'score': 'margin', 'threshold': 0.2, 'status': 'calibrated'},
      {'score': 'margin', 'threshold': 0.2, 'status': 'calibrated', 'results_file': 'r.json'},
      {'score': 'margin', 'threshold': 0.2, 'status': 'calibrated', 'results_file': 'r.json', 'calibration_corpus': 'INVENTED'},
      {'score': 'margin', 'threshold': 0.2, 'status': 'calibrated', 'results_file': 'r.json', 'calibration_corpus': 'synthetic passages'},
      {'score': 'margin', 'threshold': 0.2, 'status': 'done'},
      {'score': 'zscore', 'threshold': 0.2, 'status': 'placeholder'},
      {'score': 'margin', 'status': 'placeholder'},
      {'score': 'cosine', 'threshold': 0.5, 'status': 'calibrated', 'results_file': 'r.json', 'calibration_corpus': 'real'}, // no sha
      {'score': 'cosine', 'threshold': 0.5, 'status': 'calibrated', 'results_file': 'r.json', 'calibration_corpus': 'real', 'results_sha256': 'xyz'},
      {'score': 'cosine', 'threshold': 0.5, 'status': 'calibrated', 'results_file': 'r.json', 'calibration_corpus': 'real', 'results_sha256': 'AB' * 32},
      {'score': 'margin', 'threshold': 0.2, 'status': 'placeholder', 'corpus_fingerprint': 'not-hex'},
      {'score': 'margin', 'threshold': 0.0, 'status': 'placeholder'}, // bounds
      {'score': 'margin', 'threshold': 0.5, 'status': 'placeholder'},
      {'score': 'margin', 'threshold': 1.5, 'status': 'placeholder'},
      {'score': 'margin', 'threshold': -0.01, 'status': 'placeholder'},
      {'score': 'cosine', 'threshold': 0.0, 'status': 'placeholder'},
      {'score': 'cosine', 'threshold': 1.01, 'status': 'placeholder'},
      // wrong JSON types must raise GateConfigError, not TypeError
      {'score': 'margin', 'threshold': 0.2, 'status': 'provisional_synthetic', 'results_file': 5},
      {'score': 'margin', 'threshold': 0.2, 'status': 'provisional_synthetic', 'calibration_corpus': ['x']},
      {'score': 'margin', 'threshold': 0.2, 'status': 'provisional_synthetic', 'n': 'many'},
      {'score': 'margin', 'threshold': 0.2, 'status': 'provisional_synthetic', 'n_clusters': 1.5},
      {'score': 'margin', 'threshold': 0.2, 'status': 'provisional_synthetic', 'corpus_fingerprint': 7},
      {'score': 'margin', 'threshold': 0.2, 'status': 'calibrated', 'results_file': 'r.json', 'calibration_corpus': 'real', 'results_sha256': 7},
    ];
    for (final j in accepted) {
      test('accepted ${j['status']}', () => expect(GateConfig.fromJson(j).calibrated, j['status'] == 'calibrated'));
    }
    for (final j in rejected) {
      test('rejected $j', () => expect(() => GateConfig.fromJson(j), throwsA(isA<GateConfigError>())));
    }
  });

  test('refuses boundaries: equal passes, null refuses', () {
    expect(refuses(null, 0.3), isTrue);
    expect(refuses(0.29, 0.3), isTrue);
    expect(refuses(0.3, 0.3), isFalse);
  });

  test('the committed bundled index carries the provisional S2 block from the committed study', () {
    final m = jsonDecode(File('assets/index/manifest.json').readAsStringSync()) as Map<String, dynamic>;
    final study = jsonDecode(File('../results/rag/gate_calibration.json').readAsStringSync()) as Map<String, dynamic>;
    final want = ((((study['results'] as Map)['pre_test'] as Map)['dev'] as Map)['operating_points'] as Map)['S2'] as Map;
    final b = loadBundleDir(Directory('assets/index'), embedderId: m['embedder_id'] as String, embedderRevision: m['embedder_revision'] as String);
    final g = b.manifest.gate!;
    expect(g.score, scoreMargin);
    expect(g.status, statusProvisional);
    expect(g.threshold, (want['threshold'] as num).toDouble());
    expect(g.calibrationCorpus, 'INVENTED');
    expect(g.resultsFile, 'results/rag/gate_calibration.json');
    expect(g.corpusFingerprint, b.manifest.corpusFingerprint);
    expect(g.nClusters, 57);
    expect(g.n, 330);
    expect(g.resultsSha256, sha256.convert(File('../results/rag/gate_calibration.json').readAsBytesSync()).toString(),
        reason: 'results file changed: run python tools/build_app_assets.py gate');
  });

  test('conformance: resolveBundleGate equals Python (fallback to the placeholder on a missing/different fingerprint)', () {
    final resolve = (fx['resolve'] as List).cast<Map<String, dynamic>>();
    expect(resolve.map((c) => c['name']), containsAll(['no_block', 'matching', 'mismatch', 'missing_fingerprint']));
    for (final c in resolve) {
      final raw = c['block'] as Map<String, dynamic>?;
      final (g, why) = resolveBundleGate(raw == null ? null : GateConfig.fromJson(raw), c['bundle_fingerprint'] as String);
      expect((g.score, g.threshold, g.status, why), (c['score'], (c['threshold'] as num).toDouble(), c['status'], c['fallback']), reason: '${c['name']}');
    }
  });

  test('a bundle with an invalid gate block is refused (BundleMismatch), not silently downgraded', () {
    final m = jsonDecode(File('assets/index/manifest.json').readAsStringSync()) as Map<String, dynamic>;
    m['gate'] = {'score': 'margin', 'threshold': 0.2, 'status': 'calibrated'};
    expect(
      () => loadBundleFromParts(
          manifestJson: m, chunksJson: const [], bm25Json: const {}, matrix: File('assets/index/vectors.bin').readAsBytesSync(),
          embedderId: m['embedder_id'] as String, embedderRevision: m['embedder_revision'] as String),
      throwsA(isA<BundleMismatch>().having((e) => e.message, 'message', contains('gate'))),
    );
  });

  for (final bad in <Object>[
    {'score': 'margin', 'threshold': 0.2, 'status': 'provisional_synthetic', 'results_file': 5},
    {'score': 'margin', 'threshold': 0.2, 'status': 'provisional_synthetic', 'n': 'x'},
    {'score': 'margin', 'threshold': 9.0, 'status': 'placeholder'},
    'not an object',
    [1, 2],
  ]) {
    test('a malformed gate block ($bad) becomes BundleMismatch, never a TypeError', () {
      final m = jsonDecode(File('assets/index/manifest.json').readAsStringSync()) as Map<String, dynamic>;
      m['gate'] = bad;
      expect(
        () => loadBundleFromParts(
            manifestJson: m, chunksJson: const [], bm25Json: const {}, matrix: File('assets/index/vectors.bin').readAsBytesSync(),
            embedderId: m['embedder_id'] as String, embedderRevision: m['embedder_revision'] as String),
        throwsA(isA<BundleMismatch>().having((e) => e.message, 'message', contains('gate'))),
      );
    });
  }
}
