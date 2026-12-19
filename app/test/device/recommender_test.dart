// All numbers here are SYNTHETIC (fixtures/catalog_synthetic.json); nothing is
// a measurement or a phone result. Tests are offline.
import 'dart:convert';
import 'dart:io';

import 'package:edge_llm_app/device/device_info.dart';
import 'package:edge_llm_app/device/recommender.dart' hide Evaluation;
import 'package:edge_llm_app/device/recommender.dart' as rc show Evaluation;
import 'package:flutter_test/flutter_test.dart';

DeviceInfo dev(double ram, {double storage = 50}) => DeviceInfo(
  ramGb: ram,
  freeStorageGb: storage,
  soc: 'synthetic-soc Ελλάδα',
  osVersion: 'Android 14',
);

void main() {
  late CandidateCatalog catalog;
  late Recommender rec;

  setUp(() {
    catalog = CandidateCatalog.fromJsonString(
      File('test/device/fixtures/catalog_synthetic.json').readAsStringSync(),
    );
    rec = Recommender(catalog);
  });

  test('catalog is flagged synthetic and parsed', () {
    expect(catalog.synthetic, isTrue);
    expect(catalog.candidates.length, 5);
    expect(catalog.candidates.first.name, contains('Ελληνικό'));
  });

  test('probe fakes return injected values', () async {
    final d = await FakeDeviceProbe(dev(8)).readDeviceInfo();
    expect(d.ramGb, 8);
    final s = await FakeSpeedProbe(
      const SpeedProbeResult(decodeTps: 12, loadSeconds: 1.5),
    ).run();
    expect(s.decodeTps, 12);
  });

  test('8 GB device: largest feasible and scored candidate is chosen', () {
    final r = rec.recommend(dev(8));
    expect(r.feasible, isTrue);
    expect(r.tier!.name, 'B');
    // big-3b fails decode, huge-7b extrapolates; the unscored one ranks below scored ones.
    expect(r.chosen!.name, 'mid-ellinika');
    expect(r.downloadLabel, '1.4 GB download');
  });

  test('candidate without quality is feasible but flagged, and selectable with a warning', () {
    final r = rec.recommend(dev(8));
    final e = r.evaluations.firstWhere((e) => e.candidate.quality == null);
    expect(e.unscored, isTrue);
    expect(e.feasible, isTrue);
    expect(r.heuristic, isFalse); // a scored candidate won
    final o = r.override('unscored-1p5b-Q4');
    expect(o.allowed, isTrue);
    expect(o.warnings.join(), contains('no quality score'));
  });

  group('no candidate has a quality score (first run without evidence)', () {
    late Recommender bare;
    setUp(() {
      final j = jsonDecode(File('test/device/fixtures/catalog_synthetic.json').readAsStringSync())
          as Map<String, dynamic>;
      for (final c in j['candidates'] as List) {
        (c as Map<String, dynamic>).remove('quality');
      }
      bare = Recommender(CandidateCatalog.fromJsonString(jsonEncode(j)));
    });

    test('recommends the largest that fits, labelled as a heuristic, no crash', () {
      final r = bare.recommend(dev(8));
      expect(r.feasible, isTrue);
      expect(r.heuristic, isTrue);
      expect(r.chosen!.name, 'mid-ellinika'); // big-3b fails decode, huge-7b extrapolates
      expect(r.evaluations.every((e) => e.unscored), isTrue);
    });

    test('every unscored candidate can still be overridden, with the warning', () {
      final r = bare.recommend(dev(8));
      for (final e in r.evaluations) {
        final o = r.override(e.candidate.id);
        expect(o.allowed, isTrue);
        expect(o.warnings.join(), contains('no quality score'));
      }
    });

    test('refuses nothing silently: a device that fits nothing says why', () {
      final r = bare.recommend(dev(8), budget: const Budget(minDecodeTps: 100));
      expect(r.feasible, isFalse);
      expect(r.reason, contains('not feasible'));
    });
  });

  test('4 GB device (3.7 GB reported) picks tier A and the small model', () {
    final r = rec.recommend(dev(3.7));
    expect(r.tier!.name, 'A');
    expect(r.chosen!.name, startsWith('tiny-el'));
  });

  test('device below every tier: explicit not feasible, no transfer', () {
    final r = rec.recommend(dev(2));
    expect(r.feasible, isFalse);
    expect(r.chosen, isNull);
    expect(r.reason, startsWith('not feasible'));
  });

  test('nothing fits: explicit not feasible with reasons', () {
    final r = rec.recommend(dev(8), budget: const Budget(minDecodeTps: 100));
    expect(r.feasible, isFalse);
    expect(r.reason, contains('not feasible'));
    expect(r.evaluations.every((e) => e.failures.isNotEmpty), isTrue);
  });

  test('low free storage rejects a candidate (needs 2x download)', () {
    final r = rec.recommend(dev(8, storage: 2.5));
    // mid needs 2.8 GB free, tiny needs 1.4 GB.
    expect(r.chosen!.name, startsWith('tiny-el'));
  });

  test('limits are inclusive: AT the limit passes, just beyond fails', () {
    final base = rec.recommend(dev(8));
    final e = base.evaluations.firstWhere(
      (e) => e.candidate.id == 'mid-ellinika-Q4',
    );
    final atDecode = rec.recommend(
      dev(8),
      budget: Budget(minDecodeTps: e.decodeTps!),
    );
    expect(atDecode.chosen!.name, 'mid-ellinika');
    final pastDecode = rec.recommend(
      dev(8),
      budget: Budget(minDecodeTps: e.decodeTps! + 1e-9),
    );
    expect(pastDecode.chosen!.name, isNot('mid-ellinika'));

    final atTtft = rec.recommend(dev(8), budget: Budget(ttftP50S: e.ttftP50S!));
    expect(atTtft.chosen!.name, 'mid-ellinika');
    final pastTtft = rec.recommend(
      dev(8),
      budget: Budget(ttftP50S: e.ttftP50S! - 1e-9),
    );
    expect(pastTtft.chosen!.name, isNot('mid-ellinika'));
  });

  test('safety margin shrinks the choice; < 1.0 is rejected', () {
    expect(
      rec.recommend(dev(8), safetyMargin: 1.5).chosen!.name,
      startsWith('tiny-el'),
    );
    expect(() => rec.recommend(dev(8), safetyMargin: 0.9), throwsArgumentError);
  });

  test('thin headroom is flagged uncertain; comfortable one is not', () {
    final thin = rec.recommend(dev(8)); // decode 8.33 vs 8 -> ~4%
    expect(thin.uncertain, isTrue);
    expect(thin.tightestBudget, 'decode');
    expect(thin.note, contains('verify with a measured run'));
    final ok = rec.recommend(dev(8), safetyMargin: 1.0);
    expect(ok.chosen!.name, 'mid-ellinika');
    expect(ok.uncertain, isFalse);
    final strict = rec.recommend(dev(8), safetyMargin: 1.0, uncertaintyPct: 40);
    expect(strict.uncertain, isTrue);
  });

  test('extrapolation is rejected unless allowed', () {
    final r = rec.recommend(dev(16));
    final huge = r.evaluations.firstWhere((e) => e.candidate.name == 'huge-7b');
    expect(huge.failures.join(), contains('extrapolation'));
    final allowed = rec.recommend(dev(16), allowExtrapolation: true);
    final h2 = allowed.evaluations.firstWhere(
      (e) => e.candidate.name == 'huge-7b',
    );
    expect(h2.failures.join(), isNot(contains('extrapolation')));
  });

  test('user override: allowed for scored candidate, warnings are shown', () {
    final r = rec.recommend(dev(8));
    final o = r.override('big-3b-Q4');
    expect(o.allowed, isTrue);
    expect(o.warnings.join(), contains('decode'));
    expect(r.override('nope').allowed, isFalse);
  });

  test('RAM budget uses 40% of device RAM', () {
    final r = rec.recommend(dev(8), budget: const Budget(ramFraction: 0.1));
    expect(r.feasible, isFalse);
    expect(r.evaluations.first.failures.join(), contains('RAM'));
  });

  test('estimateRamGb matches the Python formula', () {
    final c = catalog.candidates[1]; // 2B, 18 layers, 4 kv heads, 128 dim
    final kv = 2 * 18 * 4 * 128 * 4096 * 16 / 8;
    final w = 2e9 * 4.5 / 8;
    expect(estimateRamGb(c, 4096), closeTo((w + kv) / 1e9 + 0.5, 1e-9));
  });

  group('RAM estimate vs real file size (shipped catalog, no scores)', () {
    late CandidateCatalog real;
    late Recommender rr;
    setUpAll(() {
      real = CandidateCatalog.fromJsonString(File('assets/catalog.json').readAsStringSync());
      rr = Recommender(real);
    });
    Candidate byName(String n) => real.candidates.firstWhere((c) => c.name == n);
    rc.Evaluation ev(String n, double ram) =>
        rr.recommend(dev(ram)).evaluations.firstWhere((e) => e.candidate.name == n);

    test('shipped catalog carries no invented quality and a real size per entry', () {
      expect(real.candidates.every((c) => c.quality == null), isTrue);
      expect(real.candidates.every((c) => c.sizeBytes != null && c.sizeBytes! > 0), isTrue);
    });

    test('estimate is never below the download size, for every candidate and ctx', () {
      for (final c in real.candidates) {
        for (final ctx in [512, 4096, 8192]) {
          expect(estimateRamGb(c, ctx), greaterThanOrEqualTo(c.sizeBytes! / 1e9), reason: '${c.id} ctx $ctx');
        }
      }
    });

    test('Gemma E2B/E4B use the file size (per-layer embeddings), not params x bpw', () {
      expect(estimateRamGb(byName('gemma-4-E2B-it'), 4096), greaterThan(3.1 + 0.5));
      expect(estimateRamGb(byName('gemma-4-E4B-it'), 4096), greaterThan(4.9 + 0.5));
    });

    test('Gemma E2B on 4/6/8/12 GB devices: RAM refused until 12 GB', () {
      for (final ram in [4.0, 6.0, 8.0]) {
        expect(ev('gemma-4-E2B-it', ram).failures.join(), contains('RAM'), reason: '$ram GB');
      }
      expect(ev('gemma-4-E2B-it', 12).failures.join(), isNot(contains('RAM')));
    });

    test('Gemma E4B is refused on RAM on 4/6/8/12 GB devices', () {
      for (final ram in [4.0, 6.0, 8.0, 12.0]) {
        final e = ev('gemma-4-E4B-it', ram);
        expect(e.feasible, isFalse, reason: '$ram GB');
        expect(e.failures.join(), contains('RAM'), reason: '$ram GB');
      }
    });

    test('Qwen3 estimates stay close to the old params-based number; decisions unchanged', () {
      for (final n in ['Qwen3-0.6B', 'Qwen3-1.7B', 'Qwen3-4B', 'Qwen3-8B']) {
        final c = byName(n);
        final old = Candidate(
          name: c.name, quant: c.quant, paramsB: c.paramsB, bitsPerWeight: c.bitsPerWeight,
          nLayers: c.nLayers, nKvHeads: c.nKvHeads, headDim: c.headDim,
        );
        final delta = estimateRamGb(c, 4096) - estimateRamGb(old, 4096);
        expect(delta, inInclusiveRange(0, 0.25), reason: n);
        // Same RAM accept/refuse decision as the old params-based estimate on every device size.
        for (final ram in [4.0, 6.0, 8.0, 12.0]) {
          final limit = 0.40 * ram;
          expect(estimateRamGb(c, 4096, safetyMargin: 1.2) <= limit, estimateRamGb(old, 4096, safetyMargin: 1.2) <= limit,
              reason: '$n on $ram GB');
        }
      }
      expect(ev('Qwen3-8B', 12).failures.join(), contains('extrapolation'));
    });

    test('tier envelope is not widened: out-of-range models keep warning', () {
      for (final n in ['Qwen3-8B', 'Llama-Krikri-8B-Instruct']) {
        expect(ev(n, 12).failures.join(), contains('extrapolation'), reason: n);
      }
      for (final t in real.tiers) {
        expect(t.envelope['params_b'], [0.5, 4.0]);
      }
    });

    test('first run with the shipped catalog (no scores): heuristic pick, never a dead end', () {
      for (final ram in [4.0, 6.0, 8.0, 12.0]) {
        final r = rr.recommend(dev(ram));
        if (r.feasible) {
          expect(r.heuristic, isTrue, reason: '$ram GB');
          expect(r.override(r.chosen!.id).allowed, isTrue);
        }
      }
    });
  });
}
