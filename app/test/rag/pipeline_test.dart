import 'package:edge_llm_app/rag/bm25.dart';
import 'package:edge_llm_app/rag/bundle.dart';
import 'package:edge_llm_app/rag/dense.dart';
import 'package:edge_llm_app/rag/gate.dart';
import 'package:edge_llm_app/rag/normalize.dart';
import 'package:edge_llm_app/rag/pipeline.dart';
import 'package:flutter_test/flutter_test.dart';

const texts = [
  'Ο δάκος της ελιάς προσβάλλει τους καρπούς το καλοκαίρι.',
  'Ο ψεκασμός της ελιάς γίνεται με κατάλληλο σκεύασμα.',
  'Το σιτάρι σπέρνεται τον Νοέμβριο.',
  'psekasmos elias me hali',
  'Olive fly control in summer.',
];

// Toy embedder: one axis per topic keyword, so retrieval is deterministic without a model.
const topics = ['δακ', 'ψεκασ', 'σιταρ', 'psekasmos', 'olive'];

Future<List<List<double>>> embed(List<String> qs) async => [
      for (final q in qs)
        [for (final t in topics) normalize(q).contains(t) ? 1.0 : 0.0],
    ];

Future<Bundle> makeBundle() async {
  final chunks = [for (var i = 0; i < texts.length; i++) Chunk(docId: 'd', index: i, start: 0, end: texts[i].length, text: texts[i])];
  // hand-set one-hot rows, one axis per topic
  final dense = DenseIndex.fromVectors([
    for (var i = 0; i < 5; i++) [for (var j = 0; j < 5; j++) i == j ? 1.0 : 0.0],
  ]);
  final m = Manifest(
      bundleVersion: 1, embedderId: 'e', embedderRevision: 'r', normaliserVersion: 'normalize-v1',
      corpusFingerprint: corpusFingerprint(chunks), denseDtype: 'fp32', nChunks: 5, dim: 5);
  return Bundle(m, chunks, Bm25Index.build(texts), dense);
}

void main() {
  test('Greek query retrieves the right chunk and generator output passes guards', () async {
    final p = RagPipeline(await makeBundle(), embed,
        generator: (q, passages) async => 'Ο δάκος της ελιάς προσβάλλει τους καρπούς το καλοκαίρι.');
    final r = await p.run('Ποιος ο δάκος της ελιάς;');
    expect(r.notFound, isFalse);
    expect(r.hits.first.index, 0);
    expect(r.queryNormalised, 'ποιοσ ο δακοσ τησ ελιασ;');
    expect(r.guardFlags['no_context_overlap'], isFalse);
    expect(r.guardFlags['non_greek'], isFalse);
    expect(r.gate['calibrated'], isFalse);
    expect(r.gate['status'], 'placeholder'); // bundle without a gate block keeps the old 0.3 cosine rule
    expect(r.gate['score_name'], 'cosine');
    expect(r.gate['threshold'], 0.3);
  });

  test('English query', () async {
    final r = await RagPipeline(await makeBundle(), embed).run('olive fly');
    expect(r.hits.first.index, 4);
    expect(r.answer, isNull);
  });

  test('Greeklish without a transform finds the Greeklish chunk; with transform to Greek, both variants fuse', () async {
    final bundle = await makeBundle();
    final plain = await RagPipeline(bundle, embed).run('psekasmos elias');
    expect(plain.hits.first.index, 3);
    final seen = <String>[];
    final p = RagPipeline(bundle, embed, queryTransform: (q) async {
      seen.add(q);
      return [q, 'ψεκασμος ελιας', 'ψεκασμος ελιας', ' '];
    });
    final r = await p.run('psekasmos elias');
    expect(seen, ['psekasmos elias']);
    expect(r.queryVariants, ['psekasmos elias', 'ψεκασμος ελιας']);
    expect(r.hits.map((h) => h.index), containsAll([1, 3]));
  });

  test('generator receives the ORIGINAL question, not the variant', () async {
    String? got;
    final p = RagPipeline(await makeBundle(), embed,
        queryTransform: (q) async => ['ψεκασμος ελιας'],
        generator: (q, passages) async {
          got = q;
          return 'x';
        });
    await p.run('psekasmos elias');
    expect(got, 'psekasmos elias');
  });

  test('not-found gate refuses below threshold and skips the generator', () async {
    var called = false;
    final p = RagPipeline(await makeBundle(), embed, generator: (q, ps) async {
      called = true;
      return 'x';
    });
    final r = await p.run('τίποτα άσχετο');
    expect(r.notFound, isTrue);
    expect(r.hits, isEmpty);
    expect(called, isFalse);
  });

  test('guard flags fire for repetition, non-Greek and no overlap', () async {
    final p = RagPipeline(await makeBundle(), embed, generator: (q, ps) async => 'το φυτό ' * 12);
    final r = await p.run('δακ ελιας');
    expect(r.guardFlags['degenerate_repetition'], isTrue);
    expect(r.guardFlags['no_context_overlap'], isTrue);
    final en = await RagPipeline(await makeBundle(), embed, generator: (q, ps) async => 'Spray early in the morning.').run('olive fly');
    expect(en.guardFlags['non_greek'], isTrue);
  });

  test('margin gate: score, status and threshold come from the gate config; below threshold refuses', () async {
    final cfg = GateConfig(score: scoreMargin, threshold: 0.4, status: statusProvisional, resultsFile: 'r.json', n: 3, calibrationCorpus: 'INVENTED');
    final p = RagPipeline(await makeBundle(), embed, gate: cfg);
    final ok = await p.run('olive fly');
    expect(ok.notFound, isFalse);
    expect(ok.gate['score_name'], 'margin');
    expect(ok.gate['score'] as double, closeTo(1.0, 1e-9));
    expect(ok.gate['status'], 'provisional_synthetic');
    expect(ok.gate['calibrated'], isFalse);
    expect(ok.gate.containsKey('min_dense_score'), isFalse);
    expect(p.settings()['gate_status'], 'provisional_synthetic');
    final no = await p.run('τίποτα άσχετο'); // no topic word: all cosines 0, margin 0
    expect(no.notFound, isTrue);
    expect(no.gate['score'] as double, closeTo(0.0, 1e-9));
    // A threshold outside the sane range (margin < 0.5) is refused at construction (was: margin 1.5 refused everything).
    expect(() => GateConfig(score: scoreMargin, threshold: 1.5, status: statusProvisional), throwsA(isA<GateConfigError>()));
  });

  test('the bundle manifest gate block is used unless a gate is passed explicitly', () async {
    final b = await makeBundle();
    final m = b.manifest;
    final withGate = Bundle(
        Manifest(
            bundleVersion: m.bundleVersion, embedderId: m.embedderId, embedderRevision: m.embedderRevision,
            normaliserVersion: m.normaliserVersion, corpusFingerprint: m.corpusFingerprint, denseDtype: m.denseDtype,
            nChunks: m.nChunks, dim: m.dim,
            gate: GateConfig(score: scoreMargin, threshold: 0.25, status: statusProvisional, corpusFingerprint: m.corpusFingerprint)),
        b.chunks, b.bm25, b.dense);
    expect(RagPipeline(withGate, embed).gate.score, 'margin');
    expect(RagPipeline(withGate, embed).gateFallback, isNull);
    expect(RagPipeline(withGate, embed, minDenseScore: 0.4).gate.status, 'placeholder'); // legacy override
    expect(RagPipeline(b, embed).gate.threshold, 0.3);
  });

  test('a gate block for another index (or without a fingerprint) falls back to the placeholder and says so', () async {
    final b = await makeBundle();
    final m = b.manifest;
    Bundle withBlock(GateConfig g) => Bundle(
        Manifest(
            bundleVersion: m.bundleVersion, embedderId: m.embedderId, embedderRevision: m.embedderRevision,
            normaliserVersion: m.normaliserVersion, corpusFingerprint: m.corpusFingerprint, denseDtype: m.denseDtype,
            nChunks: m.nChunks, dim: m.dim, gate: g),
        b.chunks, b.bm25, b.dense);
    final other = RagPipeline(withBlock(GateConfig(score: scoreMargin, threshold: 0.25, status: statusProvisional, corpusFingerprint: 'ef' * 32)), embed);
    expect(other.gate.score, 'cosine');
    expect(other.gate.threshold, 0.3);
    expect(other.gate.status, 'placeholder');
    expect(other.gateFallback, fallbackFingerprintMismatch);
    expect((await other.run('olive fly')).gate['fallback'], fallbackFingerprintMismatch);
    expect(other.settings()['gate_fallback'], fallbackFingerprintMismatch);
    final missing = RagPipeline(withBlock(GateConfig(score: scoreMargin, threshold: 0.25, status: statusProvisional)), embed);
    expect(missing.gateFallback, fallbackFingerprintMissing);
    expect(missing.gate.threshold, 0.3);
  });
}
