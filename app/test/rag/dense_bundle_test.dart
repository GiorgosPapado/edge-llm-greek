import 'dart:typed_data';

import 'package:edge_llm_app/rag/bm25.dart';
import 'package:edge_llm_app/rag/bundle.dart';
import 'package:edge_llm_app/rag/dense.dart';
import 'package:flutter_test/flutter_test.dart';

// Expected values below were produced by the Python reference (edge_llm.rag.dense / bundle) for these inputs.
const vectors = <List<double>>[
  [1.0, 2.0, 3.0],
  [3.0, -1.0, 0.5],
  [0.0, 0.0, 0.0],
];
const query = <double>[1.0, 1.0, 1.0];
const chunkSpecs = [
  ('doc', 0, 0, 20, 'Ο δάκος της ελιάς'),
  ('doc', 1, 10, 30, 'psekasmos elias'),
  ('δ', 2, 0, 5, 'Olive fly'),
];
const pyFingerprint = 'ffb5d194a1250bbde3e2b0d91485c1be00031b990a8d3db817bd8a1f9af157e2';

List<Chunk> chunks() => [
      for (final s in chunkSpecs) Chunk(docId: s.$1, index: s.$2, start: s.$3, end: s.$4, text: s.$5),
    ];

Uint8List f32bytes(List<double> v) => Uint8List.view(Float32List.fromList(v).buffer);

void main() {
  test('conformance: fp32 cosine matches Python', () {
    final s = DenseIndex.fromVectors(vectors).similarities(query);
    expect(s[0], closeTo(0.9258200526237488, 1e-6));
    expect(s[1], closeTo(0.4508347809314728, 1e-6));
    expect(s[2], 0.0);
  });

  test('conformance: int8 quantisation and cosine match Python', () {
    final idx = DenseIndex.fromVectors(vectors, dtype: 'int8');
    final s = idx.similarities(query);
    expect(s[0], closeTo(0.925819993019104, 1e-6));
    expect(s[1], closeTo(0.45154476165771484, 1e-6));
    expect(s[2], 0.0);
    // quantised rows [[42,85,127],[127,-42,21],[0,0,0]] with scales [0.00631326,0.00737829,1.0]
    final direct = DenseIndex.int8(
        Int8List.fromList([42, 85, 127, 127, -42, 21, 0, 0, 0]), Float32List.fromList([0.00631326, 0.00737829, 1.0]), 3);
    expect(direct.similarities(query)[1], closeTo(0.45154476, 1e-5));
  });

  test('topK order, ties by index, and dim check', () {
    final idx = DenseIndex.fromVectors(vectors);
    expect(idx.topK(query, 2).map((h) => h.index), [0, 1]);
    final tie = DenseIndex.fromVectors([
      [1.0, 0.0],
      [1.0, 0.0]
    ]);
    expect(tie.topK([1.0, 0.0]).map((h) => h.index), [0, 1]);
    expect(() => idx.similarities([1.0]), throwsArgumentError);
    expect(() => DenseIndex.fromVectors(vectors, dtype: 'fp16'), throwsArgumentError);
  });

  test('search uses the injected embedder', () async {
    final idx = DenseIndex.fromVectors(vectors);
    final hits = await idx.search('ελιά', (texts) async => [query], 1);
    expect(hits.single.index, 0);
  });

  test('conformance: corpus fingerprint equals Python (Greek ids and text)', () {
    expect(corpusFingerprint(chunks()), pyFingerprint);
  });

  Map<String, dynamic> manifest({String embedder = 'emb', String rev = 'r1', String norm = 'normalize-v1', String? fp, int version = 1}) => {
        'bundle_version': version,
        'embedder_id': embedder,
        'embedder_revision': rev,
        'normaliser_version': norm,
        'corpus_fingerprint': fp ?? pyFingerprint,
        'dense_dtype': 'fp32',
        'n_chunks': 3,
        'dim': 3,
      };
  final chunksJson = [
    for (final c in chunks()) {'doc_id': c.docId, 'index': c.index, 'start': c.start, 'end': c.end, 'text': c.text}
  ];
  final bm25Json = Bm25Index.build([for (final c in chunks()) c.text]).toJson();
  final matrix = f32bytes([for (final v in vectors) ...v]);

  Bundle load(Map<String, dynamic> m, {List<dynamic>? cj, String emb = 'emb', String rev = 'r1', Uint8List? mat}) =>
      loadBundleFromParts(
          manifestJson: m, chunksJson: cj ?? chunksJson, bm25Json: bm25Json, matrix: mat ?? matrix, embedderId: emb, embedderRevision: rev);

  test('bundle loads and searches', () {
    final b = load(manifest());
    expect(b.chunks.length, 3);
    expect(b.dense.length, 3);
    expect(b.bm25.topK('psekasmos').first.index, 1);
  });

  test('bundle refuses mismatched embedder id, revision, normaliser, version, fingerprint, shape', () {
    expect(() => load(manifest(), emb: 'other'), throwsA(isA<BundleMismatch>()));
    expect(() => load(manifest(), rev: 'r2'), throwsA(isA<BundleMismatch>()));
    expect(() => load(manifest(norm: 'normalize-v2')), throwsA(isA<BundleMismatch>()));
    expect(() => load(manifest(version: 2)), throwsA(isA<BundleMismatch>()));
    expect(() => load(manifest(fp: 'deadbeef')), throwsA(isA<BundleMismatch>()));
    final tampered = [...chunksJson]..[1] = {...chunksJson[1], 'text': 'changed'};
    expect(() => load(manifest(), cj: tampered), throwsA(isA<BundleMismatch>()));
    expect(() => load(manifest(), mat: Uint8List(8)), throwsA(isA<BundleMismatch>()));
  });
}
