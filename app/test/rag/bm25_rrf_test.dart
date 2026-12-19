import 'dart:convert';
import 'dart:io';

import 'package:edge_llm_app/rag/bm25.dart';
import 'package:edge_llm_app/rag/normalize.dart';
import 'package:edge_llm_app/rag/rrf.dart';
import 'package:flutter_test/flutter_test.dart';

dynamic loadFixture(String name) => jsonDecode(File('../tests/fixtures/conformance/$name').readAsStringSync());

void main() {
  final fx = loadFixture('bm25.json') as Map<String, dynamic>;
  final docs = [for (final d in fx['docs'] as List) d as String];

  void checkCases(Bm25Index idx) {
    final cases = fx['cases'] as List;
    expect(cases.length, greaterThanOrEqualTo(5));
    for (final c in cases) {
      final q = c['query'] as String;
      final want = [for (final s in c['scores'] as List) (s as num).toDouble()];
      final got = idx.scores(q);
      expect(got.length, want.length);
      for (var i = 0; i < want.length; i++) {
        expect(got[i], closeTo(want[i], 1e-8), reason: 'query "$q" doc $i');
      }
    }
  }

  test('conformance: BM25 scores (Greek, Greeklish, English, no-match) match Python', () {
    final idx = Bm25Index.build(docs);
    expect(idx.k1, fx['k1']);
    expect(idx.b, fx['b']);
    checkCases(idx);
  });

  test('conformance: fixture tokens match', () {
    for (final c in fx['cases'] as List) {
      expect(tokenize(c['query'] as String), c['tokens'], reason: c['query'] as String);
    }
  });

  test('JSON round trip in the Python bundle format keeps scores', () {
    final idx = Bm25Index.build(docs);
    final loaded = Bm25Index.fromJson(jsonDecode(jsonEncode(idx.toJson())) as Map<String, dynamic>);
    checkCases(loaded);
  });

  test('topK drops zero scores and orders by score then index', () {
    final idx = Bm25Index.build(docs);
    final hits = idx.topK('δακος ελιας', 3);
    expect(hits.first.index, 0);
    expect(hits.map((h) => h.index), [0, 1]);
    expect(idx.topK('τίποτα'), isEmpty);
  });

  test('conformance: RRF order and scores match Python', () {
    final cases = loadFixture('rrf.json') as List;
    expect(cases, isNotEmpty);
    for (final c in cases) {
      final rankings = [
        for (final r in c['rankings'] as List) [for (final x in r as List) x as Object],
      ];
      final got = rrf(rankings, k: c['k'] as int);
      expect(got.map((e) => e.id).toList(), c['order']);
      final want = c['scores'] as List;
      for (var i = 0; i < want.length; i++) {
        expect(got[i].score, closeTo((want[i] as num).toDouble(), 1e-11));
      }
    }
  });

  test('rrf topK', () {
    expect(rrf([['a', 'b'], ['b']], topK: 1).single.id, 'b');
  });
}
