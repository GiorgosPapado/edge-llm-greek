import 'dart:convert';
import 'dart:io';

import 'package:edge_llm_app/rag/normalize.dart';
import 'package:flutter_test/flutter_test.dart';

dynamic loadFixture(String name) => jsonDecode(File('../tests/fixtures/conformance/$name').readAsStringSync());

void main() {
  test('conformance: normalise fold on/off matches Python', () {
    final cases = loadFixture('normalise.json') as List;
    expect(cases, isNotEmpty);
    for (final c in cases) {
      expect(normalize(c['in'] as String, foldAccents: c['fold'] as bool), c['out'], reason: '${c['in']} fold=${c['fold']}');
    }
  });

  test('tokenise Greek, English, Greeklish', () {
    expect(tokenize('Δάκος ελιάς!'), ['δακοσ', 'ελιασ']);
    expect(tokenize('Olive FLY, spray'), ['olive', 'fly', 'spray']);
    expect(tokenize('Psekasmos elias'), ['psekasmos', 'elias']);
    expect(tokenize('Δάκος', foldAccents: false), ['δάκοσ']);
  });

  test('decomposed input composes/folds like precomposed', () {
    const decomposed = 'ά'; // alpha + combining acute
    expect(normalize(decomposed), 'α');
    expect(normalize(decomposed, foldAccents: false), 'ά');
  });

  test('polytonic and final sigma', () {
    expect(normalize('ἄνθρωπος'), 'ανθρωποσ');
    expect(normalize('ΛΌΓΟΣ'), normalize('λόγος'));
  });

  test('script helpers', () {
    expect(greekRatio('abc'), 0.0);
    expect(greekRatio(''), 0.0);
    expect(detectScript('ελιά'), 'greek');
    expect(detectScript('psekasmos'), 'latin');
    expect(detectScript('ελιά olive'), 'mixed');
    expect(detectScript('123'), 'none');
  });
}
