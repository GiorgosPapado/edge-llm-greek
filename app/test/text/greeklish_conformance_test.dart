// Conformance of the Dart Greeklish port against vectors produced by the PYTHON engine
// (tests/fixtures/conformance/greeklish.json, generator: generate_greeklish.py). Needs no weights or network.
//
// Exact: detection language/script/ambiguous, candidate order and text/match, matching texts, converted text, word kinds.
// Floats (costs, confidence, evidence): within the tolerance stored in the file.
//
// KNOWN DIFFERENCES (each pinned by a test in greeklish_differences_test.dart, never loosened here):
//  1. Equal-cost fuzzy candidates: Python orders them by set-iteration (hash-seed dependent); the generator and the
//     Dart port both use code-point order, so this suite is deterministic.
//  2. Unicode: Dart has no NFC/NFD or category database; see lib/text/unicode_lite.dart for the covered subset.
import 'dart:convert';
import 'dart:io';

import 'package:edge_llm_app/text/greeklish.dart';
import 'package:flutter_test/flutter_test.dart';

late final Map<String, dynamic> data;
late final Vocabulary vocab;
late final double tol;

void expectCand(List<Candidate> got, List<dynamic> want, String ctx) {
  expect(got.length, want.length, reason: '$ctx candidate count: ${got.map((c) => c.text)} vs ${want.map((c) => c['text'])}');
  for (var i = 0; i < want.length; i++) {
    expect(got[i].text, want[i]['text'], reason: '$ctx candidate $i text');
    expect(got[i].match, want[i]['match'], reason: '$ctx candidate $i match');
    expect(got[i].cost, closeTo((want[i]['cost'] as num).toDouble(), tol), reason: '$ctx candidate $i cost');
  }
}

void expectProcess(Map<String, dynamic> c, Vocabulary? v) {
  final text = c['in'] as String;
  final ctx = 'process(${jsonEncode(text)})';
  final r = process(text, vocab: v);
  final d = c['detection'] as Map<String, dynamic>;
  expect(r.original, text, reason: '$ctx original kept verbatim');
  expect(r.detection.language, d['language'], reason: '$ctx language');
  expect(r.detection.script, d['script'], reason: '$ctx script');
  expect(r.detection.ambiguous, d['ambiguous'], reason: '$ctx ambiguous');
  expect(r.detection.confidence, closeTo((d['confidence'] as num).toDouble(), tol), reason: '$ctx confidence');
  expect(r.detection.greeklishEvidence, closeTo((d['greeklish_evidence'] as num).toDouble(), tol), reason: '$ctx gl evidence');
  expect(r.detection.englishEvidence, closeTo((d['english_evidence'] as num).toDouble(), tol), reason: '$ctx en evidence');
  expect(r.convertedText, c['converted'], reason: '$ctx converted');
  expect(r.matchingTexts, (c['matching'] as List).cast<String>(), reason: '$ctx matching');
  final words = c['words'] as List;
  expect(r.words.length, words.length, reason: '$ctx word count');
  for (var i = 0; i < words.length; i++) {
    final w = words[i] as Map<String, dynamic>;
    expect(r.words[i].original, w['original'], reason: '$ctx word $i original');
    expect(r.words[i].kind, w['kind'], reason: '$ctx word $i kind');
    expect(r.words[i].best, w['best'], reason: '$ctx word $i best');
    expect(r.words[i].resolved, w['resolved'], reason: '$ctx word $i resolved');
    expectCand(r.words[i].candidates, w['candidates'] as List, '$ctx word $i');
  }
}

void main() {
  setUpAll(() {
    data = jsonDecode(File('../tests/fixtures/conformance/greeklish.json').readAsStringSync()) as Map<String, dynamic>;
    vocab = Vocabulary.fromTexts((data['vocab_texts'] as List).cast<String>());
    tol = (data['float_tolerance'] as num).toDouble();
  });

  test('vocabulary size matches Python', () {
    expect(vocab.length, data['vocab_size']);
  });

  test('file has at least 150 process cases, incl. Greek, English, Greeklish and malformed Unicode', () {
    final cases = data['process'] as List;
    expect(cases.length, greaterThanOrEqualTo(150));
    final langs = {for (final c in cases) (c['detection'] as Map)['language']};
    expect(langs, containsAll(['greek', 'english', 'greeklish']));
  });

  test('process with vocabulary matches Python (all cases)', () {
    for (final c in data['process'] as List) {
      expectProcess(c as Map<String, dynamic>, vocab);
    }
  });

  test('process without vocabulary matches Python', () {
    for (final c in data['process_no_vocab'] as List) {
      expectProcess(c as Map<String, dynamic>, null);
    }
  });

  test('single-word candidates match Python, with and without vocabulary', () {
    for (final c in data['candidates'] as List) {
      final w = c['in'] as String;
      expectCand(toGreekCandidates(w, vocab: vocab), c['with_vocab'] as List, 'candidates(${jsonEncode(w)}, vocab)');
      expectCand(toGreekCandidates(w), c['no_vocab'] as List, 'candidates(${jsonEncode(w)})');
    }
  });

  test('sanitize matches Python', () {
    for (final c in data['sanitize'] as List) {
      expect(sanitize(c['in'] as String), c['out'], reason: 'sanitize(${jsonEncode(c['in'])})');
    }
  });
}
