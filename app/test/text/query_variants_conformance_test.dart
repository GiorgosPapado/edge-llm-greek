// Conformance of the Dart query variants (retrievalVariants) against the Python port used by the gate calibration
// study (tests/fixtures/conformance/query_variants.json, generator: generate_query_variants.py). Needs nothing else.
// Covers Greek, informal Greek (no accents, final sigma typed as sigma), English, Greeklish, mixed script, empty.
import 'dart:convert';
import 'dart:io';

import 'package:edge_llm_app/text/greeklish.dart';
import 'package:edge_llm_app/text/query_transform.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  final data = jsonDecode(File('../tests/fixtures/conformance/query_variants.json').readAsStringSync()) as Map<String, dynamic>;
  final vocab = Vocabulary.fromTexts((data['vocab_texts'] as List).cast<String>());
  final cases = (data['cases'] as List).cast<Map<String, dynamic>>();

  test('the fixture covers Greek, informal Greek, English and Greeklish', () {
    final inputs = cases.map((c) => c['in'] as String).toList();
    expect(inputs, containsAll(['ποια η πρωτευουσα τησ γαλλιασ', 'How to control the olive fly?', 'psekasmos elias', 'Ποια η πρωτεύουσα της Γαλλίας;']));
  });

  test('retrievalVariants equals the Python port for every case', () {
    for (final c in cases) {
      final q = c['in'] as String;
      final got = retrievalVariants(process(q, vocab: vocab));
      expect(got, (c['variants'] as List).cast<String>(), reason: 'variants of ${jsonEncode(q)}');
    }
  });
}
