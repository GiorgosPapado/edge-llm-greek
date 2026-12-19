import 'dart:convert';
import 'dart:io';

import 'package:edge_llm_app/rag/guards.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  final fx = jsonDecode(File('../tests/fixtures/conformance/guards.json').readAsStringSync()) as Map<String, dynamic>;
  // Inputs are defined in tests/fixtures/conformance/generate.py (GUARD_TEXTS); the expected outputs come from the JSON.
  final texts = <String, String>{
    'repetition': 'το φυτό ' * 12,
    'normal': 'Ο ψεκασμός γίνεται νωρίς το πρωί όταν δεν φυσά.',
    'english': 'Spray early in the morning when there is no wind.',
    'greeklish': 'O psekasmos ginetai noris to proi.',
  };
  final overlapTexts = <String, String>{
    'copy': 'ο δάκος της ελιάς προσβάλλει τους καρπούς',
    'accent_fold': 'Ο ΔΑΚΟΣ ΤΗΣ ΕΛΙΑΣ ΠΡΟΣΒΑΛΛΕΙ ΤΟΥΣ',
    'unrelated': 'το σιτάρι σπέρνεται τον Νοέμβριο',
  };

  test('conformance: degenerate_repetition', () {
    final want = fx['degenerate_repetition'] as Map<String, dynamic>;
    expect(want.keys.toSet(), texts.keys.toSet());
    want.forEach((k, v) => expect(degenerateRepetition(texts[k]!), v, reason: k));
  });

  test('conformance: greek_script_ok (Greek, English, Greeklish)', () {
    final want = fx['greek_script_ok'] as Map<String, dynamic>;
    want.forEach((k, v) => expect(greekScriptOk(texts[k]!), v, reason: k));
  });

  test('conformance: lexical_overlap', () {
    final ctx = fx['context'] as String;
    final want = fx['lexical_overlap'] as Map<String, dynamic>;
    expect(want.keys.toSet(), overlapTexts.keys.toSet());
    want.forEach((k, v) => expect(lexicalOverlapWithContext(overlapTexts[k]!, ctx), v, reason: k));
  });

  test('conformance: not_found gate', () {
    for (final c in fx['not_found'] as List) {
      expect(notFound((c['score'] as num?)?.toDouble(), (c['threshold'] as num).toDouble()), c['out'], reason: '$c');
    }
  });

  test('context_dump: verbatim copy flagged, paraphrase and short answers not', () {
    final ctx = fx['context'] as String;
    final long = '$ctx $ctx';
    expect(contextDump(long, long), isTrue);
    expect(contextDump(ctx.toUpperCase(), ctx), isFalse, reason: '17 words < min_words 20');
    expect(contextDump(ctx.toUpperCase(), ctx, minWords: 10), isTrue, reason: 'accent/case folded');
    expect(contextDump('Spray early in the morning when there is no wind. ' * 3, ctx), isFalse);
    expect(contextDump('psekasmos elias me hali ' * 6, ctx), isFalse);
    expect(contextDump(long, ''), isFalse);
  });

  test('repetition: short text never flagged', () {
    expect(degenerateRepetition('το φυτό'), isFalse);
  });
}
