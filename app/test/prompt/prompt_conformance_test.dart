// Conformance: the Dart PromptBuilder must produce, byte for byte, the prompts the Python reference
// (src/edge_llm/rag/prompt.py) produced into tests/fixtures/conformance/prompt.json. The refusal study (desktop,
// tools/refusal_study.py) feeds the model the Python prompt, so any drift here makes its result say nothing about
// the phone. Inputs: tests/fixtures/conformance/prompt_cases.py (Greek, English, Greeklish, informal Greek, injected
// control tokens, nested/case-variant tokens, Unicode whitespace). Regenerate with
// `python tests/fixtures/conformance/generate.py` only on a deliberate change of either side.
// Only the chatml and qwen3 templates are covered (the study runs Qwen3).
import 'dart:convert';
import 'dart:io';

import 'package:edge_llm_app/prompt/prompt_builder.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  final fx = jsonDecode(File('../tests/fixtures/conformance/prompt.json').readAsStringSync(encoding: utf8))
      as Map<String, dynamic>;
  const b = PromptBuilder();

  test('system message equals the Python reference byte for byte', () {
    expect(utf8.encode(PromptBuilder.systemMessage), utf8.encode(fx['system_message'] as String));
  });

  final cases = (fx['cases'] as List).cast<Map<String, dynamic>>();
  test('fixture has Greek, English and Greeklish cases for qwen3 and a chunk with injected control tokens', () {
    final names = cases.map((c) => c['name']).toSet();
    expect(names, containsAll(['greek_qwen3', 'english_qwen3', 'greeklish_qwen3', 'injected_chunk_greek']));
    expect(cases.where((c) => c['template'] == 'qwen3'), isNotEmpty);
  });

  for (final c in cases) {
    test('prompt parity: ${c['name']} (${c['template']})', () {
      final got = b.build(
        question: c['question'] as String,
        chunks: (c['chunks'] as List).cast<String>(),
        chatTemplate: c['template'] as String,
      );
      final want = c['prompt'] as String;
      if (got != want) {
        final g = utf8.encode(got), w = utf8.encode(want);
        var i = 0;
        while (i < g.length && i < w.length && g[i] == w[i]) {
          i++;
        }
        fail('first differing byte at $i (dart ${g.length} bytes, python ${w.length} bytes)');
      }
      expect(utf8.encode(got), utf8.encode(want));
    });
  }

  for (final e in (fx['errors'] as List).cast<Map<String, dynamic>>()) {
    test('question that cleans to nothing is rejected: ${e['name']}', () {
      expect(
        () => b.build(
          question: e['question'] as String,
          chunks: (e['chunks'] as List).cast<String>(),
          chatTemplate: e['template'] as String,
        ),
        throwsArgumentError,
      );
    });
  }
}
