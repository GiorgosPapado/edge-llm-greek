import 'dart:convert';
import 'dart:io';

import 'package:edge_llm_app/prompt/prompt_builder.dart';
import 'package:flutter_test/flutter_test.dart';

/// PromptBuilder output against prompts rendered from the chat templates embedded in the pinned GGUF headers
/// (tests/fixtures/templates/golden.json, made by tools/check_chat_templates.py). The fixture holds our own rendered
/// prompts for our own invented messages, plus the template hashes; it does not hold the template text.
/// Not covered: llama.cpp's own template engine (the fixture comes from a jinja2 render).
void main() {
  const b = PromptBuilder();
  final file = File('../tests/fixtures/templates/golden.json');
  final golden = jsonDecode(file.readAsStringSync()) as Map<String, dynamic>;
  final cases = (golden['cases'] as List).cast<Map<String, dynamic>>();
  final chunks = [
    for (final c in (golden['chunks'] as List).cast<Map<String, dynamic>>())
      ContextChunk(c['text'] as String, source: c['source'] as String?),
  ];
  final models = (golden['models'] as List).cast<Map<String, dynamic>>();

  test('fixture system message equals PromptBuilder.systemMessage', () {
    expect(golden['system'], PromptBuilder.systemMessage);
  });

  test('every catalog model is in the fixture with a fetched template hash', () {
    expect(models.length, 7);
    for (final m in models) {
      expect(m['status'], 'fetched', reason: m['model_id'] as String);
      expect(m['template_sha256'], matches(RegExp(r'^[0-9a-f]{64}$')));
    }
  });

  for (final m in models) {
    final id = m['model_id'] as String;
    final template = ChatTemplates.forModelId(id);
    for (final c in cases) {
      final name = c['name'] as String;
      test('$id ($template), $name: PromptBuilder equals the rendered embedded template', () {
        expect(template, isNotNull);
        final key = (m['renders'] as Map<String, dynamic>).keys.firstWhere((k) => k.startsWith('$name/'));
        final expected = (m['renders'] as Map<String, dynamic>)[key] as String;
        // raw question with control tokens goes in; the sanitiser output must be what the template was rendered with
        final got = b.build(question: c['question_raw'] as String, chunks: chunks, chatTemplate: template!);
        expect(got, expected);
      });
    }
  }
}
