// Always-run conformance of the Dart tokenizer against vectors from the Hugging Face `tokenizers` library, using the
// INVENTED toy vocabulary and charsmap committed in tests/fixtures/conformance/tokenizer_toy.{json,edgetok}. It is not
// a subset of any real tokenizer; it exercises Viterbi ties, unknown fusing, specials, truncation, padding, space
// handling and the charsmap + grapheme code path. Needs no weights or network.
// The real multilingual-e5-small vocabulary is covered by tokenizer_e5_test.dart (skips when models/ lacks it).
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:edge_llm_app/embed/tokenizer.dart';
import 'package:flutter_test/flutter_test.dart';

const _fixtures = '../tests/fixtures/conformance';

void main() {
  final data = jsonDecode(File('$_fixtures/tokenizer_toy.json').readAsStringSync()) as Map<String, dynamic>;
  final tok = EdgeTokenizer.fromBytes(Uint8List.fromList(File('$_fixtures/tokenizer_toy.edgetok').readAsBytesSync()));

  List<int> ints(dynamic l) => (l as List).cast<int>();

  test('asset loads with the expected special ids', () {
    expect([tok.bosId, tok.padId, tok.eosId, tok.unkId], [0, 1, 2, 3]);
    expect(tok.defaultMaxLength, 512);
    expect(tok.header['source_repo'], contains('invented'));
  });

  test('encode: every vector matches the reference ids exactly', () {
    final rows = data['encode'] as List;
    expect(rows.length, greaterThanOrEqualTo(30));
    final cats = <String>{};
    for (final r in rows) {
      final text = r['text'] as String;
      cats.add(r['category'] as String);
      final got = tok.encode(text, maxLength: 1 << 20).ids;
      expect(got, ints(r['ids']), reason: 'toy ${jsonEncode(text)}');
    }
    expect(cats, containsAll(['english', 'greek', 'greeklish', 'mixed', 'malformed', 'specials', 'unknown']));
  });

  test('truncation: content is cut to max_length - 2 and wrapped, equal to the reference', () {
    for (final r in data['truncation'] as List) {
      final got = tok.encode(r['text'] as String, maxLength: r['max_length'] as int).ids;
      expect(got, ints(r['ids']), reason: 'toy truncation ${r['max_length']} of ${jsonEncode(r['text'])}');
    }
  });

  test('padding: right pad with <pad>, attention mask 1 for real tokens', () {
    for (final r in data['padding'] as List) {
      final len = r['length'] as int;
      final out = tok.encode(r['text'] as String, maxLength: len, padTo: len);
      expect(out.ids, ints(r['ids']), reason: 'toy padding ids ${jsonEncode(r['text'])}');
      expect(out.attentionMask, ints(r['attention_mask']), reason: 'toy padding mask ${jsonEncode(r['text'])}');
    }
  });

  test('normalise: charsmap + grapheme clusters + space collapse equal the reference', () {
    final rows = data['normalise'] as List;
    expect(rows.length, greaterThanOrEqualTo(600));
    final mismatches = <String>[];
    for (final r in rows) {
      final got = tok.normalize(r['in'] as String);
      if (got != r['out']) mismatches.add('${jsonEncode(r['in'])} -> ${jsonEncode(got)} != ${jsonEncode(r['out'])}');
    }
    expect(mismatches, isEmpty, reason: mismatches.take(5).join('\n'));
  });

  test('batch encode pads to the longest row and keeps the mask aligned', () {
    final out = tok.encodeBatch(['a', 'the thing in a fish', '']);
    final width = out.map((o) => o.ids.length).toSet();
    expect(width.length, 1);
    for (final o in out) {
      expect(o.attentionMask.length, o.ids.length);
      expect(o.ids.where((i) => i == tok.padId).length, o.attentionMask.where((m) => m == 0).length);
    }
  });

  test('rejects a corrupt asset', () {
    expect(() => EdgeTokenizer.fromBytes(Uint8List.fromList(List.filled(40, 7))), throwsFormatException);
  });
}
