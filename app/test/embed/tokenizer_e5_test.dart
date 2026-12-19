// Parity of the Dart tokenizer with Hugging Face `tokenizers` on the REAL intfloat/multilingual-e5-small vocabulary
// (pinned revision 614241f622f53c4eeff9890bdc4f31cfecc418b3; vectors: tests/fixtures/conformance/tokenizer_e5_small.json).
// Needs models/multilingual-e5-small/tokenizer.edgetok, which is gitignored (a tokenizer dump): build it with
// `python scripts/build_tokenizer_asset.py`. Without it every test here skips with that reason; the always-run
// tokenizer_toy_test.dart still covers the algorithm. Desktop vectors only; no phone measurement.
//
// KNOWN DIFFERENCES from the reference: none observed on the committed vectors (every id list equal). Residual risk,
// not measurable here: grapheme segmentation uses the Dart runtime's Unicode tables (not Rust's), no GB9c, so a
// code point added in the newest Unicode versions could segment differently; the all-code-points digest below pins
// the single-code-point normalisation exactly.
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:crypto/crypto.dart';
import 'package:edge_llm_app/embed/tokenizer.dart';
import 'package:flutter_test/flutter_test.dart';

const _assetPath = '../models/multilingual-e5-small/tokenizer.edgetok';
const _fixture = '../tests/fixtures/conformance/tokenizer_e5_small.json';

class _Last implements Sink<Digest> {
  late Digest value;
  @override
  void add(Digest data) => value = data;
  @override
  void close() {}
}

void main() {
  final asset = File(_assetPath);
  final skip = asset.existsSync()
      ? false
      : 'real tokenizer asset missing: run `python scripts/build_tokenizer_asset.py` (writes models/multilingual-e5-small/tokenizer.edgetok)';
  final fixtureFile = File(_fixture);
  if (!fixtureFile.existsSync()) {
    test('fixture present', () => fail('$_fixture missing'));
    return;
  }
  final data = jsonDecode(fixtureFile.readAsStringSync()) as Map<String, dynamic>;
  late final EdgeTokenizer tok;
  if (skip == false) tok = EdgeTokenizer.fromBytes(Uint8List.fromList(asset.readAsBytesSync()));
  List<int> ints(dynamic l) => (l as List).cast<int>();

  test('asset header pins the same repo revision as the vectors', () {
    expect(tok.header['source_revision'], (data['meta'] as Map)['revision']);
    expect(tok.vocabSize, (data['meta'] as Map)['vocab_size']);
  }, skip: skip);

  test('encode: exact id parity on every vector (>= 150 sentences, all categories)', () {
    final rows = data['encode'] as List;
    expect(rows.length, greaterThanOrEqualTo(150));
    final bad = <String>[];
    final cats = <String, int>{};
    for (final r in rows) {
      final text = r['text'] as String;
      cats[r['category'] as String] = (cats[r['category']] ?? 0) + 1;
      final got = tok.encode(text, maxLength: 1 << 20).ids;
      if (jsonEncode(got) != jsonEncode(ints(r['ids']))) bad.add(jsonEncode(text));
    }
    // ignore: avoid_print
    print('e5 encode parity: ${rows.length - bad.length}/${rows.length} exact; categories $cats');
    expect(bad, isEmpty, reason: 'ids differ for: ${bad.take(5).join(' | ')}');
    expect(cats.keys, containsAll(['greek_monotonic', 'greek_polytonic', 'english', 'greeklish', 'mixed_script',
      'numbers_units', 'emoji', 'malformed', 'long', 'special_tokens']));
  }, skip: skip);

  test('truncation to max_length (512 and shorter) equals the reference', () {
    final rows = data['truncation'] as List;
    var long = 0;
    for (final r in rows) {
      final limit = r['max_length'] as int;
      final got = tok.encode(r['text'] as String, maxLength: limit).ids;
      expect(got, ints(r['ids']), reason: 'truncation $limit of ${jsonEncode(r['text']).substring(0, 20)}');
      if ((r['full_length'] as int) > 512 && limit == 512) {
        long++;
        expect(got.length, 512);
      }
    }
    expect(long, greaterThanOrEqualTo(3), reason: 'need texts beyond the 512 limit');
  }, skip: skip);

  test('default max length is 512', () {
    final r = (data['truncation'] as List).firstWhere((e) => (e['full_length'] as int) > 512 && e['max_length'] == 512);
    expect(tok.encode(r['text'] as String).ids, ints(r['ids']));
  }, skip: skip);

  test('padding + attention mask equal the reference', () {
    for (final r in data['padding'] as List) {
      final len = r['length'] as int;
      final out = tok.encode(r['text'] as String, maxLength: len, padTo: len);
      expect(out.ids, ints(r['ids']), reason: 'pad ids ${jsonEncode(r['text'])}');
      expect(out.attentionMask, ints(r['attention_mask']), reason: 'pad mask ${jsonEncode(r['text'])}');
    }
  }, skip: skip);

  test('normalise: stress strings (combining marks, jamo, emoji, controls) equal the reference', () {
    final rows = data['normalise'] as List;
    final bad = <String>[];
    for (final r in rows) {
      final got = tok.normalize(r['in'] as String);
      if (got != r['out']) bad.add('${jsonEncode(r['in'])} -> ${jsonEncode(got)} != ${jsonEncode(r['out'])}');
    }
    // ignore: avoid_print
    print('e5 normalise parity: ${rows.length - bad.length}/${rows.length} exact');
    expect(bad, isEmpty, reason: bad.take(5).join('\n'));
  }, skip: skip);

  test('normalise: every code point on its own (sha256 over all non-surrogates)', () {
    final d = data['codepoint_digest'] as Map<String, dynamic>;
    final sink = _Last();
    final conv = sha256.startChunkedConversion(sink);
    var count = 0;
    final nl = utf8.encode('\n');
    for (var cp = 0; cp < 0x110000; cp++) {
      if (cp >= 0xD800 && cp <= 0xDFFF) continue;
      conv.add(utf8.encode(tok.normalize(String.fromCharCode(cp))));
      conv.add(nl);
      count++;
    }
    conv.close();
    expect(count, d['count']);
    expect(sink.value.toString(), d['sha256'], reason: 'single-code-point normalisation drifted');
  }, skip: skip, timeout: const Timeout(Duration(minutes: 10)));
}
