// Pins the places where the Dart Greeklish port DIFFERS from the Python engine. Each expectation records the
// Dart output and, in the reason, the Python output for the same input (taken from `greeklish.sanitize`, checked on
// 2026-12-03). If one of these starts passing the Python way, update this file on purpose; never loosen the
// conformance suite instead. Needs nothing external.
import 'package:edge_llm_app/text/greeklish.dart';
import 'package:edge_llm_app/text/unicode_lite.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('Unicode differences (Dart has no normalisation or category database)', () {
    test('Latin Extended-B / Additional letters keep their accent (Python: base letter)', () {
      expect(sanitize('ǎ'), 'ǎ', reason: 'Python gives "a"');
      expect(sanitize('ạ'), 'ạ', reason: 'Python gives "a"');
    });

    test('base + rarely used combining mark is not composed (Python: mark dropped)', () {
      expect(sanitize('ạ'), 'ạ', reason: 'Python gives "a" (a + dot below composes, then folds)');
    });

    test('unassigned code points are kept (Python category Cn: replaced by a space)', () {
      expect(sanitize('a͸b'), 'a͸b', reason: 'Python gives "a b"');
    });

    test('Greek base + polytonic combining mark is not composed (Python: precomposed letter)', () {
      expect(sanitize('ἀ'), 'ἀ', reason: 'Python gives U+1F00');
    });
  });

  group('same as Python on the common cases the tables DO cover', () {
    test('Latin-1 and Latin Extended-A accents are stripped, Greek accents stay', () {
      expect(sanitize('café š Łx'), 'cafe s Łx', reason: 'U+0141 has no decomposition; Python also keeps it');
      expect(sanitize('άβ'), 'άβ');
    });

    test('latinBase table: s-caron maps to s, l-stroke has no entry, table spans U+0100..U+017F', () {
      expect(latinBase[0x161], 0x73);
      expect(latinBase.containsKey(0x141), isFalse);
      expect(latinBase.keys.where((c) => c >= 0x100 && c <= 0x17F).every((c) => c < 0x180), isTrue);
      expect(latinBase.keys.where((c) => c >= 0x100 && c <= 0x17F).length, 108);
    });
  });

  group('determinism', () {
    test('fuzzy candidates of equal cost come out in a fixed order (Python: hash-seed dependent)', () {
      final v = Vocabulary.fromTexts(['ελιά ελιέσ']);
      final a = toGreekCandidates('elyz', vocab: v).map((c) => c.text).toList();
      final b = toGreekCandidates('elyz', vocab: v).map((c) => c.text).toList();
      expect(a, b);
    });
  });
}
