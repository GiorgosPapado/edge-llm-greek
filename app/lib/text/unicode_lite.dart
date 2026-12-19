/// Small Unicode helpers for the Greeklish port. Dart has no built-in normalisation or general-category lookup, so
/// these are explicit tables. Known differences from Python's `unicodedata` are listed in docs at
/// `test/text/greeklish_conformance_test.dart` (pinned by tests, never silently loosened):
///  - Latin accent stripping covers Latin-1 Supplement and Latin Extended-A only;
///  - NFC composition covers Greek tonos/dialytika (via `composeGreek`) and Latin base + common combining marks;
///  - unassigned code points (category Cn) are only recognised for non-characters;
///  - the Cf (format) table lists the common characters, not every Unicode version's full list.
library;

import '../rag/normalize.dart' show composeGreek;

final RegExp _letterRe = RegExp(r'\p{L}', unicode: true);

/// Python `str.isalpha` for one code point (letters: Lu, Ll, Lt, Lm, Lo).
bool isLetterCp(int cp) {
  if (cp < 0x80) return (cp >= 0x41 && cp <= 0x5A) || (cp >= 0x61 && cp <= 0x7A);
  return _letterRe.hasMatch(String.fromCharCode(cp));
}

/// Letter in the Greek or Greek Extended block (same ranges as the Python `is_greek_letter`).
bool isGreekLetterCp(int cp) =>
    ((cp >= 0x0370 && cp <= 0x03FF) || (cp >= 0x1F00 && cp <= 0x1FFF)) && isLetterCp(cp);

/// Python `str.isspace` for one code point.
bool isSpaceCp(int cp) =>
    (cp >= 9 && cp <= 13) ||
    (cp >= 0x1C && cp <= 0x20) ||
    cp == 0x85 ||
    cp == 0xA0 ||
    cp == 0x1680 ||
    (cp >= 0x2000 && cp <= 0x200A) ||
    cp == 0x2028 ||
    cp == 0x2029 ||
    cp == 0x202F ||
    cp == 0x205F ||
    cp == 0x3000;

bool _isFormatCp(int cp) =>
    cp == 0xAD ||
    (cp >= 0x600 && cp <= 0x605) ||
    cp == 0x61C ||
    cp == 0x6DD ||
    cp == 0x70F ||
    cp == 0x8E2 ||
    cp == 0x180E ||
    (cp >= 0x200B && cp <= 0x200F) ||
    (cp >= 0x202A && cp <= 0x202E) ||
    (cp >= 0x2060 && cp <= 0x2064) ||
    (cp >= 0x2066 && cp <= 0x206F) ||
    cp == 0xFEFF ||
    (cp >= 0xFFF9 && cp <= 0xFFFB) ||
    cp == 0x110BD ||
    (cp >= 0x1D173 && cp <= 0x1D17A) ||
    cp == 0xE0001 ||
    (cp >= 0xE0020 && cp <= 0xE007F);

bool _isControlCp(int cp) => cp < 0x20 || (cp >= 0x7F && cp <= 0x9F);

bool _isSurrogateCp(int cp) => cp >= 0xD800 && cp <= 0xDFFF;

bool _isPrivateUseCp(int cp) =>
    (cp >= 0xE000 && cp <= 0xF8FF) || (cp >= 0xF0000 && cp <= 0xFFFFD) || (cp >= 0x100000 && cp <= 0x10FFFD);

bool _isNonCharacterCp(int cp) => (cp >= 0xFDD0 && cp <= 0xFDEF) || (cp & 0xFFFE) == 0xFFFE;

// Latin Extended-A U+0100..U+017F: ASCII base letter per code point, '-' = no canonical decomposition.
const String _extA = 'AaAaAaCcCcCcCcDd--EeEeEeEeEe'
    'GgGgGgGgHh--IiIiIiIiI-'
    '--JjKk-LlLlLl----NnNnNn-'
    '--OoOoOo--RrRrRrSsSsSsSs'
    'TtTt--UuUuUuUuUuUuWwYyYZzZzZz-';

/// Latin letter (Latin-1 Supplement, Latin Extended-A) -> ASCII base letter, upper and lower case.
final Map<int, int> latinBase = _buildLatinBase();

Map<int, int> _buildLatinBase() {
  final m = <int, int>{};
  void range(int from, int to, String base) {
    for (var c = from; c <= to; c++) {
      m[c] = base.codeUnitAt(0);
    }
  }

  range(0xC0, 0xC5, 'A');
  m[0xC7] = 0x43;
  range(0xC8, 0xCB, 'E');
  range(0xCC, 0xCF, 'I');
  m[0xD1] = 0x4E;
  range(0xD2, 0xD6, 'O');
  range(0xD9, 0xDC, 'U');
  m[0xDD] = 0x59;
  range(0xE0, 0xE5, 'a');
  m[0xE7] = 0x63;
  range(0xE8, 0xEB, 'e');
  range(0xEC, 0xEF, 'i');
  m[0xF1] = 0x6E;
  range(0xF2, 0xF6, 'o');
  range(0xF9, 0xFC, 'u');
  m[0xFD] = 0x79;
  m[0xFF] = 0x79;
  final ext = _extA.runes.toList();
  for (var i = 0; i < ext.length; i++) {
    if (ext[i] != 0x2D) m[0x100 + i] = ext[i];
  }
  return m;
}

/// ASCII letters that have at least one precomposed form in the tables above.
final Set<int> _composableBases = latinBase.values.toSet();

bool _composableMark(int cp) => (cp >= 0x300 && cp <= 0x304) || (cp >= 0x306 && cp <= 0x30C) || cp == 0x327 || cp == 0x328;

/// Processing copy of possibly malformed text; never throws. Mirrors Python `greeklish.sanitize`:
/// format characters dropped; control chars, lone surrogates, private use, non-characters and U+FFFD become spaces;
/// Latin letters lose accents (precomposed or base + combining mark); Greek letters keep theirs.
String sanitizeText(String text) {
  final cps = composeGreek(_composeGreekUpper(text)).runes.toList();
  final out = <int>[];
  var i = 0;
  while (i < cps.length) {
    final cp = cps[i++];
    if (_isFormatCp(cp)) continue;
    final blank = (_isControlCp(cp) || _isSurrogateCp(cp) || _isPrivateUseCp(cp) || _isNonCharacterCp(cp)) && !isSpaceCp(cp);
    if (blank || cp == 0xFFFD) {
      out.add(0x20);
    } else if (isLetterCp(cp) && !isGreekLetterCp(cp)) {
      final base = latinBase[cp] ?? cp;
      out.add(base);
      if (base < 0x80 && _composableBases.contains(base) && i < cps.length && _composableMark(cps[i])) i++;
    } else {
      out.add(cp);
    }
  }
  return String.fromCharCodes(out);
}

/// Capital Greek vowel + combining tonos/dialytika (`composeGreek` only handles lower case).
String _composeGreekUpper(String text) {
  const tonos = {0x391: 0x386, 0x395: 0x388, 0x397: 0x389, 0x399: 0x38A, 0x39F: 0x38C, 0x3A5: 0x38E, 0x3A9: 0x38F};
  const dialytika = {0x399: 0x3AA, 0x3A5: 0x3AB};
  final cps = text.runes.toList();
  final out = <int>[];
  for (var i = 0; i < cps.length; i++) {
    final c = cps[i];
    final n = i + 1 < cps.length ? cps[i + 1] : -1;
    if (n == 0x301 && tonos.containsKey(c)) {
      out.add(tonos[c]!);
      i++;
    } else if (n == 0x308 && dialytika.containsKey(c)) {
      out.add(dialytika[c]!);
      i++;
    } else {
      out.add(c);
    }
  }
  return String.fromCharCodes(out);
}

/// Python `str.lower`: lower-case with the final-sigma rule (capital sigma ends a word -> final sigma).
String pyLower(String s) {
  final cps = s.runes.toList();
  final out = StringBuffer();
  for (var i = 0; i < cps.length; i++) {
    final cp = cps[i];
    if (cp == 0x3A3) {
      final prevLetter = i > 0 && isLetterCp(cps[i - 1]);
      final nextLetter = i + 1 < cps.length && isLetterCp(cps[i + 1]);
      out.writeCharCode(prevLetter && !nextLetter ? 0x3C2 : 0x3C3);
    } else {
      out.write(String.fromCharCode(cp).toLowerCase());
    }
  }
  return out.toString();
}

/// Code points of [s] as one-element strings (a lone surrogate is one element).
List<String> codePointStrings(String s) => [for (final r in s.runes) String.fromCharCode(r)];
