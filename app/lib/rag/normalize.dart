/// Text normalisation, a fresh Dart port of the behaviour specified by the Python reference
/// (`edge_llm.text.normalize`, version [normaliserVersion]). Dart has no built-in Unicode
/// normalisation, so accent folding uses explicit tables for Greek (monotonic and polytonic) and
/// Latin-1 letters. Characters outside those tables keep their accents (documented limitation).
library;

const String normaliserVersion = 'normalize-v1';

final RegExp _ws = RegExp(r'\s+');
final RegExp _word = RegExp(r'[\p{L}\p{N}_]+', unicode: true);
final RegExp _letter = RegExp(r'\p{L}', unicode: true);

/// Maps a precomposed lower-case letter (code point) to its accent-free base letter.
final Map<int, int> _foldMap = _buildFoldMap();

Map<int, int> _buildFoldMap() {
  final m = <int, int>{};
  void add(String base, Iterable<int> points) {
    for (final p in points) {
      m[p] = base.runes.first;
    }
  }

  Iterable<int> r(int a, int b) => [for (var i = a; i <= b; i++) i];
  add('α', [0x3AC, ...r(0x1F00, 0x1F07), 0x1F70, 0x1F71, ...r(0x1F80, 0x1F87), ...r(0x1FB0, 0x1FB4), 0x1FB6, 0x1FB7]);
  add('ε', [0x3AD, ...r(0x1F10, 0x1F15), 0x1F72, 0x1F73]);
  add('η', [0x3AE, ...r(0x1F20, 0x1F27), 0x1F74, 0x1F75, ...r(0x1F90, 0x1F97), 0x1FC2, 0x1FC3, 0x1FC4, 0x1FC6, 0x1FC7]);
  add('ι', [0x3AF, 0x3CA, 0x390, ...r(0x1F30, 0x1F37), 0x1F76, 0x1F77, ...r(0x1FD0, 0x1FD3), 0x1FD6, 0x1FD7]);
  add('ο', [0x3CC, ...r(0x1F40, 0x1F45), 0x1F78, 0x1F79]);
  add('υ', [0x3CD, 0x3CB, 0x3B0, ...r(0x1F50, 0x1F57), 0x1F7A, 0x1F7B, ...r(0x1FE0, 0x1FE3), 0x1FE6, 0x1FE7]);
  add('ρ', [0x1FE4, 0x1FE5]);
  add('ω', [0x3CE, ...r(0x1F60, 0x1F67), 0x1F7C, 0x1F7D, ...r(0x1FA0, 0x1FA7), 0x1FF2, 0x1FF3, 0x1FF4, 0x1FF6, 0x1FF7]);
  const latinFrom = 'àáâãäåçèéêëìíîïñòóôõöùúûüýÿ';
  const latinTo = 'aaaaaaceeeeiiiinooooouuuuyy';
  final from = latinFrom.runes.toList();
  final to = latinTo.runes.toList();
  for (var i = 0; i < from.length; i++) {
    m[from[i]] = to[i];
  }
  return m;
}

bool _isCombining(int cp) => cp >= 0x0300 && cp <= 0x036F;

/// Strips accents: precomposed letters via table, plus any combining mark U+0300..U+036F.
String foldDiacritics(String text) {
  final out = StringBuffer();
  for (final cp in text.runes) {
    if (_isCombining(cp)) continue;
    out.writeCharCode(_foldMap[cp] ?? cp);
  }
  return out.toString();
}

/// Composes Greek vowel + combining tonos/dialytika into precomposed letters (the NFC cases that matter).
String composeGreek(String text) {
  const tonos = {0x3B1: 0x3AC, 0x3B5: 0x3AD, 0x3B7: 0x3AE, 0x3B9: 0x3AF, 0x3BF: 0x3CC, 0x3C5: 0x3CD, 0x3C9: 0x3CE};
  final cps = text.runes.toList();
  final out = <int>[];
  var i = 0;
  while (i < cps.length) {
    final c = cps[i];
    final n1 = i + 1 < cps.length ? cps[i + 1] : -1;
    final n2 = i + 2 < cps.length ? cps[i + 2] : -1;
    if ((c == 0x3B9 || c == 0x3C5) && n1 == 0x308 && n2 == 0x301) {
      out.add(c == 0x3B9 ? 0x390 : 0x3B0);
      i += 3;
    } else if ((c == 0x3B9 || c == 0x3C5) && n1 == 0x308) {
      out.add(c == 0x3B9 ? 0x3CA : 0x3CB);
      i += 2;
    } else if (n1 == 0x301 && tonos.containsKey(c)) {
      out.add(tonos[c]!);
      i += 2;
    } else {
      out.add(c);
      i += 1;
    }
  }
  return String.fromCharCodes(out);
}

/// Lower-case, optional accent fold, final sigma -> sigma, whitespace collapse.
String normalize(String text, {bool foldAccents = true}) {
  var out = composeGreek(text).toLowerCase();
  if (foldAccents) out = foldDiacritics(out);
  out = out.replaceAll('ς', 'σ');
  return out.replaceAll(_ws, ' ').trim();
}

/// Splits on word characters (letters, digits, underscore) after normalising.
List<String> tokenize(String text, {bool foldAccents = true}) =>
    _word.allMatches(normalize(text, foldAccents: foldAccents)).map((m) => m.group(0)!).toList();

bool isGreekLetter(int cp) =>
    _letter.hasMatch(String.fromCharCode(cp)) && ((cp >= 0x0370 && cp <= 0x03FF) || (cp >= 0x1F00 && cp <= 0x1FFF));

/// Share of Greek letters among all letters; 0.0 when there are no letters.
double greekRatio(String text) {
  var letters = 0;
  var greek = 0;
  for (final cp in text.runes) {
    if (_letter.hasMatch(String.fromCharCode(cp))) {
      letters++;
      if (isGreekLetter(cp)) greek++;
    }
  }
  return letters == 0 ? 0.0 : greek / letters;
}

/// 'greek', 'latin', 'mixed' or 'none' (>=0.9 one script; Greeklish counts as latin).
String detectScript(String text) {
  if (!_letter.hasMatch(text)) return 'none';
  final g = greekRatio(text);
  if (g >= 0.9) return 'greek';
  if (g <= 0.1) return 'latin';
  return 'mixed';
}
