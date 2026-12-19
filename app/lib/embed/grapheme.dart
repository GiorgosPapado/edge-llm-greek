/// Extended grapheme cluster segmentation (UAX #29) over code points, as far as the Hugging Face `tokenizers`
/// precompiled normaliser needs it: that normaliser looks up whole grapheme clusters first (`unicode-segmentation`).
///
/// Dart has no segmentation in the SDK, so the Grapheme_Cluster_Break classes are derived from `RegExp` Unicode
/// properties (the Dart runtime's Unicode version, not Rust's). Known limitations, pinned in
/// `test/embed/tokenizer_conformance_test.dart` where they could be measured:
///  - GB9c (Indic conjunct breaks, Unicode 15.1) is not implemented;
///  - the Prepend class is a fixed list (Unicode 15);
///  - the Unicode version of `\p{...}` in the Dart runtime may differ from the Rust crate for newly assigned
///    code points (only matters for characters added in the last two Unicode versions).
library;

enum _Gcb { other, cr, lf, control, extend, zwj, regionalIndicator, prepend, spacingMark, l, v, t, lv, lvt, pictographic }

// ignore: valid_regexps (Unicode binary properties are valid at runtime; pinned by the conformance tests)
final RegExp _extendRe = RegExp(r'[\p{Grapheme_Extend}\p{Emoji_Modifier}]', unicode: true);
final RegExp _spacingRe = RegExp(r'\p{Mc}', unicode: true);
final RegExp _controlRe = RegExp(r'[\p{Cc}\p{Cf}\p{Zl}\p{Zp}]', unicode: true);
// ignore: valid_regexps (see above)
final RegExp _pictRe = RegExp(r'\p{Extended_Pictographic}', unicode: true);
final Map<int, _Gcb> _cache = <int, _Gcb>{};

bool _isPrepend(int cp) =>
    (cp >= 0x0600 && cp <= 0x0605) ||
    cp == 0x06DD ||
    cp == 0x070F ||
    cp == 0x0890 ||
    cp == 0x0891 ||
    cp == 0x08E2 ||
    cp == 0x0D4E ||
    cp == 0x110BD ||
    cp == 0x110CD ||
    cp == 0x111C2 ||
    cp == 0x111C3 ||
    cp == 0x1193F ||
    cp == 0x11941 ||
    cp == 0x11A3A ||
    (cp >= 0x11A84 && cp <= 0x11A89) ||
    cp == 0x11D46 ||
    cp == 0x11F02;

_Gcb _hangul(int cp) {
  if ((cp >= 0x1100 && cp <= 0x115F) || (cp >= 0xA960 && cp <= 0xA97C)) return _Gcb.l;
  if ((cp >= 0x1160 && cp <= 0x11A7) || (cp >= 0xD7B0 && cp <= 0xD7C6)) return _Gcb.v;
  if ((cp >= 0x11A8 && cp <= 0x11FF) || (cp >= 0xD7CB && cp <= 0xD7FB)) return _Gcb.t;
  if (cp >= 0xAC00 && cp <= 0xD7A3) return (cp - 0xAC00) % 28 == 0 ? _Gcb.lv : _Gcb.lvt;
  return _Gcb.other;
}

_Gcb _classify(int cp) {
  if (cp == 0x0D) return _Gcb.cr;
  if (cp == 0x0A) return _Gcb.lf;
  if (cp < 0x300) return (cp < 0x20 || (cp >= 0x7F && cp <= 0x9F) || cp == 0xAD) ? _Gcb.control : _Gcb.other;
  return _cache.putIfAbsent(cp, () => _classifySlow(cp));
}

_Gcb _classifySlow(int cp) {
  if (cp == 0x200D) return _Gcb.zwj;
  if (_isPrepend(cp)) return _Gcb.prepend;
  final s = String.fromCharCode(cp);
  if (_extendRe.hasMatch(s)) return _Gcb.extend;
  if (_spacingRe.hasMatch(s) || cp == 0x0E33 || cp == 0x0EB3) return _Gcb.spacingMark;
  if (_controlRe.hasMatch(s)) return _Gcb.control;
  final h = _hangul(cp);
  if (h != _Gcb.other) return h;
  if (cp >= 0x1F1E6 && cp <= 0x1F1FF) return _Gcb.regionalIndicator;
  if (_pictRe.hasMatch(s)) return _Gcb.pictographic;
  return _Gcb.other;
}

/// Start offsets of each extended grapheme cluster of [cps], plus a final entry `cps.length`.
List<int> graphemeBoundaries(List<int> cps) {
  final starts = <int>[];
  final n = cps.length;
  if (n == 0) return [0];
  starts.add(0);
  var riRun = 0; // regional indicators seen in the current run (GB12/13)
  var pictSeq = false; // ExtPict Extend* seen, so a following ZWJ + ExtPict stays joined (GB11)
  var pictZwj = false; // ExtPict Extend* ZWJ just seen
  var prev = _classify(cps[0]);
  riRun = prev == _Gcb.regionalIndicator ? 1 : 0;
  pictSeq = prev == _Gcb.pictographic;
  for (var i = 1; i < n; i++) {
    final cur = _classify(cps[i]);
    final joined = _joins(prev, cur, riRun, pictZwj);
    if (!joined) starts.add(i);
    // update trackers
    riRun = cur == _Gcb.regionalIndicator ? (joined ? riRun + 1 : 1) : 0;
    pictZwj = pictSeq && cur == _Gcb.zwj;
    if (cur == _Gcb.pictographic) {
      pictSeq = true;
    } else if (!(pictSeq && (cur == _Gcb.extend || cur == _Gcb.zwj))) {
      pictSeq = false;
    }
    prev = cur;
  }
  starts.add(n);
  return starts;
}

bool _joins(_Gcb prev, _Gcb cur, int riRun, bool pictZwj) {
  if (prev == _Gcb.cr && cur == _Gcb.lf) return true; // GB3
  if (prev == _Gcb.control || prev == _Gcb.cr || prev == _Gcb.lf) return false; // GB4
  if (cur == _Gcb.control || cur == _Gcb.cr || cur == _Gcb.lf) return false; // GB5
  if (prev == _Gcb.l && (cur == _Gcb.l || cur == _Gcb.v || cur == _Gcb.lv || cur == _Gcb.lvt)) return true; // GB6
  if ((prev == _Gcb.lv || prev == _Gcb.v) && (cur == _Gcb.v || cur == _Gcb.t)) return true; // GB7
  if ((prev == _Gcb.lvt || prev == _Gcb.t) && cur == _Gcb.t) return true; // GB8
  if (cur == _Gcb.extend || cur == _Gcb.zwj) return true; // GB9
  if (cur == _Gcb.spacingMark) return true; // GB9a
  if (prev == _Gcb.prepend) return true; // GB9b
  if (pictZwj && cur == _Gcb.pictographic) return true; // GB11
  if (prev == _Gcb.regionalIndicator && cur == _Gcb.regionalIndicator && riRun.isOdd) return true; // GB12/13
  return false;
}
