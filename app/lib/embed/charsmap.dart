/// Port of the Hugging Face `tokenizers` `Precompiled` normaliser (sentencepiece `precompiled_charsmap`): a darts
/// double-array trie mapping UTF-8 byte strings to replacement strings stored in a NUL-separated pool.
///
/// Behaviour copied from the Rust implementation, as measured against it (not from sentencepiece's own normaliser,
/// which differs): the text is cut into extended grapheme clusters; a cluster shorter than 6 UTF-8 bytes is looked up
/// whole (a hit replaces the WHOLE cluster, so trailing combining marks the rule did not cover are dropped); otherwise
/// each code point is looked up on its own and kept unchanged on a miss.
library;

import 'dart:convert';
import 'dart:typed_data';

import 'grapheme.dart';

class CharsMap {
  CharsMap._(this._units, this._pool);

  /// [blob]: u32 LE trie size in bytes, the trie units (u32 LE each), then the normalised-string pool.
  factory CharsMap.fromBytes(Uint8List blob) {
    if (blob.length < 4) throw const FormatException('charsmap too short');
    final bd = ByteData.sublistView(blob);
    final trieBytes = bd.getUint32(0, Endian.little);
    if (trieBytes % 4 != 0 || 4 + trieBytes > blob.length) throw const FormatException('charsmap trie size invalid');
    final units = Uint32List(trieBytes ~/ 4);
    for (var i = 0; i < units.length; i++) {
      units[i] = bd.getUint32(4 + 4 * i, Endian.little);
    }
    return CharsMap._(units, Uint8List.sublistView(blob, 4 + trieBytes));
  }

  final Uint32List _units;
  final Uint8List _pool;
  final Map<int, String> _decoded = <int, String>{};

  static int _offset(int unit) => (unit >> 10) << ((unit & 0x200) >> 6);

  /// Pool index of the FIRST (shortest) key that is a prefix of `key[from..to)`, or -1.
  int _firstPrefix(Uint8List key) {
    if (_units.isEmpty) return -1;
    var node = _offset(_units[0]);
    for (var i = 0; i < key.length; i++) {
      node ^= key[i];
      if (node >= _units.length) return -1;
      final unit = _units[node];
      if ((unit & 0x800000FF) != key[i]) return -1;
      node ^= _offset(unit);
      if ((unit >> 8) & 1 == 1) {
        if (node >= _units.length) return -1;
        return _units[node] & 0x7FFFFFFF;
      }
    }
    return -1;
  }

  String _value(int index) => _decoded.putIfAbsent(index, () {
    var end = index;
    while (end < _pool.length && _pool[end] != 0) {
      end++;
    }
    return utf8.decode(_pool.sublist(index, end), allowMalformed: true);
  });

  static Uint8List _utf8(List<int> cps, int from, int to) {
    final out = <int>[];
    for (var i = from; i < to; i++) {
      final c = cps[i];
      if (c < 0x80) {
        out.add(c);
      } else if (c < 0x800) {
        out..add(0xC0 | (c >> 6))..add(0x80 | (c & 0x3F));
      } else if (c < 0x10000) {
        out..add(0xE0 | (c >> 12))..add(0x80 | ((c >> 6) & 0x3F))..add(0x80 | (c & 0x3F));
      } else {
        out
          ..add(0xF0 | (c >> 18))
          ..add(0x80 | ((c >> 12) & 0x3F))
          ..add(0x80 | ((c >> 6) & 0x3F))
          ..add(0x80 | (c & 0x3F));
      }
    }
    return Uint8List.fromList(out);
  }

  /// Normalises [cps] (Unicode scalar values; the caller replaces lone surrogates first).
  String normalize(List<int> cps) {
    final out = StringBuffer();
    final bounds = graphemeBoundaries(cps);
    for (var g = 0; g + 1 < bounds.length; g++) {
      final from = bounds[g], to = bounds[g + 1];
      final key = _utf8(cps, from, to);
      if (key.length < 6) {
        final hit = _firstPrefix(key);
        if (hit >= 0) {
          out.write(_value(hit));
          continue;
        }
      }
      for (var i = from; i < to; i++) {
        final hit = to - from == 1 && key.length < 6 ? -1 : _firstPrefix(_utf8(cps, i, i + 1));
        out.write(hit >= 0 ? _value(hit) : String.fromCharCode(cps[i]));
      }
    }
    return out.toString();
  }
}
