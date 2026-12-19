/// Unigram (SentencePiece-style) tokenizer matching the Hugging Face `tokenizers` pipeline of
/// `intfloat/multilingual-e5-small` (XLM-R tokenizer: Precompiled charsmap + space collapse, Metaspace
/// pre-tokenizer, Unigram model, `<s> ... </s>` template, max 512).
///
/// Pinned reference: HF repo `intfloat/multilingual-e5-small`, revision
/// `614241f622f53c4eeff9890bdc4f31cfecc418b3` (`tokenizer.json`), reference library `tokenizers` 0.23.3.
/// Conformance vectors: `tests/fixtures/conformance/tokenizer_e5_small.json` (generator `generate_tokenizer.py`).
///
/// Where the vocabulary comes from: the app does NOT bundle it. The 250k-piece vocabulary is a tokenizer dump and is
/// never committed; `python scripts/build_tokenizer_asset.py` builds `models/multilingual-e5-small/tokenizer.edgetok`
/// (EDGETOK1, ~5.3 MB) from the pinned `tokenizer.json`, and that file ships next to the model weights at
/// provisioning time. Only an invented toy vocabulary is committed (tests/fixtures/conformance/tokenizer_toy.edgetok).
///
/// Pipeline per input (mirrors `tokenizers`):
///  1. split the RAW text on added special tokens (`<s>`, `<pad>`, `</s>`, `<unk>`, `<mask>`), which map to their ids;
///  2. per remaining segment: normalise (charsmap, then collapse runs of spaces), Metaspace (space -> U+2581, prefix
///     U+2581 unless already first, split before every U+2581), Unigram Viterbi per word;
///  3. consecutive unknown characters fuse into one `<unk>`;
///  4. truncate the content to `maxLength - 2`, wrap in `<s>` ... `</s>`, optionally right-pad with `<pad>`.
///
/// Known differences from the reference (each pinned by a test, never loosened): see
/// `test/embed/tokenizer_conformance_test.dart` (grapheme segmentation uses the Dart runtime's Unicode tables).
// ignore_for_file: prefer_initializing_formals
library;

import 'dart:convert';
import 'dart:typed_data';

import 'charsmap.dart';

const String _meta = '▁';
const double _unkPenalty = 10.0;

/// Token ids plus attention mask (1 = real token, 0 = padding).
class TokenizerOutput {
  const TokenizerOutput(this.ids, this.attentionMask);
  final List<int> ids;
  final List<int> attentionMask;
}

class EdgeTokenizer {
  EdgeTokenizer._({
    required this.header,
    required CharsMap? charsMap,
    required Map<String, int> pieceIds,
    required Float64List scores,
    required this.maxPieceLength,
  })  : _charsMap = charsMap,
        _pieceIds = pieceIds,
        _scores = scores {
    var min = double.infinity;
    for (final s in scores) {
      if (s < min) min = s;
    }
    _unkScore = min - _unkPenalty;
    final added = (header['added_tokens'] as Map).cast<String, int>();
    _added = added.entries.toList()..sort((a, b) => b.key.length.compareTo(a.key.length));
    unkId = header['unk_id'] as int;
    bosId = added['<s>']!;
    eosId = added['</s>']!;
    padId = added['<pad>']!;
    defaultMaxLength = header['max_length'] as int;
    _collapse = header['collapse_spaces'] as bool;
  }

  /// Parses an EDGETOK1 asset (see `scripts/build_tokenizer_asset.py`).
  factory EdgeTokenizer.fromBytes(Uint8List bytes) {
    final bd = ByteData.sublistView(bytes);
    if (bytes.length < 16 || ascii.decode(bytes.sublist(0, 8), allowInvalid: true) != 'EDGETOK1') {
      throw const FormatException('not an EDGETOK1 tokenizer asset');
    }
    var pos = 8;
    final hLen = bd.getUint32(pos, Endian.little);
    pos += 4;
    final header = jsonDecode(utf8.decode(bytes.sublist(pos, pos + hLen))) as Map<String, dynamic>;
    pos += hLen;
    final cLen = bd.getUint32(pos, Endian.little);
    pos += 4;
    final charsMap = cLen == 0 ? null : CharsMap.fromBytes(Uint8List.fromList(bytes.sublist(pos, pos + cLen)));
    pos += cLen;
    final n = header['n_pieces'] as int;
    final ids = <String, int>{};
    final scores = Float64List(n);
    var maxLen = 1;
    for (var i = 0; i < n; i++) {
      final len = bd.getUint16(pos, Endian.little);
      pos += 2;
      final piece = utf8.decode(Uint8List.sublistView(bytes, pos, pos + len));
      pos += len;
      scores[i] = bd.getFloat64(pos, Endian.little);
      pos += 8;
      // First occurrence wins on duplicates (the pinned vocabulary has none).
      ids.putIfAbsent(piece, () => i);
      final cpLen = piece.runes.length;
      if (cpLen > maxLen) maxLen = cpLen;
    }
    if (pos != bytes.length) throw const FormatException('trailing bytes in tokenizer asset');
    return EdgeTokenizer._(header: header, charsMap: charsMap, pieceIds: ids, scores: scores, maxPieceLength: maxLen);
  }

  final Map<String, dynamic> header;
  final CharsMap? _charsMap;
  final Map<String, int> _pieceIds;
  final Float64List _scores;
  final int maxPieceLength;
  late final double _unkScore;
  late final List<MapEntry<String, int>> _added;
  late final bool _collapse;
  late final int unkId, bosId, eosId, padId, defaultMaxLength;

  int get vocabSize => _scores.length;

  /// Token ids of [text] without special tokens added by the template and without truncation.
  List<int> encodeContent(String text) {
    final ids = <int>[];
    var from = 0;
    while (true) {
      var at = -1;
      MapEntry<String, int>? hit;
      for (final t in _added) {
        final i = text.indexOf(t.key, from);
        if (i >= 0 && (at < 0 || i < at)) {
          at = i;
          hit = t;
        }
      }
      if (hit == null) {
        _encodeSegment(text.substring(from), ids);
        return ids;
      }
      _encodeSegment(text.substring(from, at), ids);
      ids.add(hit.value);
      from = at + hit.key.length;
    }
  }

  /// `<s>` + content (truncated so the total is at most [maxLength]) + `</s>`, right-padded with `<pad>` to [padTo].
  TokenizerOutput encode(String text, {int? maxLength, int? padTo}) {
    final limit = maxLength ?? defaultMaxLength;
    final content = encodeContent(text);
    final room = limit - 2 < 0 ? 0 : limit - 2;
    final body = content.length > room ? content.sublist(0, room) : content;
    final ids = <int>[bosId, ...body, eosId];
    final mask = List<int>.filled(ids.length, 1, growable: true);
    if (padTo != null) {
      while (ids.length < padTo) {
        ids.add(padId);
        mask.add(0);
      }
    }
    return TokenizerOutput(ids, mask);
  }

  /// Batch encode; every row is padded to [padTo], or to the longest row when [padTo] is null.
  List<TokenizerOutput> encodeBatch(List<String> texts, {int? maxLength, int? padTo}) {
    final rows = [for (final t in texts) encode(t, maxLength: maxLength)];
    final width = padTo ?? rows.fold<int>(0, (a, r) => r.ids.length > a ? r.ids.length : a);
    return [
      for (final r in rows)
        TokenizerOutput(
          [...r.ids, ...List<int>.filled(width > r.ids.length ? width - r.ids.length : 0, padId)],
          [...r.attentionMask, ...List<int>.filled(width > r.ids.length ? width - r.ids.length : 0, 0)],
        ),
    ];
  }

  /// Code points of [s]; lone surrogates become U+FFFD (what a UTF-8 round trip does to them).
  static List<int> _scalars(String s) {
    final out = <int>[];
    final u = s.codeUnits;
    for (var i = 0; i < u.length; i++) {
      final c = u[i];
      if (c >= 0xD800 && c <= 0xDBFF && i + 1 < u.length && u[i + 1] >= 0xDC00 && u[i + 1] <= 0xDFFF) {
        out.add(0x10000 + ((c - 0xD800) << 10) + (u[i + 1] - 0xDC00));
        i++;
      } else if (c >= 0xD800 && c <= 0xDFFF) {
        out.add(0xFFFD);
      } else {
        out.add(c);
      }
    }
    return out;
  }

  /// Normalised text of [segment] (exposed for conformance tests).
  String normalize(String segment) {
    final cps = _scalars(segment);
    var s = _charsMap == null ? String.fromCharCodes(cps) : _charsMap.normalize(cps);
    if (_collapse) s = s.replaceAll(RegExp(' {2,}'), ' ');
    return s;
  }

  void _encodeSegment(String segment, List<int> out) {
    if (segment.isEmpty) return;
    final norm = normalize(segment);
    if (norm.isEmpty) return;
    var meta = norm.replaceAll(' ', _meta);
    if (!meta.startsWith(_meta)) meta = '$_meta$meta';
    final cps = meta.runes.toList();
    final metaCp = _meta.runes.first;
    var start = 0;
    for (var i = 1; i <= cps.length; i++) {
      if (i == cps.length || cps[i] == metaCp) {
        _viterbi(cps, start, i, out);
        start = i;
      }
    }
  }

  /// Best segmentation of `w[from..to)`; ties keep the earliest-starting piece, like the reference lattice.
  void _viterbi(List<int> w, int from, int to, List<int> out) {
    final n = to - from;
    final best = List<double>.filled(n + 1, double.negativeInfinity);
    final prev = List<int>.filled(n + 1, -1);
    final pid = List<int>.filled(n + 1, -1);
    best[0] = 0.0;
    for (var i = 0; i < n; i++) {
      var single = false;
      final maxL = n - i < maxPieceLength ? n - i : maxPieceLength;
      for (var l = 1; l <= maxL; l++) {
        final id = _pieceIds[String.fromCharCodes(w, from + i, from + i + l)];
        if (id == null) continue;
        if (l == 1) single = true;
        final cand = best[i] + _scores[id];
        if (cand > best[i + l]) {
          best[i + l] = cand;
          prev[i + l] = i;
          pid[i + l] = id;
        }
      }
      if (!single) {
        final cand = best[i] + _unkScore;
        if (cand > best[i + 1]) {
          best[i + 1] = cand;
          prev[i + 1] = i;
          pid[i + 1] = unkId;
        }
      }
    }
    final rev = <int>[];
    for (var j = n; j > 0; j = prev[j]) {
      rev.add(pid[j]);
    }
    var lastUnk = false;
    for (final id in rev.reversed) {
      final isUnk = id == unkId;
      if (!(isUnk && lastUnk)) out.add(id);
      lastUnk = isUnk;
    }
  }
}
