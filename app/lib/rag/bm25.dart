import 'dart:math' as math;

import 'normalize.dart';

/// Okapi BM25 (k1=1.5, b=0.75 by default), idf = ln(1 + (N - df + 0.5) / (df + 0.5)).
/// Loads the `bm25.json` written by the Python bundle (`BM25Index.to_dict`).
class Bm25Index {
  Bm25Index({this.k1 = 1.5, this.b = 0.75, this.foldAccents = true, List<int>? docLen, Map<String, Map<int, int>>? postings})
      : docLen = docLen ?? <int>[],
        postings = postings ?? <String, Map<int, int>>{};

  final double k1;
  final double b;
  final bool foldAccents;
  final List<int> docLen;
  final Map<String, Map<int, int>> postings;

  factory Bm25Index.build(List<String> texts, {double k1 = 1.5, double b = 0.75, bool foldAccents = true}) {
    final idx = Bm25Index(k1: k1, b: b, foldAccents: foldAccents);
    for (var i = 0; i < texts.length; i++) {
      final tokens = tokenize(texts[i], foldAccents: foldAccents);
      idx.docLen.add(tokens.length);
      final tf = <String, int>{};
      for (final t in tokens) {
        tf[t] = (tf[t] ?? 0) + 1;
      }
      tf.forEach((term, n) => idx.postings.putIfAbsent(term, () => <int, int>{})[i] = n);
    }
    return idx;
  }

  factory Bm25Index.fromJson(Map<String, dynamic> data) {
    final posts = <String, Map<int, int>>{};
    (data['postings'] as Map<String, dynamic>).forEach((term, p) {
      posts[term] = {for (final e in (p as Map<String, dynamic>).entries) int.parse(e.key): (e.value as num).toInt()};
    });
    return Bm25Index(
      k1: (data['k1'] as num).toDouble(),
      b: (data['b'] as num).toDouble(),
      foldAccents: data['fold_accents'] as bool,
      docLen: [for (final n in data['doc_len'] as List) (n as num).toInt()],
      postings: posts,
    );
  }

  Map<String, dynamic> toJson() => {
        'k1': k1,
        'b': b,
        'fold_accents': foldAccents,
        'doc_len': docLen,
        'postings': {
          for (final e in postings.entries) e.key: {for (final d in e.value.entries) '${d.key}': d.value},
        },
      };

  int get nDocs => docLen.length;

  double get avgdl => docLen.isEmpty ? 0.0 : docLen.fold<int>(0, (a, b) => a + b) / docLen.length;

  double idf(String term) {
    final df = postings[term]?.length ?? 0;
    return math.log(1.0 + (nDocs - df + 0.5) / (df + 0.5));
  }

  /// Score of every document (0.0 for documents sharing no query term).
  List<double> scores(String query) {
    final out = List<double>.filled(nDocs, 0.0);
    final a = avgdl == 0.0 ? 1.0 : avgdl;
    for (final term in tokenize(query, foldAccents: foldAccents).toSet()) {
      final post = postings[term];
      if (post == null || post.isEmpty) continue;
      final w = idf(term);
      post.forEach((doc, tf) {
        final norm = k1 * (1.0 - b + b * docLen[doc] / a);
        out[doc] += w * tf * (k1 + 1.0) / (tf + norm);
      });
    }
    return out;
  }

  /// Top-k (doc index, score) with score > 0; ties broken by lower index.
  List<({int index, double score})> topK(String query, [int k = 10]) {
    final s = scores(query);
    final ranked = [
      for (var i = 0; i < s.length; i++)
        if (s[i] > 0) (index: i, score: s[i]),
    ]..sort((x, y) {
        final c = y.score.compareTo(x.score);
        return c != 0 ? c : x.index.compareTo(y.index);
      });
    return ranked.take(k).toList();
  }
}
