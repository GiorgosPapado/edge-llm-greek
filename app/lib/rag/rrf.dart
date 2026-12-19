const int rrfK = 60;

/// Reciprocal Rank Fusion: score(id) = sum 1 / (k + rank), rank from 1.
/// Ties are broken by first appearance (ranking order, then position).
List<({Object id, double score})> rrf(List<List<Object>> rankings, {int k = rrfK, int? topK}) {
  final scores = <Object, double>{};
  final firstSeen = <Object, int>{};
  for (final ranking in rankings) {
    for (var i = 0; i < ranking.length; i++) {
      final item = ranking[i];
      scores[item] = (scores[item] ?? 0.0) + 1.0 / (k + i + 1);
      firstSeen.putIfAbsent(item, () => firstSeen.length);
    }
  }
  final fused = [for (final e in scores.entries) (id: e.key, score: e.value)]..sort((x, y) {
      final c = y.score.compareTo(x.score);
      return c != 0 ? c : firstSeen[x.id]!.compareTo(firstSeen[y.id]!);
    });
  return topK == null ? fused : fused.take(topK).toList();
}
