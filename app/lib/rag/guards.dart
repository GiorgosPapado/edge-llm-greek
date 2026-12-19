import 'normalize.dart';

/// Cheap output guards and the not-found gate. Pure functions, no LLM calls.

/// True when some word n-gram occurs more than [maxRepeats] times and covers over [maxShare] of the text.
/// Texts shorter than 2*[ngram] words are never flagged.
bool degenerateRepetition(String text, {int ngram = 3, int maxRepeats = 4, double maxShare = 0.5}) {
  final words = tokenize(text);
  if (words.length < 2 * ngram) return false;
  final grams = <String, int>{};
  var count = 0;
  for (var i = 0; i <= words.length - ngram; i++) {
    final key = words.sublist(i, i + ngram).join('\u0000');
    final n = (grams[key] ?? 0) + 1;
    grams[key] = n;
    if (n > count) count = n;
  }
  return count > maxRepeats && count * ngram / words.length > maxShare;
}

/// True when the answer is (almost) a verbatim copy of the context: its longest contiguous run of
/// context words covers at least [minShare] of the answer, and the answer has at least [minWords] words.
bool contextDump(String answer, String context, {int minWords = 20, double minShare = 0.8}) {
  final a = tokenize(answer);
  final c = tokenize(context);
  if (a.length < minWords || c.isEmpty) return false;
  final positions = <String, List<int>>{};
  for (var j = 0; j < c.length; j++) {
    positions.putIfAbsent(c[j], () => []).add(j);
  }
  var best = 0;
  var prev = <int, int>{};
  for (final w in a) {
    final cur = <int, int>{};
    for (final j in positions[w] ?? const <int>[]) {
      final run = (prev[j - 1] ?? 0) + 1;
      cur[j] = run;
      if (run > best) best = run;
    }
    prev = cur;
  }
  return best / a.length >= minShare;
}

/// True when at least [minRatio] of the letters are Greek.
bool greekScriptOk(String text, {double minRatio = 0.9}) => greekRatio(text) >= minRatio;

/// True when the answer shares at least one normalised word n-gram with the context.
/// LEXICAL OVERLAP only: it does not show that the answer cites a source or that the context supports it.
bool lexicalOverlapWithContext(String answer, String context, {int n = 4}) {
  final a = tokenize(answer);
  final c = tokenize(context);
  if (a.length < n || c.length < n) return false;
  final ctx = <String>{for (var i = 0; i <= c.length - n; i++) c.sublist(i, i + n).join('\u0000')};
  for (var i = 0; i <= a.length - n; i++) {
    if (ctx.contains(a.sublist(i, i + n).join('\u0000'))) return true;
  }
  return false;
}

/// Not-found gate: true (refuse to answer) when there is no hit or the best score is below [threshold].
bool notFound(double? bestScore, double threshold) => bestScore == null || bestScore < threshold;
