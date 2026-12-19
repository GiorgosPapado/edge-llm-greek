/// Retrieval-side query rewriting built on the Greeklish engine. The original question is never altered anywhere
/// else: the chat shows and stores it as typed, and the generator sees it as typed.
library;

import '../rag/normalize.dart' show normalize;
import '../rag/pipeline.dart' show QueryTransform;
import 'greeklish.dart';

/// Query variants to retrieve with, for one processed question.
///
/// - Greek or English (nothing transliterated): exactly `[original]`, so retrieval is unchanged.
/// - Greeklish: the transliterated text first (accented display forms from the corpus vocabulary), then the original
///   as typed, so Latin-script passages in the index stay reachable. Ambiguous detections add the other reading.
List<String> retrievalVariants(GreeklishResult r) {
  final original = r.original;
  final origKey = normalize(original);
  final out = <String>[];
  void add(String v) {
    if (v.trim().isNotEmpty && !out.contains(v)) out.add(v);
  }

  for (final m in r.matchingTexts) {
    if (m == origKey) {
      add(original);
    } else if (m == normalize(r.convertedText)) {
      add(r.convertedText);
    } else {
      add(m);
    }
  }
  if (out.isEmpty || !out.contains(original)) add(original);
  return out;
}

/// A [QueryTransform] using [vocab] (built from the loaded index chunks).
QueryTransform greeklishQueryTransform(Vocabulary vocab) =>
    (question) async => retrievalVariants(process(question, vocab: vocab));
