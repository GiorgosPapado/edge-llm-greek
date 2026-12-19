import 'bundle.dart';
import 'dense.dart';
import 'gate.dart';
import 'guards.dart' as guards;
import 'normalize.dart';
import 'rrf.dart';

/// (question, context passages) -> answer. Injected; the real model lives behind the LlmRuntime.
typedef Generator = Future<String> Function(String question, List<String> passages);

/// Optional query rewriting for retrieval ONLY (e.g. Greeklish -> Greek). Returns one or several variants; all are
/// retrieved and fused. The generator still sees the original question.
typedef QueryTransform = Future<List<String>> Function(String question);

/// Placeholder from the reference server; NOT calibrated on Greek agronomy data. Used when the bundle has no gate block.
const double defaultMinDenseScore = defaultCosineThreshold;

class RagResult {
  const RagResult({
    required this.queryNormalised,
    required this.hits,
    required this.bestScore,
    required this.notFound,
    this.answer,
    this.guardFlags = const {},
    this.gate = const {},
    this.queryVariants = const [],
    this.retrieved = const [],
  });

  final String queryNormalised;
  final List<Chunk> hits;
  /// Best dense cosine over query variants (S1), whatever the gate score is.
  final double? bestScore;
  final bool notFound;
  final String? answer;
  final Map<String, bool> guardFlags;
  /// Gate used: score_name, score (absent = no hit), threshold, status, results_file; legacy `calibrated`.
  final Map<String, Object> gate;
  final List<String> queryVariants;

  /// The top-k chunks that retrieval returned, kept even when the gate refused them ([hits] is empty then). For
  /// diagnostics (smoke test) only: a refused answer never shows them.
  final List<Chunk> retrieved;
}

/// Linear pipeline: [query_transform] -> hybrid retrieve (BM25 + dense, RRF) -> not-found gate -> generate -> guards.
class RagPipeline {
  RagPipeline(
    this.bundle,
    this.embedder, {
    this.generator,
    this.topK = 4,
    this.candidates = 20,
    double? minDenseScore,
    GateConfig? gate,
    this.queryTransform,
  }) {
    if (gate != null) {
      this.gate = gate;
    } else if (minDenseScore != null) {
      this.gate = GateConfig.placeholder(minDenseScore);
    } else {
      final (g, why) = resolveBundleGate(bundle.manifest.gate, bundle.manifest.corpusFingerprint);
      this.gate = g;
      gateFallback = why;
    }
  }

  final Bundle bundle;
  final Embedder embedder;
  final Generator? generator;
  final int topK;
  final int candidates;

  /// Precedence: explicit [gate] > legacy [minDenseScore] (placeholder status) > the bundle's block > placeholder.
  late final GateConfig gate;

  /// Why the bundle's gate block was not used (`fallback*` constants in gate.dart), or null.
  String? gateFallback;
  final QueryTransform? queryTransform;

  /// Legacy alias of the gate threshold (a cosine only when the gate score is `cosine`).
  double get minDenseScore => gate.threshold;

  Map<String, Object> settings() => {
        'top_k': topK,
        'candidates': candidates,
        'gate_score': gate.score,
        'gate_threshold': gate.threshold,
        'gate_status': gate.status,
        'gate_results_file': ?gate.resultsFile,
        'gate_fallback': ?gateFallback,
        'min_dense_score': gate.threshold, // legacy, kept for one release
        'min_dense_score_calibrated': gate.calibrated, // legacy, derived from the status
      };

  Map<String, Object> _gate(double? score) => {
        'score_name': gate.score,
        'score': ?score,
        'threshold': gate.threshold,
        'status': gate.status,
        'results_file': ?gate.resultsFile,
        'fallback': ?gateFallback,
        'calibrated': gate.calibrated, // legacy, derived from the status
        if (gate.score == scoreCosine) 'min_dense_score': gate.threshold, // legacy
      };

  Future<List<String>> _variants(String question) async {
    if (queryTransform == null) return [question];
    final out = <String>{for (final v in await queryTransform!(question)) if (v.trim().isNotEmpty) v}.toList();
    return out.isEmpty ? [question] : out;
  }

  Future<({List<Chunk> hits, double? best, double? score})> _retrieve(List<String> variants) async {
    final rankings = <List<Object>>[];
    final perVariant = <List<double>>[];
    for (final q in variants) {
      rankings.add([for (final h in bundle.bm25.topK(q, candidates)) h.index]);
      final dense = await bundle.dense.search(q, embedder, candidates);
      rankings.add([for (final h in dense) h.index]);
      perVariant.add([for (final h in dense) h.score]);
    }
    final fused = rrf(rankings, topK: topK);
    return (
      hits: [for (final f in fused) bundle.chunks[f.id as int]],
      best: bestOverVariants([for (final c in perVariant) bestCosine(c)]),
      score: gate.scoreOf(perVariant),
    );
  }

  /// Hybrid retrieval; returns the top-k chunks and the best dense cosine (the not-found gate score).
  Future<({List<Chunk> hits, double? best})> retrieve(String question) async {
    final r = await _retrieve(await _variants(question));
    return (hits: r.hits, best: r.best);
  }

  Future<RagResult> run(String question) async {
    final variants = await _variants(question);
    final r = await _retrieve(variants);
    final qNorm = normalize(question, foldAccents: bundle.bm25.foldAccents);
    final g = _gate(r.score);
    if (refuses(r.score, gate.threshold) || r.hits.isEmpty) {
      return RagResult(queryNormalised: qNorm, hits: const [], bestScore: r.best, notFound: true, gate: g, queryVariants: variants, retrieved: r.hits);
    }
    final gen = generator;
    if (gen == null) {
      return RagResult(queryNormalised: qNorm, hits: r.hits, bestScore: r.best, notFound: false, gate: g, queryVariants: variants, retrieved: r.hits);
    }
    final passages = [for (final h in r.hits) h.text];
    final answer = await gen(question, passages);
    final context = passages.join('\n');
    return RagResult(
      queryNormalised: qNorm,
      hits: r.hits,
      bestScore: r.best,
      notFound: false,
      answer: answer,
      guardFlags: {
        'degenerate_repetition': guards.degenerateRepetition(answer),
        'context_dump': guards.contextDump(answer, context),
        'non_greek': !guards.greekScriptOk(answer),
        'no_context_overlap': !guards.lexicalOverlapWithContext(answer, context),
      },
      gate: g,
      queryVariants: variants,
      retrieved: r.hits,
    );
  }
}
