/// Device-adaptive model choice. Mirrors src/edge_llm/predictor/select.py
/// (same budgets, safety margin, inclusive limits; unscored candidates are
/// allowed but flagged) using
/// per-tier ridge coefficients exported from the Python predictor.
///
/// Predictions are estimates, not measurements; a short probe cannot see
/// thermal throttling, so the safety margin must be justified by the P3
/// sustained runs.
library;

import 'dart:convert';
import 'dart:math' as math;

import 'device_info.dart';

class Budget {
  const Budget({
    this.ramFraction = 0.40,
    this.ttftP50S = 4.0,
    this.ttftP95S = 8.0,
    this.minDecodeTps = 8.0,
    this.promptTokens = 2000,
    this.ctx = 4096,
    this.storageFactor = 2.0,
  });
  final double ramFraction;
  final double ttftP50S;
  final double ttftP95S;
  final double minDecodeTps;
  final int promptTokens;
  final int ctx;

  /// Free storage must be at least this multiple of the download (plan P6).
  final double storageFactor;
}

class Candidate {
  const Candidate({
    required this.name,
    required this.quant,
    required this.paramsB,
    required this.bitsPerWeight,
    required this.nLayers,
    required this.nKvHeads,
    required this.headDim,
    this.kvBits = 16.0,
    this.quality,
    this.downloadGb,
    this.sizeBytes,
  });

  factory Candidate.fromJson(Map<String, dynamic> j) => Candidate(
    name: j['model'] as String,
    quant: j['quant'] as String,
    paramsB: (j['params_b'] as num).toDouble(),
    bitsPerWeight: (j['bits_per_weight'] as num).toDouble(),
    nLayers: j['n_layers'] as int,
    nKvHeads: j['n_kv_heads'] as int,
    headDim: j['head_dim'] as int,
    kvBits: (j['kv_bits'] as num?)?.toDouble() ?? 16.0,
    quality: (j['quality'] as num?)?.toDouble(),
    downloadGb: (j['download_gb'] as num?)?.toDouble(),
    sizeBytes: (j['size_bytes'] as num?)?.toInt(),
  );

  final String name;
  final String quant;
  final double paramsB;
  final double bitsPerWeight;
  final int nLayers;
  final int nKvHeads;
  final int headDim;
  final double kvBits;

  /// Higher is better; null means never measured. An unscored candidate is still
  /// listed and selectable, with an explicit warning; it never gets an invented score.
  final double? quality;
  final double? downloadGb;

  /// Exact GGUF file size. The RAM estimate never goes below it: parameter
  /// counts miss per-layer embeddings (Gemma 4 E2B/E4B are 3.1/5.0 GB on disk).
  final int? sizeBytes;

  String get id => '$name-$quant';
}

/// Standardised log-linear model: exp(intercept + ((f - mean)/scale) . coef)
/// with f = [ln params_b, bits_per_weight, ln prompt_tokens, ln ctx].
class LogLinearModel {
  const LogLinearModel({
    required this.intercept,
    required this.coef,
    required this.mean,
    required this.scale,
  });

  factory LogLinearModel.fromJson(Map<String, dynamic> j) {
    List<double> list(String k) =>
        (j[k] as List).map((e) => (e as num).toDouble()).toList();
    final m = LogLinearModel(
      intercept: (j['intercept'] as num).toDouble(),
      coef: list('coef'),
      mean: list('mean'),
      scale: list('scale'),
    );
    if (m.coef.length != 4 || m.mean.length != 4 || m.scale.length != 4) {
      throw const FormatException('model needs 4 coef/mean/scale entries');
    }
    return m;
  }

  final double intercept;
  final List<double> coef;
  final List<double> mean;
  final List<double> scale;

  double predict(List<double> f) {
    var s = intercept;
    for (var i = 0; i < 4; i++) {
      s += (f[i] - mean[i]) / scale[i] * coef[i];
    }
    return math.exp(s);
  }
}

/// Predictor for one RAM tier, fitted on one device.
class TierModel {
  const TierModel({
    required this.name,
    required this.device,
    required this.ramGb,
    required this.ttft,
    required this.decode,
    required this.p95OverP50,
    required this.envelope,
  });

  factory TierModel.fromJson(Map<String, dynamic> j) {
    final env = <String, List<double>>{};
    (j['envelope'] as Map<String, dynamic>? ?? {}).forEach((k, v) {
      env[k] = (v as List).map((e) => (e as num).toDouble()).toList();
    });
    return TierModel(
      name: j['name'] as String,
      device: j['device'] as String,
      ramGb: (j['ram_gb'] as num).toDouble(),
      ttft: LogLinearModel.fromJson(j['ttft'] as Map<String, dynamic>),
      decode: LogLinearModel.fromJson(j['decode'] as Map<String, dynamic>),
      p95OverP50: (j['p95_over_p50'] as num?)?.toDouble(),
      envelope: env,
    );
  }

  final String name;
  final String device;
  final double ramGb;
  final LogLinearModel ttft;
  final LogLinearModel decode;
  final double? p95OverP50;

  /// {params_b, bits_per_weight, prompt_tokens, ctx} -> [min, max].
  final Map<String, List<double>> envelope;

  bool inEnvelope(Map<String, double> v) => envelope.entries.every(
    (e) => v[e.key]! >= e.value[0] && v[e.key]! <= e.value[1],
  );
}

/// The bundled asset: candidates plus tier models.
class CandidateCatalog {
  const CandidateCatalog({
    required this.candidates,
    required this.tiers,
    required this.synthetic,
  });

  factory CandidateCatalog.fromJsonString(String s) {
    final j = jsonDecode(s) as Map<String, dynamic>;
    return CandidateCatalog(
      candidates: [
        for (final c in j['candidates'] as List)
          Candidate.fromJson(c as Map<String, dynamic>),
      ],
      tiers: [
        for (final t in j['tiers'] as List)
          TierModel.fromJson(t as Map<String, dynamic>),
      ],
      synthetic: j['synthetic'] as bool? ?? false,
    );
  }

  final List<Candidate> candidates;
  final List<TierModel> tiers;

  /// True when the numbers are made up (tests); the UI must say so.
  final bool synthetic;
}

/// Shown wherever an unscored candidate can be chosen (first run and model manager).
const String unscoredWarning =
    'no quality score for this candidate (no Greek quality evaluation exists yet); '
    'chosen by size and device fit only';

class Evaluation {
  Evaluation(this.candidate);
  final Candidate candidate;
  bool get unscored => candidate.quality == null;
  double? ramGb;
  double? ttftP50S;
  double? ttftP95S;
  double? decodeTps;
  final List<String> failures = [];
  bool get feasible => failures.isEmpty;
}

class Recommendation {
  Recommendation({
    required this.feasible,
    required this.reason,
    required this.evaluations,
    this.tier,
    this.chosen,
    this.minHeadroom,
    this.tightestBudget,
    this.uncertain = false,
    this.note = '',
    this.heuristic = false,
  });

  final bool feasible;
  final String reason;
  final TierModel? tier;
  final Candidate? chosen;
  final List<Evaluation> evaluations;
  final double? minHeadroom;
  final String? tightestBudget;

  /// Chosen candidate passes by less than the prediction uncertainty.
  final bool uncertain;
  final String note;

  /// The chosen candidate has no quality score: it is the largest one that fits
  /// this device, with NO quality evidence. The UI must say so.
  final bool heuristic;

  /// "2.3 GB download" for the UI; null when the size is unknown.
  String? get downloadLabel {
    final g = chosen?.downloadGb;
    return g == null ? null : '${g.toStringAsFixed(1)} GB download';
  }

  /// The user picks any candidate; failures are returned as warnings, never
  /// hidden. An unscored candidate is allowed with [unscoredWarning] added, so
  /// the first-run flow cannot dead-end while no quality evaluation exists.
  OverrideResult override(String candidateId) {
    final ev = evaluations.where((e) => e.candidate.id == candidateId);
    if (ev.isEmpty) return OverrideResult(false, ['unknown candidate']);
    final e = ev.first;
    return OverrideResult(true, [
      ...e.failures,
      if (e.unscored) unscoredWarning,
    ]);
  }
}

class OverrideResult {
  OverrideResult(this.allowed, this.warnings);
  final bool allowed;
  final List<String> warnings;
}

double estimateRamGb(
  Candidate c,
  int ctx, {
  double overheadGb = 0.5,
  double safetyMargin = 1.0,
}) {
  if (safetyMargin < 1.0) {
    throw ArgumentError('safetyMargin must be >= 1.0');
  }
  if (ctx <= 0 || overheadGb < 0) throw ArgumentError('bad ctx or overhead');
  final byParams = c.paramsB * 1e9 * c.bitsPerWeight / 8;
  final weights = math.max(byParams, (c.sizeBytes ?? 0).toDouble());
  final kv = 2 * c.nLayers * c.nKvHeads * c.headDim * ctx * c.kvBits / 8;
  return ((weights + kv) / 1e9 + overheadGb) * safetyMargin;
}

class Recommender {
  const Recommender(this.catalog);
  final CandidateCatalog catalog;

  /// Largest tier whose RAM class the device reaches. [tierTolerance] lets a
  /// phone reporting 3.7 GB count as a 4 GB tier; the RAM budget still uses
  /// the device's own reported RAM.
  TierModel? tierFor(DeviceInfo d, {double tierTolerance = 0.9}) {
    TierModel? best;
    for (final t in catalog.tiers) {
      if (t.ramGb * tierTolerance <= d.ramGb &&
          (best == null || t.ramGb > best.ramGb)) {
        best = t;
      }
    }
    return best;
  }

  Recommendation recommend(
    DeviceInfo device, {
    Budget budget = const Budget(),
    double safetyMargin = 1.2,
    double overheadGb = 0.5,
    double? p95OverP50,
    bool allowExtrapolation = false,
    double? uncertaintyPct,
    double headroomWarn = 0.15,
    double tierTolerance = 0.9,
  }) {
    if (safetyMargin < 1.0) {
      throw ArgumentError('safetyMargin must be >= 1.0');
    }
    final tier = tierFor(device, tierTolerance: tierTolerance);
    if (tier == null) {
      return Recommendation(
        feasible: false,
        reason:
            'not feasible: device RAM ${device.ramGb} GB is below every '
            'measured tier; refusing to extrapolate, measure and refit',
        evaluations: [],
      );
    }
    final ratio = p95OverP50 ?? tier.p95OverP50;
    if (ratio == null) {
      return Recommendation(
        feasible: false,
        tier: tier,
        reason: 'not feasible: no p95/p50 ratio available',
        evaluations: [],
      );
    }
    final evals = [
      for (final c in catalog.candidates)
        _evaluate(
          c,
          tier,
          device,
          budget,
          safetyMargin,
          overheadGb,
          ratio,
          allowExtrapolation,
        ),
    ];
    final ok = evals.where((e) => e.feasible).toList();
    if (ok.isEmpty) {
      return Recommendation(
        feasible: false,
        tier: tier,
        reason: 'not feasible: no candidate meets all budgets',
        evaluations: evals,
      );
    }
    ok.sort((a, b) => _compare(b.candidate, a.candidate));
    final best = ok.first;
    final heuristic = best.unscored;
    final (headroom, tightest) = _headroom(best, budget, device);
    final warn = uncertaintyPct != null ? uncertaintyPct / 100 : headroomWarn;
    final uncertain = headroom < warn;
    final pct = (headroom * 100).toStringAsFixed(1);
    final warnPct = (warn * 100).toStringAsFixed(1);
    return Recommendation(
      feasible: true,
      reason: 'ok',
      tier: tier,
      chosen: best.candidate,
      evaluations: evals,
      minHeadroom: headroom,
      tightestBudget: tightest,
      uncertain: uncertain,
      heuristic: heuristic,
      note:
          'tightest budget $tightest: $pct% headroom vs $warnPct%'
          '${uncertain ? '; verify with a measured run' : ''}',
    );
  }

  Evaluation _evaluate(
    Candidate c,
    TierModel tier,
    DeviceInfo device,
    Budget b,
    double margin,
    double overheadGb,
    double ratio,
    bool allowExtrapolation,
  ) {
    final ev = Evaluation(c);
    final ram = estimateRamGb(
      c,
      b.ctx,
      overheadGb: overheadGb,
      safetyMargin: margin,
    );
    ev.ramGb = ram;
    final ramLimit = b.ramFraction * device.ramGb;
    if (ram > ramLimit) {
      ev.failures.add(
        'RAM ${ram.toStringAsFixed(2)} GB > '
        '${(b.ramFraction * 100).round()}% of ${device.ramGb} GB',
      );
    }
    final dl = c.downloadGb;
    if (dl != null && device.freeStorageGb < b.storageFactor * dl) {
      ev.failures.add(
        'free storage ${device.freeStorageGb} GB < '
        '${b.storageFactor}x download ($dl GB)',
      );
    }
    final f = [
      math.log(c.paramsB),
      c.bitsPerWeight,
      math.log(b.promptTokens),
      math.log(b.ctx),
    ];
    final inEnv = tier.inEnvelope({
      'params_b': c.paramsB,
      'bits_per_weight': c.bitsPerWeight,
      'prompt_tokens': b.promptTokens.toDouble(),
      'ctx': b.ctx.toDouble(),
    });
    if (!inEnv && !allowExtrapolation) {
      ev.failures.add(
        "outside the predictor's training range (extrapolation); "
        'measure this candidate',
      );
    }
    ev.ttftP50S = tier.ttft.predict(f) * margin;
    ev.ttftP95S = ev.ttftP50S! * ratio;
    ev.decodeTps = tier.decode.predict(f) / margin;
    // Inclusive limits: a value exactly AT a limit passes.
    if (ev.ttftP50S! > b.ttftP50S) {
      ev.failures.add(
        'TTFT p50 ${ev.ttftP50S!.toStringAsFixed(2)}s > ${b.ttftP50S}s',
      );
    }
    if (ev.ttftP95S! > b.ttftP95S) {
      ev.failures.add(
        'TTFT p95 ${ev.ttftP95S!.toStringAsFixed(2)}s > ${b.ttftP95S}s',
      );
    }
    if (ev.decodeTps! < b.minDecodeTps) {
      ev.failures.add(
        'decode ${ev.decodeTps!.toStringAsFixed(1)} tok/s < ${b.minDecodeTps}',
      );
    }
    return ev;
  }

  /// Scored candidates outrank unscored ones; among equals the larger model
  /// (params, bits, file size) wins, then the id, so the order is deterministic.
  static int _compare(Candidate a, Candidate b) {
    final ka = [a.quality ?? -1, a.paramsB, a.bitsPerWeight, a.downloadGb ?? 0];
    final kb = [b.quality ?? -1, b.paramsB, b.bitsPerWeight, b.downloadGb ?? 0];
    for (var i = 0; i < ka.length; i++) {
      final c = ka[i].compareTo(kb[i]);
      if (c != 0) return c;
    }
    return b.id.compareTo(a.id);
  }

  (double, String) _headroom(Evaluation e, Budget b, DeviceInfo d) {
    final margins = <String, double>{
      'ram': 1 - e.ramGb! / (b.ramFraction * d.ramGb),
      'ttft_p50': 1 - e.ttftP50S! / b.ttftP50S,
      'ttft_p95': 1 - e.ttftP95S! / b.ttftP95S,
      'decode': e.decodeTps! / b.minDecodeTps - 1,
    };
    final k = margins.keys.reduce((a, c) => margins[a]! <= margins[c]! ? a : c);
    return (margins[k]!, k);
  }
}
