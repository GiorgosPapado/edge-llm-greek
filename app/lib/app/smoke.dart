/// On-device smoke test: the fixed question list, the deterministic checks and the result record. Pure functions (no
/// I/O, no runtime): `AppController.runSmokeTest` runs the questions through the real chat path and calls these.
///
/// Nothing here claims quality. The questions are INVENTED, the corpus is invented, the run is single. The checks are
/// "did the retrieval contain the expected passage" and "does the answer contain the expected words": a functional
/// smoke, not an evaluation.
library;

import 'dart:convert';

import '../download/interfaces.dart' show NetworkType;
import '../rag/normalize.dart' show normalize;
import 'chat_controller.dart';

const String smokeKindAnswerable = 'answerable';
const String smokeKindNotFound = 'not_found';

/// Label of every smoke result file produced on a real on-device composition.
const String smokeLabelPhone = 'phone measurement: functional smoke on an INVENTED corpus, single run, not a quality evaluation';
const String smokeLabelStub = 'STUB BACKEND, not a measurement';

const String offlineProvenLabel = 'offline answer proven';
const String notOfflineLabel = 'NOT offline: network was available';
const String networkUnknownLabel = 'NOT offline: network state unknown';

/// Characters kept of a model answer in the result file.
const int smokeAnswerMaxChars = 600;

class SmokeQuestion {
  const SmokeQuestion({
    required this.id,
    required this.variant,
    required this.text,
    required this.kind,
    this.goldId,
    this.keywords = const [],
    this.inSample = false,
    this.sourceOverlap = '',
  });

  final String id;

  /// `el`, `el_informal` (no accents), `greeklish`, `en`.
  final String variant;
  final String text;

  /// [smokeKindAnswerable] or [smokeKindNotFound].
  final String kind;
  final String? goldId;

  /// Folded lowercase substrings; `a|b` means "a or b".
  final List<String> keywords;

  /// True when the question also occurs in a calibration or eval file. Such rows are reported apart and never count
  /// in the headline numbers.
  final bool inSample;

  /// What the question was compared with in data/eval (free text, required in the asset).
  final String sourceOverlap;

  bool get answerable => kind == smokeKindAnswerable;
}

/// Parses the asset. Throws [FormatException] for anything malformed (no partial list is ever used).
List<SmokeQuestion> parseSmokeQuestions(String jsonText) {
  final Object? root;
  try {
    root = jsonDecode(jsonText);
  } on FormatException {
    throw const FormatException('smoke questions: not JSON');
  }
  final list = root is Map ? root['questions'] : null;
  if (list is! List || list.isEmpty) throw const FormatException('smoke questions: no "questions" list');
  final seen = <String>{};
  final out = <SmokeQuestion>[];
  for (final e in list) {
    if (e is! Map) throw const FormatException('smoke questions: entry is not an object');
    String req(String k) {
      final v = e[k];
      if (v is! String || v.trim().isEmpty) throw FormatException('smoke questions: "$k" missing in ${e['id']}');
      return v;
    }

    final id = req('id');
    if (!seen.add(id)) throw FormatException('smoke questions: duplicate id $id');
    final kind = req('expected_kind');
    if (kind != smokeKindAnswerable && kind != smokeKindNotFound) throw FormatException('smoke questions: bad kind in $id');
    final keywords = [for (final k in (e['keywords'] as List?) ?? const []) '$k'];
    final gold = e['gold_id'] as String?;
    if (kind == smokeKindAnswerable && (gold == null || gold.isEmpty || keywords.isEmpty)) {
      throw FormatException('smoke questions: answerable $id needs gold_id and keywords');
    }
    out.add(SmokeQuestion(
      id: id,
      variant: req('variant'),
      text: req('text'),
      kind: kind,
      goldId: gold,
      keywords: keywords,
      inSample: e['in_sample'] == true,
      sourceOverlap: req('source_overlap'),
    ));
  }
  return out;
}

/// Which of [keywords] occur in [answer], compared after lowercasing and removing accents on both sides.
/// An entry `a|b` is found when either alternative is. An entry that already occurs in [question] is IGNORED (a model
/// that repeats the question would "contain" it): it is reported in `ignored`, neither found nor missing.
/// Deterministic substring check; knows nothing about meaning, so it is NOT a correctness check.
({List<String> found, List<String> missing, List<String> ignored}) keywordCheck(
  String answer,
  List<String> keywords, {
  String question = '',
}) {
  final hay = normalize(answer);
  final q = normalize(question);
  final found = <String>[];
  final missing = <String>[];
  final ignored = <String>[];
  for (final k in keywords) {
    final alts = [for (final a in k.split('|')) normalize(a)].where((a) => a.isNotEmpty).toList();
    if (q.isNotEmpty && alts.any(q.contains)) {
      ignored.add(k);
    } else {
      (alts.any(hay.contains) ? found : missing).add(k);
    }
  }
  return (found: found, missing: missing, ignored: ignored);
}

String truncateAnswer(String s) {
  final runes = s.runes.toList();
  return runes.length <= smokeAnswerMaxChars ? s : String.fromCharCodes(runes.take(smokeAnswerMaxChars));
}

/// Outcome of one question as shown in the file: `answered`, `refused` (not-found gate), `error`, `stopped`.
String smokeOutcome(ChatMessage m) => switch (m.status) {
      AnswerStatus.done => 'answered',
      AnswerStatus.notFound => 'refused',
      AnswerStatus.error => 'error',
      _ => 'stopped',
    };

/// The per-question record. [m] is the assistant message the real chat produced for [q].
Map<String, Object?> smokeQuestionRecord(SmokeQuestion q, ChatMessage m, {bool coldStart = false}) {
  final outcome = smokeOutcome(m);
  final top4 = [for (final c in m.retrieved.take(4)) c.docId];
  final gold = q.goldId;
  final answer = outcome == 'answered' ? m.text : '';
  final kw = q.answerable && outcome == 'answered' ? keywordCheck(answer, q.keywords, question: q.text) : null;
  // Present only when at least one keyword was left to check.
  final checked = kw == null ? 0 : kw.found.length + kw.missing.length;
  final g = m.gate ?? const <String, Object>{};
  return {
    'id': q.id,
    'variant': q.variant,
    'question': q.text,
    'expected_kind': q.kind,
    'in_sample': q.inSample,
    'source_overlap': q.sourceOverlap,
    'outcome': outcome,
    'retrieval': {
      'gate_decision': m.gate == null ? null : (outcome == 'refused' ? 'refuse' : 'accept'),
      'gate_score_name': g['score_name'],
      'score': g['score'],
      'threshold': g['threshold'],
      'status': g['status'],
      'fallback': g['fallback'],
    },
    'top4_ids': top4,
    'gold_id': gold,
    'gold_in_top4': gold == null ? null : top4.contains(gold),
    'error_reason': m.errorReason,
    'answer': truncateAnswer(answer),
    'answer_truncated': answer.runes.length > smokeAnswerMaxChars,
    'guard_flags': {for (final f in ['nonGreek', 'repetition', 'dump', 'noOverlap']) f: m.flags.contains(f)},
    'keywords_expected': q.answerable ? q.keywords : null,
    'keywords_found': kw?.found,
    'keywords_missing': kw?.missing,
    'keywords_ignored_in_question': kw?.ignored,
    // Substring presence only: NOT a correctness check (a wrong answer can contain the words).
    'keywords_present_substring': kw == null || checked == 0 ? null : kw.missing.isEmpty,
    'prompt_chars': m.promptChars,
    'cold_start': coldStart,
    'time_to_first_token_ms': m.firstTokenMs,
    'total_ms': m.totalMs,
    'timing_note': 'milliseconds from the start of retrieval (embedding included); null when no token / no end',
  };
}

/// Variants of the Greek-only product: the headline counts cover these (English is reported apart).
const Set<String> smokeHeadlineVariants = {'el', 'el_informal', 'greeklish'};

/// Rows that count in the headline: not in-sample, and in one of the Greek-script variants.
bool smokeIsHeadline(Map<String, Object?> r) => r['in_sample'] != true && smokeHeadlineVariants.contains(r['variant']);

/// Counts over [rows]: answerable answered/refused, not-found refused/answered, gold in top 4.
Map<String, Object?> smokeCounts(List<Map<String, Object?>> rows) {
  Iterable<Map<String, Object?>> of(String kind) => rows.where((r) => r['expected_kind'] == kind);
  int n(Iterable<Map<String, Object?>> rs, String outcome) => rs.where((r) => r['outcome'] == outcome).length;
  final ans = of(smokeKindAnswerable).toList();
  final nf = of(smokeKindNotFound).toList();
  return {
    'questions': rows.length,
    'answerable_total': ans.length,
    'answerable_answered': n(ans, 'answered'),
    'answerable_refused': n(ans, 'refused'),
    'not_found_total': nf.length,
    'not_found_refused': n(nf, 'refused'),
    'not_found_answered': n(nf, 'answered'),
    'errors': rows.where((r) => r['outcome'] == 'error' || r['outcome'] == 'stopped').length,
    'gold_in_top4': '${ans.where((r) => r['gold_in_top4'] == true).length}/${ans.length}',
  };
}

/// Honest counts of what happened. No rate is a quality figure: the corpus and questions are invented. The headline
/// (top-level keys) covers only fresh Greek-script questions; in-sample rows and English are reported apart, and every
/// variant has its own line. [chunkCount] is the number of chunks of the loaded index (for the top-4 chance level).
Map<String, Object?> smokeSummary(List<Map<String, Object?>> records, {int? chunkCount}) {
  final headline = records.where(smokeIsHeadline).toList();
  final english = records.where((r) => r['in_sample'] != true && r['variant'] == 'en').toList();
  final inSample = records.where((r) => r['in_sample'] == true).toList();
  final variants = {for (final r in records) r['variant'] as String};
  return {
    ...smokeCounts(headline),
    'headline_scope': 'fresh (not in-sample) questions in Greek script: el, el_informal, greeklish',
    'answered_with_keywords_present_substring': headline.where((r) => r['keywords_present_substring'] == true).length,
    'answers_with_guard_flags': records.where((r) => (r['guard_flags'] as Map).values.any((v) => v == true)).length,
    'english': smokeCounts(english),
    'in_sample': [
      for (final r in inSample)
        {'id': r['id'], 'expected_kind': r['expected_kind'], 'outcome': r['outcome'], 'gold_in_top4': r['gold_in_top4']},
    ],
    'per_variant': {
      for (final v in variants)
        v: {
          ...smokeCounts(records.where((r) => r['variant'] == v).toList()),
          'keywords_present_substring': records.where((r) => r['variant'] == v && r['keywords_present_substring'] == true).length,
        },
    },
    'gold_in_top4_chance': chunkCount == null || chunkCount <= 0
        ? null
        : {
            'index_chunks': chunkCount,
            'top_k': 4,
            'random_chance_per_question': 4 / chunkCount,
            'note': 'chance that 4 random chunks of the index contain the gold chunk; the corpus is small and invented, '
                'so top-4 containment is weak evidence',
          },
    'note': 'counts of one run on an invented corpus; not an accuracy, not a quality claim. '
        'keywords_present_substring is a substring check, NOT a correctness check',
  };
}

/// Network readings taken before, during and after the run. "Offline proven" needs readings, and every one `none`.
class NetworkWatch {
  final List<NetworkType?> samples = []; // null = the probe failed

  void add(NetworkType? t) => samples.add(t);

  bool get offlineProven => samples.isNotEmpty && samples.every((t) => t == NetworkType.none);
  bool get anyUnknown => samples.any((t) => t == null);

  String get label => offlineProven ? offlineProvenLabel : (anyUnknown && !samples.any((t) => t != null && t != NetworkType.none) ? networkUnknownLabel : notOfflineLabel);

  Map<String, Object?> toJson() => {
        'offline': offlineProven,
        'label': label,
        'samples': [for (final t in samples) t?.name ?? 'unknown'],
        'sample_count': samples.length,
        'note': 'point-in-time readings from the app network probe (before the run, after every question, after the '
            'run), not continuous monitoring; "offline answer proven" means all ${samples.length} readings were none. '
            'Airplane mode must be switched on by hand.',
      };
}
