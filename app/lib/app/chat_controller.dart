import '../prompt/prompt_builder.dart';
import 'package:flutter/foundation.dart';

import '../rag/bundle.dart';
import '../rag/dense.dart';
import '../rag/gate.dart';
import '../rag/guards.dart' as guards;
import '../rag/normalize.dart' show normalize;
import '../rag/pipeline.dart';
import '../runtime/llm_runtime.dart';

enum MessageRole { user, assistant }

/// retrieving -> streaming -> done | stopped | error, or retrieving -> notFound.
enum AnswerStatus { retrieving, streaming, done, stopped, notFound, error }

class ChatMessage {
  ChatMessage.user(this.text)
      : role = MessageRole.user,
        status = AnswerStatus.done,
        question = text;
  ChatMessage.assistant(this.question)
      : role = MessageRole.assistant,
        text = '',
        status = AnswerStatus.retrieving;

  final MessageRole role;

  /// User messages: the ORIGINAL text exactly as typed. Assistant: streamed answer.
  String text;
  AnswerStatus status;
  final String question;

  /// Normalised copy used for matching (shown as a caption, never replaces [text]).
  String? searchedAs;
  List<Chunk> hits = const [];

  /// Top-k retrieval result even when the gate refused (diagnostics only; never shown as an answer).
  List<Chunk> retrieved = const [];

  /// Milliseconds from the start of the question (retrieval included) to the first streamed token / to the end.
  /// Null when no token arrived / the answer did not finish.
  int? firstTokenMs;

  /// Length in characters of the prompt sent to the model (null when the model was never called).
  int? promptChars;
  int? totalMs;

  /// Guard flags that fired: nonGreek, repetition, dump, noOverlap.
  Set<String> flags = {};

  /// Gate decision data of this answer (RagResult.gate: score_name, score, threshold, status), when retrieval ran.
  Map<String, Object>? gate;

  /// String-table key of the error reason (without the `chat.error.` prefix).
  String? errorReason;
}

/// Chat pipeline: question -> queryTransform (Greeklish by default, see AppServices) ->
/// RagPipeline (hybrid retrieve + not-found gate) -> runtime stream -> guards.
class ChatController extends ChangeNotifier {
  ChatController({
    required this.runtime,
    required Bundle bundle,
    required Embedder embedder,
    QueryTransform? queryTransform,
    this.maxTokens = 256,
    this.chatTemplate = ChatTemplates.qwen3,
  }) : _pipeline = RagPipeline(bundle, embedder, queryTransform: queryTransform);

  final LlmRuntime runtime;
  final RagPipeline _pipeline;

  /// The not-found gate in use (from the bundle manifest, or the placeholder for an old bundle).
  GateConfig get gate => _pipeline.gate;

  /// Why the bundle's gate block was replaced by the placeholder (fingerprint missing/mismatch), or null.
  String? get gateFallback => _pipeline.gateFallback;
  final int maxTokens;

  /// Chat template of the installed model, see [ChatTemplates.forModelId].
  final String chatTemplate;

  /// Sampler settings of the generation requests this controller sends (the request defaults; the chat sets none of
  /// its own). Recorded in result files. top_p, top_k and seed are not set by the app: the engine defaults apply.
  Map<String, Object?> get sampler {
    const d = GenerationRequest(prompt: '');
    return {
      'temperature': d.temperature,
      'top_p': null,
      'top_k': null,
      'seed': null,
      'greedy': d.temperature == 0.0,
      'note': 'temperature is the value in the generation request; top_p, top_k and seed are not set by the app, '
          'the engine defaults apply (runtime default, value not recorded)',
    };
  }

  static final PromptBuilder _prompts = PromptBuilder();
  final List<ChatMessage> messages = [];

  bool _busy = false;
  bool _stopRequested = false;
  bool _disposed = false;

  bool get busy => _busy;

  void _notify() {
    if (!_disposed) notifyListeners();
  }

  @override
  void dispose() {
    _disposed = true;
    super.dispose();
  }

  Future<void> ask(String raw) async {
    final q = raw.trim();
    if (q.isEmpty || _busy) return;
    messages.add(ChatMessage.user(q));
    await _answer(q);
  }

  /// Re-asks the question of the last failed answer without duplicating it.
  Future<void> retry() async {
    if (_busy || messages.isEmpty) return;
    final last = messages.last;
    if (last.role != MessageRole.assistant || last.status != AnswerStatus.error) return;
    messages.removeLast();
    if (messages.isNotEmpty && messages.last.role == MessageRole.user) messages.removeLast();
    await ask(last.question);
  }

  /// Drops the messages from [index] on (the smoke test removes its own questions from the user's chat).
  void discardFrom(int index) {
    if (_busy || index < 0 || index >= messages.length) return;
    messages.removeRange(index, messages.length);
    _notify();
  }

  Future<void> stop() async {
    if (!_busy) return;
    _stopRequested = true;
    await runtime.cancel();
  }

  Future<void> _answer(String q) async {
    final a = ChatMessage.assistant(q);
    messages.add(a);
    _busy = true;
    _stopRequested = false;
    _notify();
    final clock = Stopwatch()..start();
    try {
      final RagResult r;
      try {
        r = await _pipeline.run(q);
      } on Object {
        a
          ..status = AnswerStatus.error
          ..errorReason = 'retrieval';
        return;
      }
      // First retrieval variant = the transliterated text for Greeklish questions; the user's text is never replaced.
      a.searchedAs = r.queryVariants.isEmpty ? r.queryNormalised : normalize(r.queryVariants.first);
      a.gate = r.gate;
      a.retrieved = r.retrieved;
      if (_stopRequested) {
        a.status = AnswerStatus.stopped;
        return;
      }
      if (r.notFound) {
        a
          ..status = AnswerStatus.notFound
          ..totalMs = clock.elapsedMilliseconds;
        return;
      }
      a.hits = r.hits;
      a.status = AnswerStatus.streaming;
      _notify();
      final passages = [for (final h in r.hits) h.text];
      try {
        final prompt = _prompts.build(question: q, chunks: passages, chatTemplate: chatTemplate);
        a.promptChars = prompt.runes.length;
        await for (final tok in runtime.generate(GenerationRequest(prompt: prompt, maxTokens: maxTokens, stop: ChatTemplates.stopStrings(chatTemplate)))) {
          a.firstTokenMs ??= clock.elapsedMilliseconds;
          a.text += tok;
          _notify();
        }
      } on RuntimeFailure {
        a
          ..status = AnswerStatus.error
          ..errorReason = 'model';
        return;
      }
      if (_stopRequested) {
        a.status = AnswerStatus.stopped; // partial text kept
        return;
      }
      if (a.text.trim().isEmpty) {
        a
          ..status = AnswerStatus.error
          ..errorReason = 'model';
        return;
      }
      final context = passages.join('\n');
      a.flags = {
        if (!guards.greekScriptOk(a.text)) 'nonGreek',
        if (guards.degenerateRepetition(a.text)) 'repetition',
        if (guards.contextDump(a.text, context)) 'dump',
        if (!guards.lexicalOverlapWithContext(a.text, context)) 'noOverlap',
      };
      a
        ..status = AnswerStatus.done
        ..totalMs = clock.elapsedMilliseconds;
    } finally {
      _busy = false;
      _notify();
    }
  }
}
