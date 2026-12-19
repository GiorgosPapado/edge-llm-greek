import 'dart:async';
import 'dart:math' as math;
import 'dart:typed_data';

import 'onnx_session.dart';
import 'tokenizer.dart';

/// Tokenises a batch (EdgeTokenizer.encodeBatch has this shape): every row padded to the longest, truncated to
/// [maxLength] tokens including the specials.
typedef BatchTokenize = List<TokenizerOutput> Function(
  List<String> texts, {
  int? maxLength,
});

const String e5QueryPrefix = 'query: ';
const String e5PassagePrefix = 'passage: ';

/// multilingual-e5-small: prefix -> tokenise -> ONNX encoder -> mean pool over the attention mask -> L2 normalise.
///
/// Nothing is loaded at construction: the tokenizer and the session are created on the first embed call (and again
/// after a failed load). Every failure surfaces as [EmbedderException]; there is no zero-vector fallback.
/// Calls are serialised so two embed calls never run the session at once. A [timeout] stops WAITING for a run; the
/// native call itself may still finish in the background.
class E5Embedder {
  E5Embedder({
    required this.loadTokenizer,
    required this.loadSession,
    this.hiddenSize = 384,
    this.maxLength = 512,
    this.batchSize = 8,
    this.timeout = const Duration(seconds: 30),
  }){
    if (hiddenSize <= 0) throw ArgumentError.value(hiddenSize, 'hiddenSize');
    if (maxLength < 3 || maxLength > 512) {
        throw ArgumentError.value(maxLength, 'maxLength', 'must be 3..512');
    }
    if (batchSize < 1) {
        throw ArgumentError.value(batchSize, 'batchSize', 'must be >= 1');
    }
  }

  /// Called once, on the first embed call (again after a failure).
  final Future<BatchTokenize> Function() loadTokenizer;
  final Future<OnnxSession> Function() loadSession;
  final int hiddenSize;
  final int maxLength;
  final int batchSize;
  final Duration timeout;

  Future<BatchTokenize>? _tokenizer;
  Future<OnnxSession>? _session;
  Future<void> _tail = Future<void>.value();
  bool _disposed = false;

  /// Question role. This is also the [Embedder] shape the retrieval pipeline injects (`embedder.call`).
  Future<List<List<double>>> call(List<String> texts) => embedQueries(texts);

  Future<List<List<double>>> embedQueries(List<String> texts) =>
      _embed(texts, e5QueryPrefix);

  /// Corpus chunk role. An index built with the query prefix silently loses quality.
  Future<List<List<double>>> embedPassages(List<String> texts) =>
      _embed(texts, e5PassagePrefix);

  Future<List<List<double>>> _embed(List<String> texts, String prefix) {
    if (_disposed) return Future.error(EmbedderException('embedder disposed'));
    final run = _tail.then((_) => _embedAll(texts, prefix));
    _tail = run.then<void>((_) {}, onError: (_) {});
    return run;
  }

  Future<List<List<double>>> _embedAll(
    List<String> texts,
    String prefix,
  ) async {
    if (texts.isEmpty) return [];
    final tokenize = await _ready<BatchTokenize>(
      _tokenizer,
      loadTokenizer,
      (f) => _tokenizer = f,
      'tokenizer',
    );
    final session = await _ready<OnnxSession>(
      _session,
      loadSession,
      (f) => _session = f,
      'ONNX session',
    );
    final out = <List<double>>[];
    for (var i = 0; i < texts.length; i += batchSize) {
      final chunk = [
        for (final t in texts.skip(i).take(batchSize)) '$prefix$t',
      ];
      out.addAll(await _embedBatch(tokenize, session, chunk));
    }
    return out;
  }

  Future<T> _ready<T>(
    Future<T>? cached,
    Future<T> Function() load,
    void Function(Future<T>?) store,
    String what,
  ) async {
    final f = cached ?? load();
    store(f);
    try {
      return await f;
    } catch (e) {
      store(null); // retry on the next call
      if (e is EmbedderException) rethrow;
      throw EmbedderException('could not load the $what', e);
    }
  }

  Future<List<List<double>>> _embedBatch(
    BatchTokenize tokenize,
    OnnxSession session,
    List<String> chunk,
  ) async {
    final rows = tokenize(chunk, maxLength: maxLength);
    if (rows.length != chunk.length) {
        throw EmbedderException(
          'tokenizer returned ${rows.length} rows for ${chunk.length}',
        );
    }
    final seq = rows.first.ids.length;
    final ids = Int64List(rows.length * seq);
    final mask = Int64List(rows.length * seq);
    for (var b = 0; b < rows.length; b++) {
      final r = rows[b];
      if (r.ids.length != seq || r.attentionMask.length != seq) {
          throw EmbedderException('tokenizer rows differ in length');
      }
      if (seq > maxLength) {
          throw EmbedderException(
            'sequence of $seq tokens exceeds the maximum $maxLength',
          );
      }
      for (var t = 0; t < seq; t++) {
        ids[b * seq + t] = r.ids[t];
        mask[b * seq + t] = r.attentionMask[t];
      }
    }
    final HiddenStates hidden;
    try {
      hidden = await session
          .run(
            inputIds: ids,
            attentionMask: mask,
            batch: rows.length,
            seqLen: seq,
          )
          .timeout(timeout);
    } on TimeoutException catch (e) {
      throw EmbedderException(
        'ONNX run timed out after ${timeout.inMilliseconds} ms',
        e,
      );
    } on EmbedderException {
      rethrow;
    } catch (e) {
      throw EmbedderException('ONNX run failed', e);
    }
    return poolAndNormalise(hidden, mask, hiddenSize);
  }

  /// Mean over tokens whose mask is 1, then L2 normalisation. Throws on a shape mismatch, a row with no real token,
  /// non-finite values or a zero-length vector.
  static List<List<double>> poolAndNormalise(
    HiddenStates h,
    Int64List mask,
    int hiddenSize,
  ) {
    if (h.hiddenSize != hiddenSize) {
        throw EmbedderException(
          'model hidden size ${h.hiddenSize}, expected $hiddenSize',
        );
    }
    if (mask.length != h.batch * h.seqLen) {
        throw EmbedderException(
          'mask has ${mask.length} entries for [${h.batch}, ${h.seqLen}]',
        );
    }
    final out = <List<double>>[];
    for (var b = 0; b < h.batch; b++) {
      final sum = List<double>.filled(hiddenSize, 0);
      var count = 0;
      for (var t = 0; t < h.seqLen; t++) {
        if (mask[b * h.seqLen + t] == 0) continue;
        count++;
        final base = (b * h.seqLen + t) * hiddenSize;
        for (var d = 0; d < hiddenSize; d++) {
          sum[d] += h.data[base + d];
        }
      }
      if (count == 0) throw EmbedderException('row $b has no unmasked token');
      var norm = 0.0;
      for (var d = 0; d < hiddenSize; d++) {
        sum[d] /= count;
        norm += sum[d] * sum[d];
      }
      if (!norm.isFinite) {
          throw EmbedderException('non-finite model output in row $b');
      }
      if (norm == 0) throw EmbedderException('zero embedding in row $b');
      final inv = 1.0 / math.sqrt(norm);
      out.add([for (final x in sum) x * inv]);
    }
    return out;
  }

  /// Releases the session. Safe to call twice; embed calls after it throw.
  Future<void> dispose() async {
    if (_disposed) return;
    _disposed = true;
    await _tail;
    final s = _session;
    _session = null;
    if (s == null) return;
    final OnnxSession session;
    try {
      session = await s;
    } catch (_) {
      return; // the load failed: there is nothing to release
    }
    await session.dispose();
  }
}
