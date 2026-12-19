import 'dart:typed_data';

/// Hidden states of one batch: `data` is row-major `[batch, seqLen, hiddenSize]` float32.
class HiddenStates {
  HiddenStates(this.data, this.batch, this.seqLen, this.hiddenSize) {
    if (batch < 0 ||
        seqLen < 0 ||
        hiddenSize <= 0 ||
        data.length != batch * seqLen * hiddenSize) {
      throw ArgumentError(
        'hidden states: ${data.length} values do not fit [$batch, $seqLen, $hiddenSize]',
      );
    }
  }

  final Float32List data;
  final int batch;
  final int seqLen;
  final int hiddenSize;
}

/// A failure of the embedding path (session, shape, timeout, non-finite output). Never swallowed into a zero vector.
class EmbedderException implements Exception {
  EmbedderException(this.message, [this.cause]);
  final String message;
  final Object? cause;
  @override
  String toString() =>
      'EmbedderException: $message${cause == null ? '' : ' ($cause)'}';
}

/// One loaded ONNX encoder with inputs `input_ids` and `attention_mask` (int64, `[batch, seqLen]`, row-major) and
/// output `last_hidden_state` (float32). The embedder owns padding; implementations only run the graph.
/// Implementations must not load anything at construction on the UI isolate; real ones run native work off it.
abstract class OnnxSession {
  Future<HiddenStates> run({
    required Int64List inputIds,
    required Int64List attentionMask,
    required int batch,
    required int seqLen,
  });

  /// Releases native resources. Idempotent. A run after dispose throws [EmbedderException].
  Future<void> dispose();
}
