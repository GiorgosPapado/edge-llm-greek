import 'dart:typed_data';

import 'onnx_session.dart';

/// Produces the hidden states of one sequence from its UNPADDED ids (`[tokens, hidden]` flattened).
typedef HiddenLookup = Float32List Function(List<int> ids);

/// Test double for [OnnxSession]: no native code. Builds the padded batch the real model would return, with the
/// padding positions filled with [padFill] (garbage on purpose, so a pooling that ignores the mask is caught).
class FakeOnnxSession implements OnnxSession {
  FakeOnnxSession({
    required this.hiddenSize,
    required this.lookup,
    this.padFill = 1000.0,
    this.delay,
    this.failWith,
  });

  final int hiddenSize;
  final HiddenLookup lookup;
  final double padFill;

  /// Awaited before answering (to test timeouts).
  final Duration? delay;

  /// When set, every run throws it.
  final Object? failWith;

  final List<({int batch, int seqLen})> calls = [];
  bool disposed = false;

  @override
  Future<HiddenStates> run({
    required Int64List inputIds,
    required Int64List attentionMask,
    required int batch,
    required int seqLen,
  }) async {
    if (disposed) throw EmbedderException('session disposed');
    calls.add((batch: batch, seqLen: seqLen));
    if (delay != null) await Future<void>.delayed(delay!);
    if (failWith != null) throw failWith!;
    final out = Float32List(batch * seqLen * hiddenSize)
      ..fillRange(0, batch * seqLen * hiddenSize, padFill);
    for (var b = 0; b < batch; b++) {
      final ids = <int>[];
      for (var t = 0; t < seqLen; t++) {
        if (attentionMask[b * seqLen + t] == 1) {
            ids.add(inputIds[b * seqLen + t]);
        }
      }
      final h = lookup(ids);
      out.setRange(
        b * seqLen * hiddenSize,
        b * seqLen * hiddenSize + h.length,
        h,
      );
    }
    return HiddenStates(out, batch, seqLen, hiddenSize);
  }

  @override
  Future<void> dispose() async => disposed = true;
}
