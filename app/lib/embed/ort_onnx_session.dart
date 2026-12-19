import 'dart:io';
import 'dart:typed_data';

import 'package:flutter_onnxruntime/flutter_onnxruntime.dart';

import 'onnx_session.dart';

/// [OnnxSession] on `flutter_onnxruntime` (ONNX Runtime for Android, CPU provider). The plugin talks to native code
/// over a platform channel and runs session creation and inference on a native background queue, so the UI isolate is
/// never blocked by the model. Not exercised by unit tests (needs the native plugin): see docs in the app README.
class OrtOnnxSession implements OnnxSession {
  OrtOnnxSession._(this._session, this.hiddenOutput);

  final OrtSession _session;
  final String hiddenOutput;
  bool _closed = false;

  static const inputIdsName = 'input_ids';
  static const attentionMaskName = 'attention_mask';
  static const outputName = 'last_hidden_state';

  /// Creates the session from a model file on disk. [threads] is the intra-op thread count (1..16).
  static Future<OrtOnnxSession> create(File model, {int threads = 2}) async {
    if (threads < 1 || threads > 16) {
        throw ArgumentError.value(threads, 'threads', 'must be 1..16');
    }
    if (!await model.exists()) {
        throw EmbedderException('ONNX model file not found: ${model.path}');
    }
    try {
      final session = await OnnxRuntime().createSession(
        model.path,
        options: OrtSessionOptions(
          intraOpNumThreads: threads,
          interOpNumThreads: 1,
          providers: [OrtProvider.CPU],
        ),
      );
      for (final need in [inputIdsName, attentionMaskName]) {
        if (!session.inputNames.contains(need)) {
          await session.close();
          throw EmbedderException(
            'model lacks input $need (has ${session.inputNames})',
          );
        }
      }
      if (!session.outputNames.contains(outputName)) {
        await session.close();
        throw EmbedderException(
          'model lacks output $outputName (has ${session.outputNames})',
        );
      }
      return OrtOnnxSession._(session, outputName);
    } on EmbedderException {
      rethrow;
    } catch (e) {
      throw EmbedderException('could not create the ONNX session', e);
    }
  }

  @override
  Future<HiddenStates> run({
    required Int64List inputIds,
    required Int64List attentionMask,
    required int batch,
    required int seqLen,
  }) async {
    if (_closed) {
      throw EmbedderException('session disposed');
    }
    final shape = [batch, seqLen];
    final a = await OrtValue.fromList(inputIds, shape);
    final b = await OrtValue.fromList(attentionMask, shape);
    Map<String, OrtValue>? outputs;
    try {
      outputs = await _session.run({inputIdsName: a, attentionMaskName: b});
      final out = outputs[hiddenOutput];
      if (out == null) {
        throw EmbedderException('no $hiddenOutput in the model output');
      }
      if (out.shape.length != 3 ||
          out.shape[0] != batch ||
          out.shape[1] != seqLen) {
        throw EmbedderException(
          'unexpected output shape ${out.shape} for batch $batch, seq $seqLen',
        );
      }
      final flat = await out.asFlattenedList();
      final data = Float32List(flat.length);
      for (var i = 0; i < flat.length; i++) {
        data[i] = (flat[i] as num).toDouble();
      }
      return HiddenStates(data, batch, seqLen, out.shape[2]);
    } finally {
      await a.dispose();
      await b.dispose();
      if (outputs != null) {
        for (final v in outputs.values) {
          await v.dispose();
        }
      }
    }
  }

  @override
  Future<void> dispose() async {
    if (_closed) return;
    _closed = true;
    await _session.close();
  }
}
