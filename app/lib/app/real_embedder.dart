import 'dart:io';
import 'dart:isolate';
import 'dart:typed_data';

import '../download/model_slots.dart';
import '../embed/e5_embedder.dart';
import '../embed/onnx_session.dart';
import '../embed/ort_onnx_session.dart';
import '../embed/tokenizer.dart';

/// File name of the compact tokenizer asset (EDGETOK1) that must sit next to the ONNX model file.
const String embedderTokenizerAssetName = 'tokenizer.edgetok';

/// Creates the ONNX session for a model file. Injected so the composition is testable without native code.
typedef SessionFactory = Future<OnnxSession> Function(File model, int threads);

Future<OnnxSession> ortSessionFactory(File model, int threads) =>
    OrtOnnxSession.create(model, threads: threads);

/// Parses the tokenizer asset on a worker isolate (the vocabulary has ~250k pieces).
Future<BatchTokenize> loadTokenizerAsset(File asset) async {
  final Uint8List bytes = await asset.readAsBytes();
  final tok = await Isolate.run(() => EdgeTokenizer.fromBytes(bytes));
  return tok.encodeBatch;
}

/// Builds the real multilingual-e5-small embedder, or returns null when the model file or the tokenizer asset is
/// missing (the caller then keeps the demo embedder and the DEMO banner). Nothing is read or loaded here: the
/// returned embedder loads lazily on its first call.
E5Embedder? buildRealEmbedder({
  required File? model,
  File? tokenizerAsset,
  int threads = 2,
  SessionFactory sessionFactory = ortSessionFactory,
}) {
  if (model == null || !model.existsSync()) return null;
  final asset =
      tokenizerAsset ??
      File('${model.parent.path}/$embedderTokenizerAssetName');
  if (!asset.existsSync()) return null;
  return E5Embedder(
    loadTokenizer: () => loadTokenizerAsset(asset),
    loadSession: () => sessionFactory(model, threads),
  );
}

/// Same, with the model taken from the download manager's active slot (tokenizer asset in the same folder).
Future<E5Embedder?> buildRealEmbedderFromSlots(
  ModelSlots slots, {
  int threads = 2,
  SessionFactory sessionFactory = ortSessionFactory,
}) async => buildRealEmbedder(
  model: await slots.activeFile(),
  threads: threads,
  sessionFactory: sessionFactory,
);
