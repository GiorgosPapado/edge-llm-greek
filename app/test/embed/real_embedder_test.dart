// Composition of the real embedder (lib/app/real_embedder.dart) with an injected session factory: no native code.
// Pins: missing model/tokenizer -> null (the demo embedder stays), nothing is loaded at build time, the session
// factory receives the model file and the thread count, and the tokenizer asset parses on a worker isolate.
import 'dart:io';
import 'dart:typed_data';

import 'package:edge_llm_app/app/real_embedder.dart';
import 'package:edge_llm_app/embed/fake_onnx_session.dart';
import 'package:edge_llm_app/embed/onnx_session.dart';
import 'package:flutter_test/flutter_test.dart';

const _toyAsset = '../tests/fixtures/conformance/tokenizer_toy.edgetok';

void main() {
  late Directory dir;
  setUp(() => dir = Directory.systemTemp.createTempSync('real_embedder_test'));
  tearDown(() => dir.deleteSync(recursive: true));

  test('returns null when the model is missing or not installed', () {
    expect(buildRealEmbedder(model: null), isNull);
    expect(buildRealEmbedder(model: File('${dir.path}/absent.onnx')), isNull);
  });

  test('returns null when the tokenizer asset is not next to the model', () {
    final model = File('${dir.path}/model.onnx')..writeAsBytesSync([0]);
    expect(buildRealEmbedder(model: model), isNull);
  });

  test('builds lazily and passes the model file and thread count to the session factory', () async {
    final model = File('${dir.path}/model.onnx')..writeAsBytesSync([0]);
    File(_toyAsset).copySync('${dir.path}/$embedderTokenizerAssetName');
    final calls = <String>[];
    final e = buildRealEmbedder(
      model: model,
      threads: 3,
      sessionFactory: (f, t) async {
        calls.add('${f.path}|$t');
        return FakeOnnxSession(
          hiddenSize: 384,
          lookup: (ids) =>
              Float32List(ids.length * 384)
                ..fillRange(0, ids.length * 384, 0.5),
        );
      },
    );
    expect(e, isNotNull);
    expect(calls, isEmpty, reason: 'building must not load the model');
    final out = await e!.embedQueries(['ελιά', 'elia', 'pote?']);
    expect(out.length, 3);
    expect(out.first.length, 384);
    expect(calls, ['${model.path}|3']);
    await e.dispose();
  });

  test('a corrupt tokenizer asset surfaces as EmbedderException', () async {
    final model = File('${dir.path}/model.onnx')..writeAsBytesSync([0]);
    File('${dir.path}/$embedderTokenizerAssetName').writeAsBytesSync([1, 2, 3]);
    final e = buildRealEmbedder(
      model: model,
      sessionFactory: (f, t) async =>
          FakeOnnxSession(hiddenSize: 384, lookup: (i) => Float32List(0)),
    )!;
    await expectLater(e.embedQueries(['x']), throwsA(isA<EmbedderException>()));
  });
}
