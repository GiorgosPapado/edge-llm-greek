// Real composition (lib/app/real_composition.dart) with injected assets, runtime and ONNX session: no phone, no
// network, no weights. Pins: the banner lists exactly the unmeasured parts, the committed signed manifest verifies
// with the real Ed25519 verifier, the bundled index installs once through IndexSync, and a missing or corrupt
// embedder asset is an explicit failed state (never a fake answer). Greek, English and Greeklish questions.
// Run: flutter test test/app/real_composition_test.dart
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:crypto/crypto.dart';
import 'package:edge_llm_app/app/app_controller.dart';
import 'package:edge_llm_app/app/demo.dart';
import 'package:flutter/foundation.dart' show FlutterError;
import 'package:edge_llm_app/app/real_composition.dart';
import 'package:edge_llm_app/app/services.dart';
import 'package:edge_llm_app/device/device_info.dart';
import 'package:edge_llm_app/download/ed25519_verifier.dart';
import 'package:edge_llm_app/download/interfaces.dart';
import 'package:edge_llm_app/download/manifest.dart';
import 'package:edge_llm_app/embed/fake_onnx_session.dart';
import 'package:edge_llm_app/runtime/fake_runtime.dart';
import 'package:edge_llm_app/runtime/llama_port.dart' show FakeLlamaPort;
import 'package:edge_llm_app/runtime/llama_runtime.dart';
import 'package:edge_llm_app/text/greeklish.dart' show Vocabulary;
import 'package:edge_llm_app/text/query_transform.dart';
import 'package:flutter_test/flutter_test.dart';

const _toyTokenizer = '../tests/fixtures/conformance/tokenizer_toy.edgetok';

/// Serves the committed assets from disk plus an in-memory embedder.
class _Assets implements AssetSource {
  _Assets({Map<String, List<int>>? embedder}) : _extra = embedder ?? {};
  final Map<String, List<int>> _extra;

  @override
  Future<ByteData> load(String key) async {
    final bytes = _extra[key] ?? (File(key).existsSync() && !key.startsWith('assets/local/') ? File(key).readAsBytesSync() : null);
    if (bytes == null) throw FlutterError('Unable to load asset: $key');
    return ByteData.sublistView(Uint8List.fromList(bytes));
  }

  @override
  Future<String> loadString(String key) async => utf8.decode((await load(key)).buffer.asUint8List());
}

Map<String, List<int>> _embedderAssets({String? wrongSha, String revision = embedderRevision}) {
  final model = [1, 2, 3, 4];
  final tok = File(_toyTokenizer).readAsBytesSync();
  final info = {
    'embedder_id': embedderId,
    'embedder_revision': revision,
    'files': {
      'embedder.onnx': {'sha256': wrongSha ?? sha256.convert(model).toString(), 'size': model.length},
      'tokenizer.edgetok': {'sha256': sha256.convert(tok).toString(), 'size': tok.length},
    },
  };
  return {
    'assets/local/embedder.json': utf8.encode(jsonEncode(info)),
    'assets/local/embedder.onnx': model,
    'assets/local/tokenizer.edgetok': tok,
  };
}


void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  late Directory dir;
  setUp(() => dir = Directory.systemTemp.createTempSync('real_comp_'));
  tearDown(() => dir.deleteSync(recursive: true));

  Future<AppServices> make(AssetSource assets, {List<File>? sessionFiles}) => realServices(
        dir,
        assets: assets,
        runtime: FakeRuntime(script: const ['ok']),
        deviceProbe: FakeDeviceProbe(const DeviceInfo(ramGb: 8, freeStorageGb: 50, soc: 's', osVersion: 'o')),
        connectivity: FakeConnectivity(),
        freeSpace: FakeFreeSpace(),
        sessionFactory: (f, t) async {
          sessionFiles?.add(f);
          return FakeOnnxSession(hiddenSize: 384, lookup: (ids) => Float32List(ids.length * 384)..fillRange(0, ids.length * 384, 0.5));
        },
        loadLicences: () async => throw UnimplementedError(),
      );

  test('the banner names exactly the unmeasured parts and the verifier is the real Ed25519 one', () async {
    final s = await make(_Assets(embedder: _embedderAssets()));
    expect(s.verifier, isA<Ed25519Verifier>());
    expect(s.verifier, isNot(isA<FakeVerifier>()));
    expect(s.bannerKey, 'demo.bannerReal');
    expect(s.isDemo, isTrue);
    expect(s.fakes, realCompositionUnmeasured);
    expect(s.fakes.join(' | '), allOf(contains('unmeasured placeholder numbers'), contains('invented sample passages'), contains('DEV key'), contains('unverified')));
    for (final gone in ['runtime', 'embedder', 'index bundle', 'http server', 'manifest verifier']) {
      expect(s.fakes, isNot(contains(gone)));
    }
    expect(s.catalog.synthetic, isTrue);
    expect(s.catalog.candidates.map((c) => c.name), containsAll(['Qwen3-1.7B', 'Qwen3-4B']));
  });

  test('speed-probe runtime metadata is read from the runtime that was constructed, not hardcoded', () async {
    for (final (threads, ctx) in [(3, 2048), (6, 8192)]) {
      final rt = LlamaRuntime(modelPath: '', threads: threads, contextSize: ctx, port: FakeLlamaPort());
      final s = await realServices(
        dir,
        assets: _Assets(embedder: _embedderAssets()),
        runtime: rt,
        deviceProbe: FakeDeviceProbe(const DeviceInfo(ramGb: 8, freeStorageGb: 50, soc: 's', osVersion: 'o')),
        connectivity: FakeConnectivity(),
        freeSpace: FakeFreeSpace(),
        loadLicences: () async => throw UnimplementedError(),
      );
      expect(s.runtimeMeta['threads'], threads);
      expect(s.runtimeMeta['ctx'], ctx);
      expect(s.runtimeMeta['threads'], rt.threads);
      expect(s.runtimeMeta['ctx'], rt.contextSize);
      final probe = s.speedProbe as InstalledModelSpeedProbe;
      expect(probe.threads, threads);
      expect(probe.contextSize, ctx);
    }
    // A runtime without such settings reports null instead of a made-up number.
    final s = await make(_Assets(embedder: _embedderAssets()));
    expect(s.runtimeMeta['threads'], isNull);
    expect(s.runtimeMeta['ctx'], isNull);
  });

  test('the bundled signed manifest verifies and lists every catalog candidate with a commit-pinned URL', () async {
    final s = await make(_Assets(embedder: _embedderAssets()));
    final resp = await s.httpClient.get(s.manifestUrl);
    expect(resp.statusCode, 200);
    final m = Manifest.parseSigned(resp.body, s.verifier);
    for (final c in s.catalog.candidates) {
      final e = m.entry(entryNameFor(c));
      expect(e.url, matches(RegExp(r'^https://huggingface\.co/[^/]+/[^/]+/resolve/[0-9a-f]{40}/.+\.gguf$')));
      expect(e.sha256, hasLength(64));
      expect(e.size, greaterThan(100000000));
    }
    // A manifest signed by anyone else is refused.
    final env = jsonDecode(resp.body) as Map<String, dynamic>;
    env['payload'] = (env['payload'] as String).replaceFirst('huggingface.co', 'evil.example');
    expect(() => Manifest.parseSigned(jsonEncode(env), s.verifier), throwsA(isA<DownloadException>()));
  });

  test('loadBundle copies the embedder once, installs the index through IndexSync once, and checks ids', () async {
    final files = <File>[];
    final s = await make(_Assets(embedder: _embedderAssets()), sessionFiles: files);
    final b = await s.loadBundle(dir);
    expect(b.manifest.embedderId, embedderId);
    expect(b.manifest.embedderRevision, embedderRevision);
    expect(b.chunks, hasLength(64));
    expect(b.manifest.gate?.score, 'margin'); // the bundled index ships the provisional S2 gate block
    expect(b.manifest.gate?.status, 'provisional_synthetic');
    expect(File('${dir.path}/embedder/embedder.onnx').readAsBytesSync(), [1, 2, 3, 4]);
    expect(File('${dir.path}/index/current.json').existsSync(), isTrue);
    final stamp = File('${dir.path}/embedder/embedder.onnx').statSync().modified;
    final b2 = await (await make(_Assets(embedder: _embedderAssets()))).loadBundle(dir); // second run
    expect(b2.chunks, hasLength(64));
    expect(File('${dir.path}/embedder/embedder.onnx').statSync().modified, stamp, reason: 'not copied again');
    expect(Directory('${dir.path}/index/bundles').listSync(), hasLength(1));
    // The embedder works through the injected session (lazy, shared with loadBundle's preflight).
    final v = await s.embedder(['ελιά', 'olive', 'elia']);
    expect(v, hasLength(3));
    expect(v.first, hasLength(384));
  });

  test('missing embedder assets: explicit StartupFailure, no demo embedder', () async {
    final s = await make(_Assets());
    await expectLater(s.loadBundle(dir), throwsA(isA<StartupFailure>().having((e) => e.key, 'key', 'start.embedder.missing')));
    await expectLater(s.embedder(['x']), throwsA(isA<StartupFailure>()));
  });

  test('a corrupt embedder asset (hash mismatch) is a load failure; nothing is installed', () async {
    final s = await make(_Assets(embedder: _embedderAssets(wrongSha: '0' * 64)));
    await expectLater(s.loadBundle(dir), throwsA(isA<StartupFailure>().having((e) => e.key, 'key', 'start.embedder.load')));
    expect(File('${dir.path}/embedder/embedder.onnx').existsSync(), isFalse);
  });

  test('an embedder asset for another revision is refused (bundle/embedder mismatch is never silent)', () async {
    final s = await make(_Assets(embedder: _embedderAssets(revision: 'f' * 40)));
    await expectLater(s.loadBundle(dir), throwsA(isA<StartupFailure>().having((e) => e.key, 'key', 'start.embedder.load')));
  });

  test('controller: an installed model with missing embedder assets ends in the failed state, not ready', () async {
    final s = await make(_Assets());
    Directory('${dir.path}/models/slot_A').createSync(recursive: true);
    File('${dir.path}/models/slot_A/m.gguf').writeAsBytesSync([0]);
    File('${dir.path}/models/active.json').writeAsStringSync(jsonEncode({'active': 'A', 'file': 'm.gguf', 'version': '1'}));
    File('${dir.path}/settings.json').writeAsStringSync(jsonEncode({'lang': 'en', 'onboarded': true}));
    final c = AppController(s);
    await c.start();
    expect(c.phase, AppPhase.failed);
    expect(c.failureKey, 'start.embedder.missing');
    expect(c.chat, isNull);
    c.dispose();
  });

  test('controller: probe without an installed model shows no speed number', () async {
    final s = await make(_Assets(embedder: _embedderAssets()));
    File('${dir.path}/settings.json').writeAsStringSync(jsonEncode({'lang': 'el', 'onboarded': true}));
    final c = AppController(s);
    await c.start();
    expect(c.phase, AppPhase.recommendation);
    expect(c.speed, isNull);
    expect(c.recommendation, isNotNull);
    c.dispose();
  });

  group('Greek, English and Greeklish questions against the real bundled vocabulary', () {
    for (final q in ['ο δάκος της ελιάς', 'olive fly', 'o dakos tis elias']) {
      test(q, () async {
        final s = await make(_Assets(embedder: _embedderAssets()));
        final b = await s.loadBundle(dir);
        final t = greeklishQueryTransform(Vocabulary.fromTexts([for (final c in b.chunks) c.text]));
        final variants = await t(q);
        expect(variants, isNotEmpty);
        expect(variants.first, isNotEmpty);
        if (q == 'o dakos tis elias') expect(variants.join(' '), contains('δάκος'));
      });
    }
  });
}
