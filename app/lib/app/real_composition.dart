/// REAL composition for the personal Android test build. Everything that can be real is real: Android probes,
/// llama.cpp runtime, Ed25519 manifest verification, `dart:io` HTTP with timeouts, the e5-small ONNX embedder and the
/// installed index. What is still placeholder or unverified is named in [AppServices.fakes] (the banner shows exactly
/// that list, nothing more and nothing less).
///
/// Nothing in here has run on a phone yet.
library;

import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:crypto/crypto.dart';
import 'package:flutter/services.dart' show rootBundle;
import 'package:http/http.dart' as http;
import 'package:http/io_client.dart';
import 'package:path_provider/path_provider.dart' show getExternalStorageDirectory;

import '../download/atomic_file.dart';
import '../download/ed25519_verifier.dart';
import '../download/index_sync.dart';
import '../download/interfaces.dart';
import '../download/model_slots.dart';
import '../embed/e5_embedder.dart';
import '../embed/onnx_session.dart';
import '../device/device_info.dart';
import '../device/recommender.dart';
import '../licences/licence_notices.dart';
import '../platform/android_probes.dart';
import '../rag/bundle.dart';
import '../runtime/llama_runtime.dart';
import '../runtime/llm_runtime.dart';
import 'real_embedder.dart';
import 'services.dart';

/// Banner entries of the real composition: what is still placeholder / unverified.
const List<String> realCompositionUnmeasured = [
  'model catalog: unmeasured placeholder numbers',
  'index: invented sample passages, not agronomic information',
  'manifest signing: DEV key (personal test build)',
  'licences: all unverified',
  'speed probe: needs an installed model, no number before then',
];

/// Pseudo-URL of the signed manifest bundled as an app asset (no hosting needed).
final Uri bundledManifestUri = Uri.parse('app-asset:///manifest.json');

const String embedderId = 'multilingual-e5-small';

/// Commit sha of intfloat/multilingual-e5-small (data/registry/embedders.yaml); the bundle must carry the same.
const String embedderRevision = '614241f622f53c4eeff9890bdc4f31cfecc418b3';

const String embedderAssetInfo = 'assets/local/embedder.json';
const String bundledIndexDir = 'assets/index';
const List<String> bundledIndexFiles = ['manifest.json', 'chunks.json', 'bm25.json', 'vectors.bin'];

/// Reads bundled assets (production: `rootBundle`; tests inject a map).
abstract class AssetSource {
  Future<ByteData> load(String key);
  Future<String> loadString(String key);
}

class RootBundleAssets implements AssetSource {
  const RootBundleAssets();
  @override
  Future<ByteData> load(String key) => rootBundle.load(key);
  @override
  Future<String> loadString(String key) => rootBundle.loadString(key);
}

/// HTTP client for the real build: `app-asset:` URLs are answered from the bundled assets (the signed manifest),
/// everything else goes to [inner] (a real `dart:io` client). Redirects are followed by the inner client.
class BundledAssetClient extends http.BaseClient {
  BundledAssetClient(this.inner, this.assets);
  final http.Client inner;
  final AssetSource assets;

  @override
  Future<http.StreamedResponse> send(http.BaseRequest request) async {
    if (request.url.scheme != 'app-asset') return inner.send(request);
    try {
      final bytes = (await assets.load(request.url.path.replaceFirst(RegExp('^/'), 'assets/'))).buffer.asUint8List();
      return http.StreamedResponse(Stream.value(bytes), 200, contentLength: bytes.length, request: request);
    } on Object {
      return http.StreamedResponse(const Stream.empty(), 404, request: request);
    }
  }

  @override
  void close() => inner.close();
}

/// `dart:io` client with connect and idle timeouts (DownloadManager adds per-request timeouts on top).
http.Client realHttpClient() => IOClient(
      HttpClient()
        ..connectionTimeout = const Duration(seconds: 30)
        ..idleTimeout = const Duration(seconds: 30),
    );

/// Prepares the embedder files, installs the bundled index and loads it. One instance per app run.
class RealAssetsLoader {
  RealAssetsLoader({required this.dataDir, this.assets = const RootBundleAssets(), this.sessionFactory, this.threads = 2});

  final Directory dataDir;
  final AssetSource assets;
  final SessionFactory? sessionFactory;
  final int threads;

  Directory get _embedderDir => Directory('${dataDir.path}/embedder');
  Future<E5Embedder>? _embedder;

  /// Copies the embedder model and tokenizer out of the app assets into app-private storage (once; re-copied when
  /// the size or recorded SHA-256 differs) and returns the embedder. Failures are [StartupFailure]; there is no
  /// demo embedder to fall back to.
  Future<E5Embedder> embedder() => _embedder ??= _prepare().catchError((Object e) {
        _embedder = null; // allow a retry
        throw e;
      });

  Future<E5Embedder> _prepare() async {
    final Map<String, dynamic> info;
    try {
      info = jsonDecode(await assets.loadString(embedderAssetInfo)) as Map<String, dynamic>;
    } on Object {
      throw StartupFailure('start.embedder.missing', 'assets/local/embedder.json not in this build');
    }
    if (info['embedder_id'] != embedderId || info['embedder_revision'] != embedderRevision) {
      throw StartupFailure('start.embedder.load', 'embedder asset is not $embedderId@$embedderRevision');
    }
    final files = (info['files'] as Map<String, dynamic>).cast<String, Map<String, dynamic>>();
    await _embedderDir.create(recursive: true);
    for (final name in const ['embedder.onnx', embedderTokenizerAssetName]) {
      final meta = files[name];
      if (meta == null) throw StartupFailure('start.embedder.missing', name);
      await _ensureCopied(name, meta['sha256'] as String, (meta['size'] as num).toInt());
    }
    final e = buildRealEmbedder(
      model: File('${_embedderDir.path}/embedder.onnx'),
      tokenizerAsset: File('${_embedderDir.path}/$embedderTokenizerAssetName'),
      threads: threads,
      sessionFactory: sessionFactory ?? ortSessionFactory,
    );
    if (e == null) throw StartupFailure('start.embedder.missing', 'copied files not found');
    try {
      final v = await e.embedQueries(['δοκιμή']);
      if (v.length != 1 || v.first.length != e.hiddenSize) throw EmbedderException('unexpected embedding shape');
    } on Object catch (x) {
      throw StartupFailure('start.embedder.load', '$x');
    }
    return e;
  }

  Future<void> _ensureCopied(String name, String sha, int size) async {
    final target = File('${_embedderDir.path}/$name');
    final marker = File('${target.path}.sha256');
    if (await target.exists() && await target.length() == size && await marker.exists() && (await marker.readAsString()).trim() == sha) {
      return;
    }
    final ByteData data;
    try {
      data = await assets.load('assets/local/$name');
    } on Object {
      throw StartupFailure('start.embedder.missing', name);
    }
    final bytes = data.buffer.asUint8List(data.offsetInBytes, data.lengthInBytes);
    if (bytes.length != size || sha256.convert(bytes).toString() != sha) {
      throw StartupFailure('start.embedder.load', '$name does not match its recorded SHA-256');
    }
    await deleteIfExists(marker);
    final tmp = File('${target.path}.tmp');
    await tmp.writeAsBytes(bytes, flush: true);
    await deleteIfExists(target);
    await tmp.rename(target.path);
    await marker.writeAsString(sha, flush: true);
  }

  /// `Embedder` for the retrieval pipeline: loads lazily through [embedder].
  Future<List<List<double>>> embed(List<String> texts) async => (await embedder()).embedQueries(texts);

  /// Installs the bundled index when it is newer than the installed one (through [IndexSync]), checks the embedder
  /// first, then loads the bundle with the embedder id/revision/normaliser checks active.
  Future<Bundle> loadBundle(Directory dir) async {
    await embedder(); // explicit failure before anything is shown as ready
    final sync = IndexSync(Directory('${dir.path}/index'));
    try {
      final version = ((jsonDecode(await assets.loadString('$bundledIndexDir/index_version.json')) as Map)['version'] as num).toInt();
      final cur = int.tryParse(await sync.currentVersion() ?? '');
      if (cur == null || version > cur) {
        await sync.installLocal('$version', (staging) async {
          for (final f in bundledIndexFiles) {
            final d = await assets.load('$bundledIndexDir/$f');
            await File('${staging.path}/$f').writeAsBytes(d.buffer.asUint8List(d.offsetInBytes, d.lengthInBytes), flush: true);
          }
        });
      }
      final current = await sync.currentBundle();
      if (current == null) throw StateError('no installed index');
      return loadBundleDir(current, embedderId: embedderId, embedderRevision: embedderRevision);
    } on Object catch (e) {
      throw StartupFailure('start.index', '$e');
    }
  }
}

/// Speed probe that needs a model: measures only when one is installed, otherwise reports [SpeedProbeUnavailable]
/// (the setup screen then shows no speed line). It never returns a made-up number.
class InstalledModelSpeedProbe implements SpeedProbe {
  InstalledModelSpeedProbe(
    this.slots, {
    this.threads = defaultLlamaThreads,
    this.contextSize = defaultLlamaContextSize,
    LlamaRuntime Function()? makeRuntime,
  }) : _make = makeRuntime ?? (() => LlamaRuntime(modelPath: '', threads: threads, contextSize: contextSize));
  final ModelSlots slots;

  /// Same thread count and context the chat runtime was built with (the composition passes them through).
  final int threads;
  final int contextSize;
  final LlamaRuntime Function() _make;

  @override
  Future<SpeedProbeResult> run({Duration timeout = const Duration(seconds: 10)}) async {
    final model = await slots.activeFile();
    if (model == null) throw SpeedProbeUnavailable('no model installed yet');
    final rt = _make();
    try {
      await rt.load(model.path);
      return await LlamaSpeedProbe(runtime: rt).run(timeout: timeout);
    } finally {
      await rt.unload();
    }
  }
}

/// `/sdcard/Android/data/<pkg>/files` on Android (pullable with adb); null where the platform has none.
Future<Directory?> _externalFilesDir() => getExternalStorageDirectory();

/// Thermal/battery reading, or null when the platform reports nothing usable.
Future<Map<String, Object?>?> _platformThermal() async {
  try {
    return (await ThermalSampler().sample()).toJson();
  } on Object {
    return null;
  }
}

/// The real composition. [assets] and [runtime] are injectable for tests; production passes nothing.
Future<AppServices> realServices(
  Directory dataDir, {
  AssetSource assets = const RootBundleAssets(),
  http.Client? inner,
  LlmRuntime? runtime,
  SessionFactory? sessionFactory,
  DeviceProbe? deviceProbe,
  ConnectivityProbe? connectivity,
  FreeSpaceProvider? freeSpace,
  SpeedProbe? speedProbe,
  Future<LicenceNotices> Function()? loadLicences,
  Future<Directory?> Function()? externalDir,
  Future<Map<String, Object?>?> Function()? thermalSample,
}) async {
  final catalog = CandidateCatalog.fromJsonString(await assets.loadString('assets/catalog.json'));
  final loader = RealAssetsLoader(dataDir: dataDir, assets: assets, sessionFactory: sessionFactory);
  // Single source of truth for threads/ctx: the runtime that is constructed here (or injected) is the one that is
  // described in the speed-probe JSON, and the probe's own runtime is built with the same two values.
  final rt = runtime ?? LlamaRuntime(modelPath: '');
  final llama = rt is LlamaRuntime ? rt : null;
  return AppServices(
    dataDir: dataDir,
    deviceProbe: deviceProbe ?? AndroidDeviceProbe(),
    speedProbe: speedProbe ??
        InstalledModelSpeedProbe(
          ModelSlots(Directory('${dataDir.path}/models')),
          threads: llama?.threads ?? defaultLlamaThreads,
          contextSize: llama?.contextSize ?? defaultLlamaContextSize,
        ),
    catalog: catalog,
    runtime: rt,
    verifier: Ed25519Verifier.dev(),
    httpClient: BundledAssetClient(inner ?? realHttpClient(), assets),
    manifestUrl: bundledManifestUri,
    connectivity: connectivity ?? AndroidConnectivityProbe(),
    freeSpace: freeSpace ?? AndroidFreeSpaceProvider(),
    loadBundle: loader.loadBundle,
    embedder: loader.embed,
    loadLicences: loadLicences ?? LicenceNotices.loadAsset,
    fakes: realCompositionUnmeasured,
    bannerKey: 'demo.bannerReal',
    externalDir: externalDir ?? _externalFilesDir,
    thermalSample: thermalSample ?? _platformThermal,
    loadSmokeQuestions: () => assets.loadString('assets/smoke_questions.json'),
    runtimeMeta: {
      'runtime': 'llamadart 0.25.0 (llama.cpp)',
      'threads': llama?.threads, // null when an injected non-llama runtime has no such setting: said, not invented
      'ctx': llama?.contextSize,
      'prompt_chars': defaultSpeedProbePrompt.runes.length,
      'max_tokens': defaultSpeedProbeMaxTokens,
    },
    measuresOnDevice: runtime == null && speedProbe == null,
  );
}
