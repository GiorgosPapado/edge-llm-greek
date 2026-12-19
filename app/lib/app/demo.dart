/// Default composition: EVERY external dependency is a fake. Nothing here is
/// a measurement, a real model, a real signature check or a real network call.
/// The UI shows the DEMO banner whenever [AppServices.fakes] is non-empty.
library;

import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:crypto/crypto.dart';
import 'package:http/http.dart' as http;

import '../device/device_info.dart';
import '../device/recommender.dart';
import '../download/interfaces.dart';
import '../licences/licence_notices.dart';
import '../rag/bm25.dart';
import '../rag/bundle.dart';
import '../rag/dense.dart';
import '../rag/normalize.dart';
import '../runtime/fake_runtime.dart';
import '../runtime/llm_runtime.dart';
import 'services.dart';

/// SYNTHETIC catalog (same numbers as test/device/fixtures/catalog_synthetic.json).
const String demoCatalogJson = '''
{
  "synthetic": true,
  "candidates": [
    {"model": "tiny-el", "quant": "Q4", "params_b": 1.0, "bits_per_weight": 4.5, "n_layers": 16, "n_kv_heads": 4, "head_dim": 64, "quality": 0.50, "download_gb": 0.7},
    {"model": "mid-ellinika", "quant": "Q4", "params_b": 2.0, "bits_per_weight": 4.5, "n_layers": 18, "n_kv_heads": 4, "head_dim": 128, "quality": 0.70, "download_gb": 1.4},
    {"model": "unscored-1p5b", "quant": "Q4", "params_b": 1.5, "bits_per_weight": 4.5, "n_layers": 16, "n_kv_heads": 4, "head_dim": 128, "download_gb": 1.0},
    {"model": "big-3b", "quant": "Q4", "params_b": 3.0, "bits_per_weight": 4.5, "n_layers": 24, "n_kv_heads": 4, "head_dim": 128, "quality": 0.80, "download_gb": 2.0},
    {"model": "huge-7b", "quant": "Q4", "params_b": 7.0, "bits_per_weight": 4.5, "n_layers": 32, "n_kv_heads": 8, "head_dim": 128, "quality": 0.90, "download_gb": 4.2}
  ],
  "tiers": [
    {
      "name": "A", "device": "synthetic-4gb", "ram_gb": 4, "p95_over_p50": 1.5,
      "envelope": {"params_b": [0.5, 4], "bits_per_weight": [4, 5], "prompt_tokens": [2000, 2000], "ctx": [4096, 4096]},
      "ttft": {"intercept": 0.4054651081081644, "coef": [0.8, 0, 0, 0], "mean": [0, 0, 0, 0], "scale": [1, 1, 1, 1]},
      "decode": {"intercept": 2.302585092994046, "coef": [-1, 0, 0, 0], "mean": [0, 0, 0, 0], "scale": [1, 1, 1, 1]}
    },
    {
      "name": "B", "device": "synthetic-8gb", "ram_gb": 8, "p95_over_p50": 1.5,
      "envelope": {"params_b": [0.5, 4], "bits_per_weight": [4, 5], "prompt_tokens": [2000, 2000], "ctx": [4096, 4096]},
      "ttft": {"intercept": 0, "coef": [0.8, 0, 0, 0], "mean": [0, 0, 0, 0], "scale": [1, 1, 1, 1]},
      "decode": {"intercept": 2.995732273553991, "coef": [-1, 0, 0, 0], "mean": [0, 0, 0, 0], "scale": [1, 1, 1, 1]}
    }
  ]
}
''';

const List<String> demoChunkTexts = [
  'Ο δάκος της ελιάς προσβάλλει τους καρπούς το καλοκαίρι. (κείμενο δοκιμής, όχι γεωπονική πληροφορία)',
  'Το σιτάρι σπέρνεται τον Νοέμβριο. (κείμενο δοκιμής, όχι γεωπονική πληροφορία)',
  'psekasmos elias me hali (kimeno dokimis, ohi geoponiki pliroforia)',
  'Olive fly control in summer. (demo text, not agronomic information)',
];

// Toy embedder: one axis per keyword. A real embedder is not wired yet.
const _topics = ['δακ', 'σιταρ', 'psekasmos', 'olive'];

Future<List<List<double>>> demoEmbedder(List<String> texts) async => [
      for (final t in texts) [for (final k in _topics) normalize(t).contains(k) ? 1.0 : 0.0],
    ];

Future<Bundle> demoBundle(Directory _) async {
  final chunks = [
    for (var i = 0; i < demoChunkTexts.length; i++)
      Chunk(docId: 'demo-doc-${i + 1}', index: 0, start: 0, end: demoChunkTexts[i].length, text: demoChunkTexts[i]),
  ];
  final dense = DenseIndex.fromVectors([
    for (var i = 0; i < chunks.length; i++) [for (var j = 0; j < _topics.length; j++) i == j ? 1.0 : 0.0],
  ]);
  final m = Manifest(
    bundleVersion: bundleVersion,
    embedderId: 'demo-toy-embedder',
    embedderRevision: 'none',
    normaliserVersion: normaliserVersion,
    corpusFingerprint: corpusFingerprint(chunks),
    denseDtype: 'fp32',
    nChunks: chunks.length,
    dim: _topics.length,
  );
  return Bundle(m, chunks, Bm25Index.build(demoChunkTexts), dense);
}

class FakeConnectivity implements ConnectivityProbe {
  FakeConnectivity([this.type = NetworkType.wifi]);
  NetworkType type;
  @override
  Future<NetworkType> current() async => type;
}

class FakeFreeSpace implements FreeSpaceProvider {
  FakeFreeSpace([this.bytes = 100 * 1000 * 1000 * 1000]);
  int bytes;
  @override
  Future<int> freeBytes(Directory dir) async => bytes;
}

/// In-memory "server": a signed manifest and fake model bytes, streamed in
/// small delayed chunks so progress, pause and resume are observable. Honours
/// `Range`. NOT a network client.
class FakeModelServer extends http.BaseClient {
  FakeModelServer(
    this.catalog, {
    this.modelBytes = 40000,
    this.chunkBytes = 4000,
    this.chunkDelay = const Duration(milliseconds: 20),
    this.corruptSha = false,
  }) : _bytes = Uint8List.fromList([for (var i = 0; i < modelBytes; i++) (i * 31 + 7) & 0xff]);

  final CandidateCatalog catalog;
  final int modelBytes;
  final int chunkBytes;
  final Duration chunkDelay;
  final bool corruptSha;
  final Uint8List _bytes;
  int requests = 0;

  static final Uri manifestUri = Uri.parse('https://demo.invalid/manifest.json');

  String get manifestEnvelope {
    final sha = corruptSha ? '0' * 64 : sha256.convert(_bytes).toString();
    final payload = jsonEncode({
      'entries': [
        for (final c in catalog.candidates)
          {
            'name': entryNameFor(c),
            'url': 'https://demo.invalid/models/${entryNameFor(c)}',
            'sha256': sha,
            'size': modelBytes,
            'version': '1',
          },
      ],
    });
    final sig = FakeVerifier.signatureFor(Uint8List.fromList(utf8.encode(payload)));
    return jsonEncode({'payload': payload, 'signature': base64.encode(sig)});
  }

  @override
  Future<http.StreamedResponse> send(http.BaseRequest request) async {
    requests++;
    if (request.url.path == '/manifest.json') {
      final body = utf8.encode(manifestEnvelope);
      return http.StreamedResponse(Stream.value(body), 200, contentLength: body.length, request: request);
    }
    final range = request.headers['Range'];
    final m = range == null ? null : RegExp(r'bytes=(\d+)-').firstMatch(range);
    final start = m == null ? 0 : int.parse(m.group(1)!);
    if (start >= modelBytes) return http.StreamedResponse(const Stream.empty(), 416, request: request);
    Stream<List<int>> body() async* {
      for (var o = start; o < modelBytes; o += chunkBytes) {
        await Future<void>.delayed(chunkDelay);
        yield _bytes.sublist(o, o + chunkBytes > modelBytes ? modelBytes : o + chunkBytes);
      }
    }

    return http.StreamedResponse(body(), start > 0 ? 206 : 200, contentLength: modelBytes - start, request: request);
  }
}

/// Fake composition for the demo app and for tests.
AppServices demoServices(
  Directory dataDir, {
  DeviceInfo? device,
  FakeModelServer? server,
  LlmRuntime? runtime,
  Future<LicenceNotices> Function()? loadLicences,
  ConnectivityProbe? connectivity,
  FreeSpaceProvider? freeSpace,
  SpeedProbe? speedProbe,
  Future<Directory?> Function()? externalDir,
  Future<Map<String, Object?>?> Function()? thermalSample,
  Future<String> Function()? loadSmokeQuestions,
  bool measuresOnDevice = false,
  String? catalogJson,
}) {
  final catalog = CandidateCatalog.fromJsonString(catalogJson ?? demoCatalogJson);
  return AppServices(
    dataDir: dataDir,
    deviceProbe: FakeDeviceProbe(
      device ?? const DeviceInfo(ramGb: 8, freeStorageGb: 50, soc: 'fake-soc', osVersion: 'fake-os'),
    ),
    speedProbe: speedProbe ?? FakeSpeedProbe(const SpeedProbeResult(decodeTps: 12, loadSeconds: 1.5)),
    externalDir: externalDir,
    thermalSample: thermalSample,
    loadSmokeQuestions: loadSmokeQuestions,
    measuresOnDevice: measuresOnDevice,
    catalog: catalog,
    runtime: runtime ??
        FakeRuntime(script: const ['Αυτή ', 'είναι ', 'δοκιμαστική ', 'απάντηση ', 'ψεύτικου ', 'μοντέλου.']),
    verifier: FakeVerifier(),
    httpClient: server ?? FakeModelServer(catalog),
    manifestUrl: FakeModelServer.manifestUri,
    connectivity: connectivity ?? FakeConnectivity(),
    freeSpace: freeSpace ?? FakeFreeSpace(),
    loadBundle: demoBundle,
    embedder: demoEmbedder,
    loadLicences: loadLicences ?? LicenceNotices.loadAsset,
    fakes: const [
      'runtime',
      'device probe',
      'speed probe',
      'manifest verifier',
      'http server',
      'connectivity',
      'free space',
      'embedder',
      'index bundle',
      'model catalog',
    ],
  );
}
