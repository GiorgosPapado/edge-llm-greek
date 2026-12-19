import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:crypto/crypto.dart';

import 'bm25.dart';
import 'dense.dart';
import 'gate.dart';
import 'normalize.dart';

const int bundleVersion = 1;

/// The bundle cannot be used with the installed embedder / normaliser, or it is corrupt.
class BundleMismatch implements Exception {
  BundleMismatch(this.message);
  final String message;
  @override
  String toString() => 'BundleMismatch: $message';
}

class Chunk {
  const Chunk({required this.docId, required this.index, required this.start, required this.end, required this.text});

  factory Chunk.fromJson(Map<String, dynamic> j) => Chunk(
        docId: j['doc_id'] as String,
        index: (j['index'] as num).toInt(),
        start: (j['start'] as num).toInt(),
        end: (j['end'] as num).toInt(),
        text: j['text'] as String,
      );

  final String docId;
  final int index;
  final int start;
  final int end;
  final String text;

  String get chunkId => '$docId#$index';
}

class Manifest {
  const Manifest({
    required this.bundleVersion,
    required this.embedderId,
    required this.embedderRevision,
    required this.normaliserVersion,
    required this.corpusFingerprint,
    required this.denseDtype,
    required this.nChunks,
    required this.dim,
    this.gate,
  });

  factory Manifest.fromJson(Map<String, dynamic> j) => Manifest(
        bundleVersion: (j['bundle_version'] as num).toInt(),
        embedderId: j['embedder_id'] as String,
        embedderRevision: j['embedder_revision'] as String,
        normaliserVersion: j['normaliser_version'] as String,
        corpusFingerprint: j['corpus_fingerprint'] as String,
        denseDtype: j['dense_dtype'] as String,
        nChunks: (j['n_chunks'] as num).toInt(),
        dim: (j['dim'] as num).toInt(),
        gate: _gateFrom(j['gate']),
      );

  static GateConfig? _gateFrom(Object? raw) {
    if (raw == null) return null;
    if (raw is! Map<String, dynamic>) throw GateConfigError('gate block must be an object');
    return GateConfig.fromJson(raw);
  }

  final int bundleVersion;
  final String embedderId;
  final String embedderRevision;
  final String normaliserVersion;
  final String corpusFingerprint;
  final String denseDtype;
  final int nChunks;
  final int dim;

  /// Optional not-found gate block; null (old bundle) -> the pipeline uses the placeholder 0.3 cosine rule.
  final GateConfig? gate;
}

class Bundle {
  const Bundle(this.manifest, this.chunks, this.bm25, this.dense);
  final Manifest manifest;
  final List<Chunk> chunks;
  final Bm25Index bm25;
  final DenseIndex dense;
}

/// SHA-256 over chunk ids and texts, each length-prefixed (8 bytes big-endian), same as the Python reference.
String corpusFingerprint(List<Chunk> chunks) {
  final out = <int>[];
  for (final c in chunks) {
    for (final part in [c.chunkId, c.text]) {
      final data = utf8.encode(part);
      out.addAll((ByteData(8)..setUint64(0, data.length, Endian.big)).buffer.asUint8List());
      out.addAll(data);
    }
  }
  return sha256.convert(out).toString();
}

/// Builds a bundle from already-decoded parts and validates it against the installed embedder.
///
/// [matrix] is the raw little-endian row-major matrix (`vectors.bin`: float32 for fp32, int8 for int8) and
/// [scales] the little-endian float32 per-row scales (`scales.bin`, int8 only). The Python `vectors.npz` is
/// not read on the device; the exporter writes these raw files (see docs, follow-up).
Bundle loadBundleFromParts({
  required Map<String, dynamic> manifestJson,
  required List<dynamic> chunksJson,
  required Map<String, dynamic> bm25Json,
  required Uint8List matrix,
  Uint8List? scales,
  required String embedderId,
  required String embedderRevision,
  String expectedNormaliserVersion = normaliserVersion,
}) {
  final Manifest manifest;
  try {
    manifest = Manifest.fromJson(manifestJson);
  } on GateConfigError catch (e) {
    throw BundleMismatch('invalid gate block: ${e.message}');
  }
  if (manifest.bundleVersion != bundleVersion) {
    throw BundleMismatch('bundle version ${manifest.bundleVersion} != $bundleVersion');
  }
  if (manifest.embedderId != embedderId || manifest.embedderRevision != embedderRevision) {
    throw BundleMismatch(
        'embedder ${manifest.embedderId}@${manifest.embedderRevision} != installed $embedderId@$embedderRevision');
  }
  if (manifest.normaliserVersion != expectedNormaliserVersion) {
    throw BundleMismatch('normaliser ${manifest.normaliserVersion} != $expectedNormaliserVersion');
  }
  final chunks = [for (final c in chunksJson) Chunk.fromJson(c as Map<String, dynamic>)];
  if (chunks.length != manifest.nChunks || corpusFingerprint(chunks) != manifest.corpusFingerprint) {
    throw BundleMismatch('corpus fingerprint mismatch (chunks changed or corrupt)');
  }
  final bm25 = Bm25Index.fromJson(bm25Json);
  if (bm25.nDocs != manifest.nChunks) throw BundleMismatch('bm25 document count does not match manifest');
  final cells = manifest.nChunks * manifest.dim;
  final DenseIndex dense;
  switch (manifest.denseDtype) {
    case 'fp32':
      if (matrix.length != cells * 4) throw BundleMismatch('vector matrix shape does not match manifest');
      dense = DenseIndex.fp32(_floats(matrix), manifest.dim);
    case 'int8':
      if (matrix.length != cells) throw BundleMismatch('vector matrix shape does not match manifest');
      if (scales == null || scales.length != manifest.nChunks * 4) throw BundleMismatch('int8 scales missing or wrong size');
      dense = DenseIndex.int8(Int8List.fromList(matrix), _floats(scales), manifest.dim);
    default:
      throw BundleMismatch('unsupported dense dtype ${manifest.denseDtype}');
  }
  return Bundle(manifest, chunks, bm25, dense);
}

Float32List _floats(Uint8List bytes) {
  final bd = ByteData.sublistView(bytes);
  final out = Float32List(bytes.length ~/ 4);
  for (var i = 0; i < out.length; i++) {
    out[i] = bd.getFloat32(i * 4, Endian.little);
  }
  return out;
}

/// Loads `manifest.json`, `chunks.json`, `bm25.json`, `vectors.bin` (+ `scales.bin`) from [dir].
Bundle loadBundleDir(Directory dir, {required String embedderId, required String embedderRevision}) {
  dynamic readJson(String name) => jsonDecode(File('${dir.path}/$name').readAsStringSync());
  final scalesFile = File('${dir.path}/scales.bin');
  return loadBundleFromParts(
    manifestJson: readJson('manifest.json') as Map<String, dynamic>,
    chunksJson: readJson('chunks.json') as List<dynamic>,
    bm25Json: readJson('bm25.json') as Map<String, dynamic>,
    matrix: File('${dir.path}/vectors.bin').readAsBytesSync(),
    scales: scalesFile.existsSync() ? scalesFile.readAsBytesSync() : null,
    embedderId: embedderId,
    embedderRevision: embedderRevision,
  );
}
