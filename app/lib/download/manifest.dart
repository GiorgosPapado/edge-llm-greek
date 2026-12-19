import 'dart:convert';
import 'dart:typed_data';

import 'interfaces.dart';

final RegExp _safeName = RegExp(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$');

/// True for a plain file/version name: no separators, no `..`.
bool isSafeName(String s) => _safeName.hasMatch(s) && !s.contains('..');

class ManifestEntry {
  ManifestEntry({
    required this.name,
    required this.url,
    required this.sha256,
    required this.size,
    required this.version,
  });

  final String name;
  final String url;
  final String sha256;
  final int size;
  final String version;

  factory ManifestEntry.fromJson(Map<String, dynamic> j) {
    final e = ManifestEntry(
      name: j['name'] as String,
      url: j['url'] as String,
      sha256: (j['sha256'] as String).toLowerCase(),
      size: j['size'] as int,
      version: j['version'] as String,
    );
    if (!isSafeName(e.name) || !isSafeName(e.version)) {
      throw DownloadException(DownloadFailure.unsafeName, 'entry name/version');
    }
    if (!RegExp(r'^[0-9a-f]{64}$').hasMatch(e.sha256) || e.size <= 0) {
      throw DownloadException(DownloadFailure.badManifest, e.name);
    }
    return e;
  }
}

class Manifest {
  Manifest(this.entries);
  final List<ManifestEntry> entries;

  ManifestEntry entry(String name) => entries.firstWhere(
        (e) => e.name == name,
        orElse: () => throw DownloadException(DownloadFailure.badManifest, 'missing $name'),
      );

  /// Envelope: `{"payload": "<json text>", "signature": "<base64>"}`.
  /// The signature covers the exact UTF-8 bytes of `payload`, so no
  /// canonicalisation is needed. The payload is parsed only after the
  /// signature verifies.
  static Manifest parseSigned(String envelopeJson, Verifier verifier) {
    try {
      final env = jsonDecode(envelopeJson) as Map<String, dynamic>;
      final payload = Uint8List.fromList(utf8.encode(env['payload'] as String));
      final sig = Uint8List.fromList(base64.decode(env['signature'] as String));
      if (!verifier.verify(payload, sig)) {
        throw DownloadException(DownloadFailure.badSignature);
      }
      final body = jsonDecode(env['payload'] as String) as Map<String, dynamic>;
      final list = (body['entries'] as List).cast<Map<String, dynamic>>();
      return Manifest(list.map(ManifestEntry.fromJson).toList());
    } on DownloadException {
      rethrow;
    } on Object {
      throw DownloadException(DownloadFailure.badManifest, 'unparseable');
    }
  }
}
