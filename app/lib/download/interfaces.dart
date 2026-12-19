import 'dart:io';
import 'dart:typed_data';

/// Kind of network the device is on right now.
enum NetworkType { wifi, mobile, none }

/// Injected connectivity probe (a real one wraps a platform plugin).
abstract class ConnectivityProbe {
  Future<NetworkType> current();
}

/// Injected free-space query for the volume holding [dir].
abstract class FreeSpaceProvider {
  Future<int> freeBytes(Directory dir);
}

/// Injected manifest signature verifier.
///
/// TODO(security): the production implementation must be Ed25519 with a
/// public key pinned in the app. This repo deliberately ships no crypto of
/// its own: only the interface and a test fake ([FakeVerifier]).
abstract class Verifier {
  bool verify(Uint8List payload, Uint8List signature);
}

/// Test double: accepts a signature equal to the ASCII bytes `signed:` +
/// payload length. NOT cryptography; never use outside tests.
class FakeVerifier implements Verifier {
  FakeVerifier({this.accept = true});
  final bool accept;

  static Uint8List signatureFor(Uint8List payload) =>
      Uint8List.fromList('signed:${payload.length}'.codeUnits);

  @override
  bool verify(Uint8List payload, Uint8List signature) {
    if (!accept) return false;
    final expected = signatureFor(payload);
    if (expected.length != signature.length) return false;
    for (var i = 0; i < expected.length; i++) {
      if (expected[i] != signature[i]) return false;
    }
    return true;
  }
}

/// Reasons a download or install is refused or fails.
enum DownloadFailure {
  wifiRequired,
  lowSpace,
  hashMismatch,
  retriesExhausted,
  badManifest,
  badSignature,
  unsafeName,
  notNewer,
}

class DownloadException implements Exception {
  DownloadException(this.failure, [this.detail = '']);
  final DownloadFailure failure;

  /// Never contains a URL with a query string or credentials.
  final String detail;

  @override
  String toString() => 'DownloadException(${failure.name}) $detail';
}

/// Strips userinfo, query and fragment so tokens never reach logs.
String redactUrl(String url) {
  final u = Uri.tryParse(url);
  if (u == null || !u.hasScheme) return '<invalid-url>';
  return Uri(scheme: u.scheme, host: u.host, port: u.hasPort ? u.port : null, path: u.path).toString();
}
