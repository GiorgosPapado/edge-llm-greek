
import 'package:pinenacl/ed25519.dart';

import 'interfaces.dart';

/// DEV KEY: public half of the personal-test-build signing key (private half lives outside the repo, in
/// `~/.edge-llm/dev_manifest_ed25519.seed`, see tools/sign_manifest.py). It protects nothing in production: anyone
/// who gets that file can sign a manifest this build accepts. A release build must pin a different, HSM/CI-held key.
const String devManifestPublicKeyHex = '066a7eaca2240148c42b76a9ac1fd918bb347e03c446ed335790b8ac85d2ac2b';

/// Real Ed25519 verification of the manifest payload (pinenacl 0.6.0, pure Dart TweetNaCl port).
/// Any malformed key/signature or failed check returns false; it never throws and never accepts by default.
class Ed25519Verifier implements Verifier {
  Ed25519Verifier(Uint8List publicKey) : _key = VerifyKey(publicKey);

  factory Ed25519Verifier.fromHex(String hex) {
    if (!RegExp(r'^[0-9a-fA-F]{64}$').hasMatch(hex)) {
      throw ArgumentError.value(hex, 'hex', 'expected 64 hex characters (32-byte Ed25519 public key)');
    }
    return Ed25519Verifier(Uint8List.fromList([for (var i = 0; i < 64; i += 2) int.parse(hex.substring(i, i + 2), radix: 16)]));
  }

  /// Verifier pinned to the DEV key constant.
  factory Ed25519Verifier.dev() => Ed25519Verifier.fromHex(devManifestPublicKeyHex);

  final VerifyKey _key;

  @override
  bool verify(Uint8List payload, Uint8List signature) {
    if (signature.length != Signature.signatureLength) return false;
    try {
      return _key.verify(signature: Signature(Uint8List.fromList(signature)), message: payload);
    } on Object {
      return false;
    }
  }
}
