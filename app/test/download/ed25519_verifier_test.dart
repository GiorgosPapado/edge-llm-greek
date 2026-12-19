// Real Ed25519 signatures (pinenacl signs in the test with throw-away seeds; nothing here is the dev key).
// Greek, English and Greeklish payloads. Run: flutter test test/download/ed25519_verifier_test.dart
import 'dart:convert';
import 'dart:io';

import 'package:edge_llm_app/download/ed25519_verifier.dart';
import 'package:edge_llm_app/download/interfaces.dart';
import 'package:edge_llm_app/download/manifest.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:pinenacl/ed25519.dart';

SigningKey _key(int fill) => SigningKey(seed: Uint8List.fromList(List.filled(32, fill)));

Uint8List _sign(SigningKey k, String text) => Uint8List.fromList(k.sign(Uint8List.fromList(utf8.encode(text))).signature.asTypedList);

String _envelope(SigningKey k, String payload) => jsonEncode({'payload': payload, 'signature': base64.encode(_sign(k, payload))});

final _entry = '{"name":"m.gguf","url":"https://x.invalid/m","sha256":"${'a' * 64}","size":5,"version":"1"}';
final _payloads = {
  'greek': '{"entries":[$_entry],"note":"Ελιά και δάκος"}',
  'english': '{"entries":[$_entry],"note":"olive fly"}',
  'greeklish': '{"entries":[$_entry],"note":"psekasmos elias"}',
};

void main() {
  final good = _key(7);
  final verifier = Ed25519Verifier(Uint8List.fromList(good.verifyKey.asTypedList));

  for (final e in _payloads.entries) {
    group(e.key, () {
      final payload = Uint8List.fromList(utf8.encode(e.value));
      test('a real signature verifies', () => expect(verifier.verify(payload, _sign(good, e.value)), isTrue));
      test('a tampered payload is rejected', () {
        final sig = _sign(good, e.value);
        final bad = Uint8List.fromList(payload)..[payload.length ~/ 2] ^= 1;
        expect(verifier.verify(bad, sig), isFalse);
      });
      test('a signature from another key is rejected', () => expect(verifier.verify(payload, _sign(_key(9), e.value)), isFalse));
      test('parseSigned accepts the good envelope and rejects the wrong key', () {
        expect(Manifest.parseSigned(_envelope(good, e.value), verifier).entries.single.name, 'm.gguf');
        expect(
          () => Manifest.parseSigned(_envelope(_key(9), e.value), verifier),
          throwsA(isA<DownloadException>().having((x) => x.failure, 'failure', DownloadFailure.badSignature)),
        );
      });
    });
  }

  test('malformed signatures are false, not exceptions', () {
    final p = Uint8List.fromList(utf8.encode('x'));
    expect(verifier.verify(p, Uint8List(0)), isFalse);
    expect(verifier.verify(p, Uint8List(63)), isFalse);
    expect(verifier.verify(p, Uint8List(64)), isFalse);
    expect(verifier.verify(p, Uint8List(65)), isFalse);
  });

  test('a flipped signature bit is rejected', () {
    final sig = _sign(good, 'abc')..[10] ^= 0x10;
    expect(verifier.verify(Uint8List.fromList(utf8.encode('abc')), sig), isFalse);
  });

  test('bad hex keys are refused', () {
    expect(() => Ed25519Verifier.fromHex('zz'), throwsArgumentError);
    expect(() => Ed25519Verifier.fromHex('ab' * 31), throwsArgumentError);
  });

  test('the pinned DEV key is a valid key and rejects a signature from a different key', () {
    final dev = Ed25519Verifier.dev();
    expect(dev.verify(Uint8List.fromList(utf8.encode('x')), _sign(good, 'x')), isFalse);
  });

  test('the bundled manifest asset (signed by tools/sign_manifest.py) verifies under the pinned DEV key', () {
    final f = File('assets/manifest.json');
    expect(f.existsSync(), isTrue, reason: 'run tools/build_app_assets.py');
    final m = Manifest.parseSigned(f.readAsStringSync(), Ed25519Verifier.dev());
    expect(m.entries, isNotEmpty);
    // The same file with one payload character changed must fail.
    final env = jsonDecode(f.readAsStringSync()) as Map<String, dynamic>;
    env['payload'] = (env['payload'] as String).replaceFirst('"size":', '"size": ');
    expect(
      () => Manifest.parseSigned(jsonEncode(env), Ed25519Verifier.dev()),
      throwsA(isA<DownloadException>().having((x) => x.failure, 'failure', DownloadFailure.badSignature)),
    );
  });
}
