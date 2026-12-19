import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:crypto/crypto.dart';
import 'package:edge_llm_app/download/download_manager.dart';
import 'package:edge_llm_app/download/index_sync.dart';
import 'package:edge_llm_app/download/interfaces.dart';
import 'package:edge_llm_app/download/manifest.dart';
import 'package:edge_llm_app/download/model_slots.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;

class FakeNet implements ConnectivityProbe {
  FakeNet(this.type);
  NetworkType type;
  @override
  Future<NetworkType> current() async => type;
}

class FakeSpace implements FreeSpaceProvider {
  FakeSpace(this.free);
  int free;
  @override
  Future<int> freeBytes(Directory dir) async => free;
}

/// Serves [data]. `cutAfter` truncates the first response (simulated drop);
/// honours Range with 206.
class FakeServer {
  FakeServer(this.data, {this.cutAfter, this.failFirst = 0});
  final List<int> data;
  int? cutAfter;
  int failFirst;
  final List<String?> ranges = [];

  Future<http.StreamedResponse> handle(http.BaseRequest r) async {
    ranges.add(r.headers['Range']);
    if (failFirst > 0) {
      failFirst--;
      return http.StreamedResponse(const Stream.empty(), 503);
    }
    var start = 0;
    var status = 200;
    final range = r.headers['Range'];
    if (range != null) {
      start = int.parse(RegExp(r'bytes=(\d+)-').firstMatch(range)!.group(1)!);
      status = 206;
    }
    var body = data.sublist(start);
    if (cutAfter != null) {
      body = body.sublist(0, cutAfter!);
      cutAfter = null;
    }
    return http.StreamedResponse(Stream.value(body), status);
  }
}

ManifestEntry entryFor(List<int> data, {String name = 'model.bin', String version = '1'}) => ManifestEntry(
      name: name,
      url: 'https://cdn.example.org/m.bin?token=SECRET123',
      sha256: sha256.convert(data).toString(),
      size: data.length,
      version: version,
    );

class _Client extends http.BaseClient {
  _Client(this.fn);
  final Future<http.StreamedResponse> Function(http.BaseRequest) fn;
  @override
  Future<http.StreamedResponse> send(http.BaseRequest request) => fn(request);
}

void main() {
  late Directory tmp;
  final data = List<int>.generate(1000, (i) => (i * 7) % 251);
  Future<void> noSleep(Duration d) async {}

  setUp(() => tmp = Directory.systemTemp.createTempSync('dl_test'));
  tearDown(() => tmp.deleteSync(recursive: true));

  DownloadManager mgr(FakeServer s,
      {NetworkType net = NetworkType.wifi, int free = 1 << 30, bool wifiOnly = true, List<String>? logs, int attempts = 4}) {
    return DownloadManager(
      client: _Client(s.handle),
      connectivity: FakeNet(net),
      freeSpace: FakeSpace(free),
      wifiOnly: wifiOnly,
      maxAttempts: attempts,
      sleep: noSleep,
      log: logs?.add,
    );
  }

  test('truncated download is resumed with a Range header and verifies', () async {
    final s = FakeServer(data, cutAfter: 400);
    final f = await mgr(s).download(entryFor(data), Directory('${tmp.path}/d'));
    expect(await f.readAsBytes(), data);
    expect(s.ranges, [null, 'bytes=400-']);
    expect(File('${f.path}.part').existsSync(), isFalse);
  });

  test('bad hash is rejected and nothing is left in place', () async {
    final bad = entryFor(data.reversed.toList());
    final dir = Directory('${tmp.path}/d');
    await expectLater(
      mgr(FakeServer(data)).download(bad, dir),
      throwsA(isA<DownloadException>().having((e) => e.failure, 'failure', DownloadFailure.hashMismatch)),
    );
    expect(dir.listSync(), isEmpty);
  });

  test('low space is refused before any request', () async {
    final s = FakeServer(data);
    await expectLater(
      mgr(s, free: 1999).download(entryFor(data), Directory('${tmp.path}/d')),
      throwsA(isA<DownloadException>().having((e) => e.failure, 'failure', DownloadFailure.lowSpace)),
    );
    expect(s.ranges, isEmpty);
    // exactly 2x is enough
    await mgr(s, free: 2000).download(entryFor(data), Directory('${tmp.path}/d'));
  });

  test('Wi-Fi only by default; mobile allowed when opted out', () async {
    final s = FakeServer(data);
    await expectLater(
      mgr(s, net: NetworkType.mobile).download(entryFor(data), Directory('${tmp.path}/d')),
      throwsA(isA<DownloadException>().having((e) => e.failure, 'failure', DownloadFailure.wifiRequired)),
    );
    await mgr(s, net: NetworkType.mobile, wifiOnly: false).download(entryFor(data), Directory('${tmp.path}/d'));
  });

  test('transient 503 retries with backoff, then gives up when bounded', () async {
    final ok = FakeServer(data, failFirst: 2);
    await mgr(ok).download(entryFor(data), Directory('${tmp.path}/a'));
    final bad = FakeServer(data, failFirst: 99);
    await expectLater(
      mgr(bad, attempts: 3).download(entryFor(data), Directory('${tmp.path}/b')),
      throwsA(isA<DownloadException>().having((e) => e.failure, 'failure', DownloadFailure.retriesExhausted)),
    );
    expect(bad.ranges.length, 3);
  });

  test('a hung request times out and logs never carry the token', () async {
    final logs = <String>[];
    final m = DownloadManager(
      client: _Client((r) => Completer<http.StreamedResponse>().future),
      connectivity: FakeNet(NetworkType.wifi),
      freeSpace: FakeSpace(1 << 30),
      timeout: const Duration(milliseconds: 20),
      maxAttempts: 2,
      sleep: noSleep,
      log: logs.add,
    );
    await expectLater(
      m.download(entryFor(data), Directory('${tmp.path}/d')),
      throwsA(isA<DownloadException>()),
    );
    expect(logs, isNotEmpty);
    expect(logs.join(), isNot(contains('SECRET123')));
    expect(logs.join(), contains('cdn.example.org'));
  });

  test('redactUrl drops query, userinfo and fragment', () {
    expect(redactUrl('https://u:p@h.org:8443/a/b?token=x#f'), 'https://h.org:8443/a/b');
    expect(redactUrl('not a url'), '<invalid-url>');
  });

  group('A/B slots', () {
    test('passing self-test activates; failing one rolls back to old model', () async {
      final slots = ModelSlots(Directory('${tmp.path}/models'));
      final v1 = entryFor(data, version: '1');
      expect(await slots.install(mgr(FakeServer(data)), v1, (_) async => true), InstallResult.activated);
      expect(await slots.activeSlot(), 'A');

      final data2 = List<int>.generate(500, (i) => i % 200);
      final v2 = entryFor(data2, version: '2');
      expect(await slots.install(mgr(FakeServer(data2)), v2, (_) async => false), InstallResult.rolledBack);
      expect(await slots.activeSlot(), 'A');
      expect(await (await slots.activeFile())!.readAsBytes(), data);
      expect(slots.slotDir('B').existsSync(), isFalse);

      // a self-test that throws is also a rollback
      expect(
        await slots.install(mgr(FakeServer(data2)), v2, (_) async => throw StateError('load failed')),
        InstallResult.rolledBack,
      );
      expect(await slots.activeSlot(), 'A');

      expect(await slots.install(mgr(FakeServer(data2)), v2, (_) async => true), InstallResult.activated);
      expect(await slots.activeSlot(), 'B');
      expect(await (await slots.activeFile())!.readAsBytes(), data2);
    });

    test('failed download leaves the active slot untouched', () async {
      final slots = ModelSlots(Directory('${tmp.path}/models'));
      await slots.install(mgr(FakeServer(data)), entryFor(data), (_) async => true);
      final other = List<int>.generate(300, (i) => i % 100);
      await expectLater(
        slots.install(mgr(FakeServer(data)), entryFor(other, version: '2'), (_) async => true),
        throwsA(isA<DownloadException>()),
      );
      expect(await slots.activeSlot(), 'A');
    });
  });

  group('index sync', () {
    test('swaps atomically, keeps previous, prunes older, rolls back', () async {
      final sync = IndexSync(Directory('${tmp.path}/idx'));
      final bundles = {
        '1': List<int>.generate(100, (i) => i),
        '2': List<int>.generate(110, (i) => i + 1),
        '3': List<int>.generate(120, (i) => i + 2),
      };
      for (final v in ['1', '2', '3']) {
        await sync.sync(mgr(FakeServer(bundles[v]!)), entryFor(bundles[v]!, name: 'index.bin', version: v));
      }
      expect(await sync.currentVersion(), '3');
      expect(await sync.previousVersion(), '2');
      expect(sync.bundleDir('1').existsSync(), isFalse);
      expect(sync.bundleDir('2').existsSync(), isTrue);

      expect(await sync.rollback(), isTrue);
      expect(await sync.currentVersion(), '2');
      expect(sync.bundleDir('3').existsSync(), isFalse);
      expect(await sync.rollback(), isFalse);
    });

    test('rejects downgrade and a bad bundle keeps the current one', () async {
      final sync = IndexSync(Directory('${tmp.path}/idx'));
      final b2 = List<int>.generate(100, (i) => i);
      await sync.sync(mgr(FakeServer(b2)), entryFor(b2, name: 'index.bin', version: '2'));
      await expectLater(
        sync.sync(mgr(FakeServer(b2)), entryFor(b2, name: 'index.bin', version: '1')),
        throwsA(isA<DownloadException>().having((e) => e.failure, 'failure', DownloadFailure.notNewer)),
      );
      final b3 = List<int>.generate(100, (i) => i + 5);
      await expectLater(
        sync.sync(mgr(FakeServer(b2)), entryFor(b3, name: 'index.bin', version: '3')),
        throwsA(isA<DownloadException>()),
      );
      expect(await sync.currentVersion(), '2');
      expect(Directory('${tmp.path}/idx/staging_3').existsSync(), isFalse);
    });
  });

  group('signed manifest', () {
    String envelope(String payload, {Uint8List? sig}) => jsonEncode({
          'payload': payload,
          'signature': base64.encode(sig ?? FakeVerifier.signatureFor(Uint8List.fromList(utf8.encode(payload)))),
        });
    final payload = jsonEncode({
      'entries': [
        {'name': 'model.bin', 'url': 'https://x.org/m', 'sha256': 'a' * 64, 'size': 10, 'version': '1'},
      ],
    });

    test('valid signature parses', () {
      final m = Manifest.parseSigned(envelope(payload), FakeVerifier());
      expect(m.entry('model.bin').size, 10);
    });

    test('bad signature, tampered payload and path traversal are rejected', () {
      expect(
        () => Manifest.parseSigned(envelope(payload), FakeVerifier(accept: false)),
        throwsA(isA<DownloadException>().having((e) => e.failure, 'f', DownloadFailure.badSignature)),
      );
      final tampered = jsonEncode({'payload': '$payload ', 'signature': jsonDecode(envelope(payload))['signature']});
      expect(
        () => Manifest.parseSigned(tampered, FakeVerifier()),
        throwsA(isA<DownloadException>().having((e) => e.failure, 'f', DownloadFailure.badSignature)),
      );
      final evil = payload.replaceAll('model.bin', '../evil');
      expect(
        () => Manifest.parseSigned(envelope(evil), FakeVerifier()),
        throwsA(isA<DownloadException>().having((e) => e.failure, 'f', DownloadFailure.unsafeName)),
      );
      expect(
        () => Manifest.parseSigned('not json', FakeVerifier()),
        throwsA(isA<DownloadException>().having((e) => e.failure, 'f', DownloadFailure.badManifest)),
      );
    });
  });
}
