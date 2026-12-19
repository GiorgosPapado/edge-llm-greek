import 'dart:async';
import 'dart:io';

import 'package:crypto/crypto.dart';
import 'package:http/http.dart' as http;

import 'atomic_file.dart';
import 'interfaces.dart';
import 'manifest.dart';

typedef Sleeper = Future<void> Function(Duration d);
typedef LogSink = void Function(String line);

/// Resumable, verified file download.
///
/// Order: Wi-Fi gate, free-space gate (>= 2x size), ranged streaming into a
/// `.part` file with bounded retries and exponential backoff, SHA-256 check,
/// atomic rename into place. Every request has a timeout. Log lines never
/// contain query strings or credentials ([redactUrl]).
class DownloadManager {
  DownloadManager({
    required this.client,
    required this.connectivity,
    required this.freeSpace,
    this.wifiOnly = true,
    this.timeout = const Duration(seconds: 30),
    this.maxAttempts = 4,
    this.baseBackoff = const Duration(seconds: 1),
    Sleeper? sleep,
    LogSink? log,
  })  : _sleep = sleep ?? ((d) => Future<void>.delayed(d)),
        _log = log ?? ((_) {});

  final http.Client client;
  final ConnectivityProbe connectivity;
  final FreeSpaceProvider freeSpace;
  final bool wifiOnly;
  final Duration timeout;
  final int maxAttempts;
  final Duration baseBackoff;
  final Sleeper _sleep;
  final LogSink _log;

  /// Downloads [entry] into [destDir]/[entry.name]; returns the final file.
  Future<File> download(ManifestEntry entry, Directory destDir) async {
    if (wifiOnly && await connectivity.current() != NetworkType.wifi) {
      throw DownloadException(DownloadFailure.wifiRequired);
    }
    await destDir.create(recursive: true);
    final free = await freeSpace.freeBytes(destDir);
    if (free < 2 * entry.size) {
      throw DownloadException(DownloadFailure.lowSpace, 'need ${2 * entry.size}, free $free');
    }
    final part = File('${destDir.path}/${entry.name}.part');
    final target = File('${destDir.path}/${entry.name}');
    final shown = redactUrl(entry.url);

    for (var attempt = 0; attempt < maxAttempts; attempt++) {
      if (attempt > 0) {
        await _sleep(baseBackoff * (1 << (attempt - 1)));
      }
      final done = await _fetchOnce(entry, part, shown);
      if (done) break;
      if (attempt == maxAttempts - 1) {
        throw DownloadException(DownloadFailure.retriesExhausted, shown);
      }
    }
    final digest = (await sha256.bind(part.openRead()).first).toString();
    if (digest != entry.sha256) {
      await deleteIfExists(part);
      throw DownloadException(DownloadFailure.hashMismatch, entry.name);
    }
    await deleteIfExists(target);
    await part.rename(target.path);
    return target;
  }

  /// One ranged request. Returns true when the part file holds [entry.size]
  /// bytes; false on a retryable shortfall or transient error.
  Future<bool> _fetchOnce(ManifestEntry entry, File part, String shown) async {
    var offset = await part.exists() ? await part.length() : 0;
    if (offset > entry.size) {
      await part.delete();
      offset = 0;
    }
    if (offset == entry.size) return true;
    final req = http.Request('GET', Uri.parse(entry.url));
    if (offset > 0) req.headers['Range'] = 'bytes=$offset-';
    try {
      final resp = await client.send(req).timeout(timeout);
      if (resp.statusCode == 416) {
        await deleteIfExists(part); // our offset is not valid for the server
        return false;
      }
      final resumed = resp.statusCode == 206;
      if (!resumed && resp.statusCode != 200) {
        _log('http ${resp.statusCode} for $shown');
        return false;
      }
      // 200 to a ranged request means the server ignored Range: restart.
      final sink = part.openWrite(mode: resumed ? FileMode.append : FileMode.write);
      try {
        await sink.addStream(resp.stream.timeout(timeout));
      } finally {
        await sink.close();
      }
      return await part.length() == entry.size;
    } on TimeoutException {
      _log('timeout for $shown');
      return false;
    } on SocketException {
      _log('socket error for $shown');
      return false;
    } on http.ClientException {
      // Message may embed the full URL; log only the redacted one.
      _log('client error for $shown');
      return false;
    }
  }
}
