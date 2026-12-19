import 'dart:io';

import 'package:http/http.dart' as http;

import '../download/download_manager.dart';
import '../download/interfaces.dart';
import '../download/manifest.dart';

/// Thrown (from the retry sleeper) when the user pauses or cancels.
class DownloadInterrupted implements Exception {
  DownloadInterrupted({required this.cancelled});
  final bool cancelled;
}

/// Wraps an [http.Client] to count bytes (progress) and to cut a running
/// response short on pause/cancel. [DownloadManager] has no progress or pause hook,
/// so this lives in the app layer and leaves lib/download untouched.
class ProgressClient extends http.BaseClient {
  ProgressClient(this._inner, {this.onProgress});

  final http.Client _inner;
  final void Function(int received)? onProgress;

  int _base = 0;
  int _received = 0;
  bool _pause = false;
  bool _cancel = false;

  int get received => _base + _received;

  void reset() {
    _base = 0;
    _received = 0;
    _pause = false;
    _cancel = false;
  }

  bool get interrupted => _pause || _cancel;
  DownloadInterrupted get interruption => DownloadInterrupted(cancelled: _cancel);

  void requestPause() => _pause = true;
  void requestCancel() => _cancel = true;
  void clearInterrupt() {
    _pause = false;
    _cancel = false;
  }

  @override
  Future<http.StreamedResponse> send(http.BaseRequest request) async {
    final range = request.headers['Range'];
    final m = range == null ? null : RegExp(r'bytes=(\d+)-').firstMatch(range);
    _base = m == null ? 0 : int.parse(m.group(1)!);
    _received = 0;
    final resp = await _inner.send(request);
    // On interrupt the stream just ends early. Throwing inside it would make
    // DownloadManager's IOSink fail with "File closed" and hide the cause.
    Stream<List<int>> counted() async* {
      await for (final chunk in resp.stream) {
        if (interrupted) break;
        _received += chunk.length;
        onProgress?.call(received);
        yield chunk;
      }
    }
    return http.StreamedResponse(
      counted(),
      resp.statusCode,
      contentLength: resp.contentLength,
      request: resp.request,
      headers: resp.headers,
      reasonPhrase: resp.reasonPhrase,
    );
  }

  @override
  void close() => _inner.close();
}

/// [DownloadManager] that survives pause: [ModelSlots.install] wipes its slot
/// directory when a download throws, so the partial file is copied to [stash]
/// on interruption and copied back on the next call (the ranged resume then
/// continues from it).
class StashingDownloadManager extends DownloadManager {
  StashingDownloadManager({
    required super.client,
    required super.connectivity,
    required super.freeSpace,
    required this.stash,
    super.wifiOnly,
    super.timeout,
    super.maxAttempts,
    super.baseBackoff,
    super.sleep,
    super.log,
  });

  final Directory stash;

  File _saved(ManifestEntry e) => File('${stash.path}/${e.name}.part');

  Future<void> discardStash() async {
    if (await stash.exists()) await stash.delete(recursive: true);
  }

  @override
  Future<File> download(ManifestEntry entry, Directory destDir) async {
    final saved = _saved(entry);
    if (await saved.exists()) {
      await destDir.create(recursive: true);
      await saved.copy('${destDir.path}/${entry.name}.part');
    }
    try {
      final f = await super.download(entry, destDir);
      await discardStash();
      return f;
    } on DownloadInterrupted {
      final part = File('${destDir.path}/${entry.name}.part');
      if (await part.exists()) {
        await stash.create(recursive: true);
        await part.copy(saved.path);
      }
      rethrow;
    } on DownloadException {
      await discardStash(); // a bad partial must not be resumed forever
      rethrow;
    }
  }
}
