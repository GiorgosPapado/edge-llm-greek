import 'dart:io';

import 'atomic_file.dart';
import 'download_manager.dart';
import 'interfaces.dart';
import 'manifest.dart';

/// Offline index bundles, versioned under `root/bundles/<version>/`.
///
/// `current.json` holds `{current, previous}`. A new bundle is downloaded
/// and verified in a staging directory, renamed into `bundles/<version>`,
/// and only then does the pointer flip (atomic rename). The previous bundle
/// is kept for [rollback]; older ones are pruned. Versions are integers
/// compared numerically so a server cannot push a downgrade.
class IndexSync {
  IndexSync(this.root);
  final Directory root;

  File get _pointer => File('${root.path}/current.json');
  Directory bundleDir(String v) => Directory('${root.path}/bundles/$v');

  Future<String?> currentVersion() async => (await readJson(_pointer))?['current'] as String?;
  Future<String?> previousVersion() async => (await readJson(_pointer))?['previous'] as String?;

  Future<Directory?> currentBundle() async {
    final v = await currentVersion();
    return v == null ? null : bundleDir(v);
  }

  /// Returns true when a new bundle was installed.
  Future<bool> sync(DownloadManager manager, ManifestEntry entry) =>
      _install(entry.version, (staging) async {
        await manager.download(entry, staging);
      });

  /// Installs a bundle that is already on the device (for example bundled with the app) through the same staging,
  /// rename and pointer flip as [sync]. [populate] writes the bundle files into the staging directory it is given.
  /// Throws [DownloadException] `notNewer` when [version] is not newer than the current one.
  Future<bool> installLocal(String version, Future<void> Function(Directory staging) populate) =>
      _install(version, populate);

  Future<bool> _install(String version, Future<void> Function(Directory staging) populate) async {
    final newV = int.tryParse(version);
    if (newV == null) throw DownloadException(DownloadFailure.unsafeName, 'index version');
    final cur = await currentVersion();
    if (cur != null && newV <= (int.tryParse(cur) ?? -1)) {
      throw DownloadException(DownloadFailure.notNewer, '$version <= $cur');
    }
    final staging = Directory('${root.path}/staging_$version');
    await deleteIfExists(staging);
    try {
      await staging.create(recursive: true);
      await populate(staging);
    } on Object {
      await deleteIfExists(staging);
      rethrow;
    }
    final dest = bundleDir(version);
    await dest.parent.create(recursive: true);
    await deleteIfExists(dest);
    await staging.rename(dest.path);
    final prev = await previousVersion();
    await writeJsonAtomic(_pointer, {'current': version, 'previous': cur});
    if (prev != null && prev != cur && prev != version) {
      await deleteIfExists(bundleDir(prev));
    }
    return true;
  }

  /// Flips back to the previous bundle. Returns false if there is none.
  Future<bool> rollback() async {
    final j = await readJson(_pointer);
    final prev = j?['previous'] as String?;
    if (prev == null || !await bundleDir(prev).exists()) return false;
    final bad = j?['current'] as String?;
    await writeJsonAtomic(_pointer, {'current': prev, 'previous': null});
    if (bad != null) await deleteIfExists(bundleDir(bad));
    return true;
  }
}
