import 'dart:io';

import 'atomic_file.dart';
import 'download_manager.dart';
import 'manifest.dart';

/// Self-test run against a freshly installed file; true means usable.
/// Typically loads the model and answers a fixed prompt.
typedef SelfTest = Future<bool> Function(File installed);

enum InstallResult { activated, rolledBack }

/// A/B model slots. The active slot is never touched while a new model is
/// installed into the other one; the pointer flips atomically only after the
/// self-test passes. On failure the inactive slot is wiped and the previous
/// model stays active.
class ModelSlots {
  ModelSlots(this.root);
  final Directory root;

  File get _pointer => File('${root.path}/active.json');
  Directory slotDir(String slot) => Directory('${root.path}/slot_$slot');

  Future<String?> activeSlot() async => (await readJson(_pointer))?['active'] as String?;

  Future<String> inactiveSlot() async => await activeSlot() == 'A' ? 'B' : 'A';

  /// The raw active pointer (`active`, `file`, `version`), or null. Used to undo a flip.
  Future<Map<String, dynamic>?> readPointer() => readJson(_pointer);

  /// Writes a pointer previously returned by [readPointer] (rollback after a flip whose model then failed to load).
  Future<void> restorePointer(Map<String, dynamic> pointer) => writeJsonAtomic(_pointer, pointer);

  /// Removes a slot's directory (the old model, once the new one is confirmed working).
  Future<void> deleteSlot(String slot) => deleteIfExists(slotDir(slot));

  /// Catalog id of the installed model, written into the same atomic pointer as the slot flip (so the two can never
  /// disagree after a kill). Null for a pointer written before this field existed.
  Future<String?> activeModelId() async => (await readJson(_pointer))?['model'] as String?;

  /// The previous model recorded by [install] (`active`, `file`, `model`, `version`), or null when there is none or
  /// its file is gone. It exists only between a flip and the confirmation that the new model works.
  Future<Map<String, dynamic>?> previousPointer() async {
    final prev = (await readJson(_pointer))?['previous'];
    if (prev is! Map) return null;
    final p = Map<String, dynamic>.from(prev);
    final slot = p['active'];
    final file = p['file'];
    if (slot is! String || file is! String) return null;
    return await File('${slotDir(slot).path}/$file').exists() ? p : null;
  }

  /// Drops the `previous` entry from the pointer (the new model is confirmed).
  Future<void> clearPrevious() async {
    final j = await readJson(_pointer);
    if (j == null || !j.containsKey('previous')) return;
    await writeJsonAtomic(_pointer, Map<String, dynamic>.from(j)..remove('previous'));
  }

  /// Deletes every `slot_*` directory the pointer does not name as active. Run at startup after the active model
  /// loaded: a kill between the flip and the old slot's deletion leaves exactly such a slot. With no pointer nothing
  /// is deleted (a first install may be writing into a slot). Returns the deleted slot names.
  Future<List<String>> sweepOrphans() async {
    final active = await activeSlot();
    if (active == null || !await root.exists()) return const [];
    final removed = <String>[];
    await for (final e in root.list()) {
      if (e is! Directory) continue;
      final name = e.uri.pathSegments.where((s) => s.isNotEmpty).last;
      if (!name.startsWith('slot_') || name == 'slot_$active') continue;
      await deleteIfExists(e);
      removed.add(name.substring(5));
    }
    return removed;
  }

  /// The active model file, or null when nothing is installed yet.
  Future<File?> activeFile() async {
    final j = await readJson(_pointer);
    if (j == null) return null;
    final f = File('${slotDir(j['active'] as String).path}/${j['file']}');
    return await f.exists() ? f : null;
  }

  Future<InstallResult> install(
    DownloadManager manager,
    ManifestEntry entry,
    SelfTest selfTest, {
    String? modelId,
  }) async {
    final slot = await inactiveSlot();
    final dir = slotDir(slot);
    await deleteIfExists(dir);
    File installed;
    try {
      installed = await manager.download(entry, dir);
    } on Object {
      await deleteIfExists(dir);
      rethrow;
    }
    var ok = false;
    try {
      ok = await selfTest(installed);
    } on Object {
      ok = false; // a crashing self-test is a failed self-test
    }
    if (!ok) {
      await deleteIfExists(dir);
      return InstallResult.rolledBack;
    }
    // One atomic write carries the slot, the model id and the previous model (for a fallback if this one cannot load).
    final prev = await readJson(_pointer);
    await writeJsonAtomic(_pointer, {
      'active': slot,
      'file': entry.name,
      'version': entry.version,
      'model': ?modelId,
      if (prev != null) 'previous': {for (final k in ['active', 'file', 'version', 'model']) k: ?prev[k]},
    });
    return InstallResult.activated;
  }
}
