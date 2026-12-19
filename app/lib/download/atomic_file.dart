import 'dart:convert';
import 'dart:io';

/// Writes [json] to [target] via a temp file in the same directory and an
/// atomic rename, so readers see the old or the new content, never a mix.
Future<void> writeJsonAtomic(File target, Map<String, dynamic> json) async {
  await target.parent.create(recursive: true);
  final tmp = File('${target.path}.tmp');
  await tmp.writeAsString(jsonEncode(json), flush: true);
  await tmp.rename(target.path);
}

Future<Map<String, dynamic>?> readJson(File f) async {
  if (!await f.exists()) return null;
  try {
    return jsonDecode(await f.readAsString()) as Map<String, dynamic>;
  } on FormatException {
    return null;
  }
}

Future<void> deleteIfExists(FileSystemEntity e) async {
  if (await e.exists()) await e.delete(recursive: true);
}
