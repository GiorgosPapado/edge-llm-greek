import 'dart:io' show Platform;

import 'package:material_ui/material_ui.dart';
import 'package:path_provider/path_provider.dart';

import 'app/app_controller.dart';
import 'app/demo.dart';
import 'app/real_composition.dart';
import 'ui/app_root.dart';

/// Composition root. On Android: [realServices] (real runtime, probes, Ed25519 verifier, HTTP, embedder, index; the
/// banner names only what is still placeholder or unverified). Everywhere else (desktop runs, tests): [demoServices],
/// every dependency a fake and the DEMO banner saying so.
Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  final dir = await getApplicationSupportDirectory();
  final services = Platform.isAndroid ? await realServices(dir) : demoServices(dir);
  runApp(AppRoot(controller: AppController(services)));
}
