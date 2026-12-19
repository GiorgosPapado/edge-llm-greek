import 'package:material_ui/material_ui.dart';

import '../app/app_controller.dart';
import '../app/strings.dart';

/// Hands the [AppController] to the widget tree (no global state).
class AppScope extends InheritedWidget {
  const AppScope({super.key, required this.app, required super.child});
  final AppController app;

  static AppController of(BuildContext context) {
    final s = context.dependOnInheritedWidgetOfExactType<AppScope>();
    assert(s != null, 'AppScope missing above this widget');
    return s!.app;
  }

  @override
  bool updateShouldNotify(AppScope old) => old.app != app;
}

/// Current string table; rebuilds with the owning ListenableBuilder.
Strings stringsOf(BuildContext context) => AppScope.of(context).s;

String formatBytes(int b) {
  if (b >= 1e9) return '${(b / 1e9).toStringAsFixed(1)} GB';
  if (b >= 1e6) return '${(b / 1e6).toStringAsFixed(1)} MB';
  if (b >= 1e3) return '${(b / 1e3).toStringAsFixed(0)} kB';
  return '$b B';
}
