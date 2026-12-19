import 'package:material_ui/material_ui.dart';

import '../app/app_controller.dart';
import 'app_scope.dart';
import 'chat_screen.dart';
import 'demo_banner.dart';
import 'onboarding_screen.dart';
import 'setup_screens.dart';

ThemeData _theme(Brightness b) => ThemeData(
      useMaterial3: true,
      brightness: b,
      colorSchemeSeed: const Color(0xFF2E7D32),
    );

/// Root widget: theme, language, the persistent demo banner, and the screen
/// for the controller's current phase.
class AppRoot extends StatefulWidget {
  const AppRoot({super.key, required this.controller});
  final AppController controller;

  @override
  State<AppRoot> createState() => _AppRootState();
}

class _AppRootState extends State<AppRoot> {
  @override
  void initState() {
    super.initState();
    // A controller already advanced by the caller (tests, restore) is kept.
    if (widget.controller.phase == AppPhase.loading) widget.controller.start();
  }

  @override
  Widget build(BuildContext context) {
    final app = widget.controller;
    return AppScope(
      app: app,
      child: ListenableBuilder(
        listenable: app,
        builder: (context, _) => MaterialApp(
          title: app.s.t('app.title'),
          debugShowCheckedModeBanner: false,
          theme: _theme(Brightness.light),
          darkTheme: _theme(Brightness.dark),
          themeMode: switch (app.theme) {
            AppTheme.system => ThemeMode.system,
            AppTheme.light => ThemeMode.light,
            AppTheme.dark => ThemeMode.dark,
          },
          locale: Locale(app.lang.name),
          builder: (context, child) => Column(
            children: [
              const DemoBanner(),
              Expanded(child: MediaQuery.removePadding(context: context, removeTop: app.services.isDemo, child: child!)),
            ],
          ),
          home: const _PhaseRouter(),
        ),
      ),
    );
  }
}

class _PhaseRouter extends StatelessWidget {
  const _PhaseRouter();

  @override
  Widget build(BuildContext context) {
    final app = AppScope.of(context);
    return ListenableBuilder(
      listenable: app,
      builder: (context, _) => switch (app.phase) {
        AppPhase.loading => const Scaffold(body: Center(child: CircularProgressIndicator())),
        AppPhase.onboarding => const OnboardingScreen(),
        AppPhase.probing => const ProbeScreen(),
        AppPhase.recommendation => const RecommendationScreen(),
        AppPhase.downloading || AppPhase.paused || AppPhase.selfTest => const DownloadScreen(),
        AppPhase.failed => const FailureScreen(),
        AppPhase.ready => const ChatScreen(),
      },
    );
  }
}
