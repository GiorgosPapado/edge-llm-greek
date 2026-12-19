import 'package:material_ui/material_ui.dart';

import '../app/strings.dart';
import 'app_scope.dart';
import 'disclaimer.dart';

/// Privacy first: offline by default, telemetry opt-in and OFF, disclaimer.
class OnboardingScreen extends StatelessWidget {
  const OnboardingScreen({super.key});

  @override
  Widget build(BuildContext context) {
    final app = AppScope.of(context);
    return ListenableBuilder(
      listenable: app,
      builder: (context, _) {
        final s = app.s;
        return Scaffold(
          appBar: AppBar(
            title: Text(s.t('app.title')),
            actions: [
              SegmentedButton<String>(
                key: const Key('lang-toggle'),
                showSelectedIcon: false,
                segments: const [
                  ButtonSegment(value: 'el', label: Text('EL')),
                  ButtonSegment(value: 'en', label: Text('EN')),
                ],
                selected: {app.lang.name},
                onSelectionChanged: (v) => app.setLang(v.first == 'el' ? AppLang.el : AppLang.en),
              ),
              const SizedBox(width: 8),
            ],
          ),
          body: SafeArea(
            child: ListView(
              padding: const EdgeInsets.all(16),
              children: [
                Text(s.t('onb.title'), style: Theme.of(context).textTheme.headlineSmall),
                const SizedBox(height: 16),
                _Point(icon: Icons.airplanemode_active, text: s.t('onb.offline')),
                _Point(icon: Icons.privacy_tip_outlined, text: s.t('onb.telemetry')),
                _Point(icon: Icons.wifi, text: s.t('onb.network')),
                const SizedBox(height: 8),
                const DisclaimerCard(),
                const SizedBox(height: 24),
                FilledButton(
                  key: const Key('onb-accept'),
                  onPressed: app.acceptOnboarding,
                  child: Text(s.t('onb.accept')),
                ),
              ],
            ),
          ),
        );
      },
    );
  }
}

class _Point extends StatelessWidget {
  const _Point({required this.icon, required this.text});
  final IconData icon;
  final String text;

  @override
  Widget build(BuildContext context) => Padding(
        padding: const EdgeInsets.symmetric(vertical: 8),
        child: Row(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [Icon(icon), const SizedBox(width: 12), Expanded(child: Text(text))],
        ),
      );
}
