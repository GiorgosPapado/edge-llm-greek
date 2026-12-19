import 'package:material_ui/material_ui.dart';

import '../app/strings.dart';
import 'app_scope.dart';

/// Agronomic-advice disclaimer card (onboarding and settings).
class DisclaimerCard extends StatelessWidget {
  const DisclaimerCard({super.key});

  @override
  Widget build(BuildContext context) {
    final app = AppScope.of(context);
    // const at the call sites: listen here so a language change re-renders.
    return ListenableBuilder(listenable: app, builder: (context, _) => _card(context, app.s));
  }

  Widget _card(BuildContext context, Strings s) {
    return Card(
      key: const Key('disclaimer'),
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Semantics(
          container: true,
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Row(children: [
                const Icon(Icons.info_outline),
                const SizedBox(width: 8),
                Expanded(child: Text(s.t('disclaimer.title'), style: Theme.of(context).textTheme.titleMedium)),
              ]),
              const SizedBox(height: 8),
              Text(s.t('disclaimer.body')),
            ],
          ),
        ),
      ),
    );
  }
}
