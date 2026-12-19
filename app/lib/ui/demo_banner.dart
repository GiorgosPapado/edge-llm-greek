import 'package:material_ui/material_ui.dart';

import '../app/app_controller.dart';
import 'app_scope.dart';

/// Persistent, unmistakable banner shown on EVERY screen while any fake
/// component is active. Uses icon + text + colour (never colour alone).
class DemoBanner extends StatelessWidget {
  const DemoBanner({super.key});

  @override
  Widget build(BuildContext context) {
    final app = AppScope.of(context);
    if (!app.services.isDemo) return const SizedBox.shrink();
    // The banner is a const child of the MaterialApp builder: listen itself so
    // a language change re-renders it.
    return ListenableBuilder(listenable: app, builder: (context, _) => _banner(context, app));
  }

  Widget _banner(BuildContext context, AppController app) {
    final s = app.s;
    final cs = Theme.of(context).colorScheme;
    final fakes = s.t(app.services.bannerKey == 'demo.banner' ? 'demo.fakes' : 'demo.unmeasured', {'list': app.services.fakes.join(', ')});
    return Semantics(
      container: true,
      liveRegion: false,
      label: '${s.t(app.services.bannerKey)}. $fakes',
      child: ExcludeSemantics(
        child: Material(
          color: cs.error,
          child: SafeArea(
            bottom: false,
            child: Padding(
              padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
              child: Row(
                children: [
                  Icon(Icons.warning_amber_rounded, color: cs.onError),
                  const SizedBox(width: 8),
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        Text(
                          s.t(app.services.bannerKey),
                          key: const Key('demo-banner-text'),
                          style: TextStyle(color: cs.onError, fontWeight: FontWeight.w800),
                        ),
                        Text(fakes, style: TextStyle(color: cs.onError, fontSize: 11)),
                      ],
                    ),
                  ),
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }
}
