import 'package:material_ui/material_ui.dart';

import '../licences/licence_notices.dart';
import 'app_scope.dart';

/// Licence notices from the register. Unverified rows are labelled
/// unverified (icon + text), never presented as cleared.
class LicencesScreen extends StatelessWidget {
  const LicencesScreen({super.key});

  @override
  Widget build(BuildContext context) {
    final app = AppScope.of(context);
    final s = app.s;
    return Scaffold(
      appBar: AppBar(title: Text(s.t('licences.title'))),
      body: SafeArea(
        child: FutureBuilder<LicenceNotices>(
          future: app.services.loadLicences(),
          builder: (context, snap) {
            if (snap.hasError) return Center(child: Text(s.t('licences.loadFailed')));
            final n = snap.data;
            if (n == null) return const Center(child: CircularProgressIndicator());
            final cs = Theme.of(context).colorScheme;
            return ListView(
              padding: const EdgeInsets.all(16),
              children: [
                Text(s.t('licences.summary', {'n': n.unverifiedCount, 'total': n.rows.length}),
                    key: const Key('licences-summary')),
                if (n.needsBuiltWithLlama)
                  Padding(
                    padding: const EdgeInsets.only(top: 8),
                    child: Text(s.t('licences.llama'), style: Theme.of(context).textTheme.titleMedium),
                  ),
                const SizedBox(height: 8),
                for (final r in n.rows)
                  Card(
                    key: Key('licence-${r.id}'),
                    child: Padding(
                      padding: const EdgeInsets.all(12),
                      child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                        Text(r.name, style: Theme.of(context).textTheme.titleSmall),
                        // As reported in the register; free text until verified.
                        Text(r.licenceId),
                        const SizedBox(height: 4),
                        Row(children: [
                          Icon(r.isVerified ? Icons.verified_outlined : Icons.help_outline,
                              size: 16, color: r.isVerified ? null : cs.error),
                          const SizedBox(width: 6),
                          Expanded(
                            child: Text(
                              r.isVerified
                                  ? s.t('licences.verified', {'date': r.verifiedOn!})
                                  : s.t('licences.unverified'),
                              style: TextStyle(fontWeight: FontWeight.w600, color: r.isVerified ? null : cs.error),
                            ),
                          ),
                        ]),
                        if (r.hasObligations) Text(s.t('licences.obligations', {'list': r.obligations.join(', ')})),
                      ]),
                    ),
                  ),
              ],
            );
          },
        ),
      ),
    );
  }
}
