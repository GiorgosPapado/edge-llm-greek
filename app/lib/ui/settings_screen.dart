import 'package:material_ui/material_ui.dart';

import '../app/app_controller.dart';
import '../app/strings.dart';
import 'app_scope.dart';
import 'disclaimer.dart';
import 'licences_screen.dart';
import 'model_change_screen.dart';

class SettingsScreen extends StatelessWidget {
  const SettingsScreen({super.key});

  Future<void> _confirmDelete(BuildContext context, AppController app) async {
    final s = app.s;
    final nav = Navigator.of(context);
    final ok = await showDialog<bool>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: Text(s.t('settings.delete')),
        content: Text(s.t('settings.delete.confirm')),
        actions: [
          TextButton(key: const Key('delete-no'), onPressed: () => Navigator.pop(ctx, false), child: Text(s.t('common.cancel'))),
          FilledButton(key: const Key('delete-yes'), onPressed: () => Navigator.pop(ctx, true), child: Text(s.t('common.delete'))),
        ],
      ),
    );
    if (ok == true) {
      await app.deleteAllData();
      nav.popUntil((r) => r.isFirst);
    }
  }

  static String _smokeSummary(Strings s, Map<String, Object?> record) {
    final m = record['summary'] as Map<String, Object?>;
    return s.t('settings.smoke.summary', {
      'aa': '${m['answerable_answered']}',
      'at': '${m['answerable_total']}',
      'nr': '${m['not_found_refused']}',
      'nt': '${m['not_found_total']}',
      'gold': '${m['gold_in_top4']}',
      'err': '${m['errors']}',
    });
  }

  @override
  Widget build(BuildContext context) {
    final app = AppScope.of(context);
    return ListenableBuilder(
      listenable: app,
      builder: (context, _) {
        final s = app.s;
        final probing = app.speedProbeStatus == SpeedProbeStatus.running;
        final smoking = app.smokeStatus == SmokeStatus.running;
        final busy = app.heavyBusy;
        final warn = Theme.of(context).colorScheme.error;
        // While the probe runs the one runtime is unloaded: leaving to the chat would send a message into nothing.
        return PopScope(
          canPop: !probing && !smoking,
          child: Scaffold(
            appBar: AppBar(title: Text(s.t('settings.title'))),
            body: SafeArea(
              child: ListView(
                padding: const EdgeInsets.all(16),
                children: [
                  Text(s.t('settings.model', {'name': app.installedModelId ?? s.t('settings.noModel')}), key: const Key('settings-model')),
                  if (app.chatTemplateFallback)
                    Padding(
                      padding: const EdgeInsets.only(top: 4),
                      child: Row(crossAxisAlignment: CrossAxisAlignment.start, children: [
                        Icon(Icons.warning_amber, size: 18, color: warn),
                        const SizedBox(width: 6),
                        Expanded(
                          child: Text(s.t('settings.model.templateFallback'), key: const Key('settings-template-fallback'), style: TextStyle(color: warn)),
                        ),
                      ]),
                    ),
                  if (app.restoredPreviousModel)
                    Padding(
                      padding: const EdgeInsets.only(top: 4),
                      child: Text(s.t('settings.model.restored'), key: const Key('settings-model-restored'), style: TextStyle(color: warn)),
                    ),
                  if (app.indexVersion != null)
                    Text(s.t('settings.index', {'v': app.indexVersion!}), key: const Key('settings-index')),
                  if (app.gate != null)
                    Text(
                      s.t('settings.gate', {
                        'name': app.gate!.score,
                        'threshold': app.gate!.threshold.toStringAsFixed(3),
                        'status': s.t(app.gateFallback != null ? 'gate.fallback.${app.gateFallback}' : 'gate.status.${app.gate!.status}'),
                      }),
                      key: const Key('settings-gate'),
                    ),
                  if (app.installedModelBytes != null)
                    Text(s.t('settings.model.size', {'size': formatBytes(app.installedModelBytes!)}), key: const Key('settings-model-size')),
                  const SizedBox(height: 8),
                  OutlinedButton.icon(
                    key: const Key('settings-change-model'),
                    onPressed: app.installedModelId == null || probing || smoking
                        ? null
                        : () => Navigator.of(context).push(MaterialPageRoute<void>(builder: (_) => const ModelChangeScreen())),
                    icon: const Icon(Icons.swap_horiz),
                    label: Text(s.t('settings.model.change')),
                  ),
                  const SizedBox(height: 8),
                  OutlinedButton.icon(
                    key: const Key('settings-speed-run'),
                    onPressed: app.installedModelId == null || busy ? null : app.runSpeedProbe,
                    icon: const Icon(Icons.speed),
                    label: Text(s.t('settings.speed.run')),
                  ),
                  if (probing)
                    Padding(
                      padding: const EdgeInsets.only(top: 8),
                      child: Text(s.t('settings.speed.running'), key: const Key('speed-running')),
                    ),
                  if (app.probeResult != null) ...[
                    const SizedBox(height: 8),
                    Text(
                      s.t('settings.speed.result', {
                        'tps': app.probeResult!.decodeTps.toStringAsFixed(1),
                        'load': app.probeResult!.loadSeconds.toStringAsFixed(1),
                      }),
                      key: const Key('speed-result'),
                    ),
                    Text(s.t('settings.speed.label'), key: const Key('speed-label')),
                    if (app.probeFilePath != null)
                      SelectableText(s.t('settings.speed.file', {'path': app.probeFilePath!}), key: const Key('speed-file')),
                  ],
                  if (app.probeProblemKey != null)
                    Padding(
                      padding: const EdgeInsets.only(top: 8),
                      child: Text(
                        s.t(app.probeProblemKey!),
                        key: const Key('speed-problem'),
                        style: TextStyle(color: Theme.of(context).colorScheme.error),
                      ),
                    ),
                  const SizedBox(height: 8),
                  OutlinedButton.icon(
                    key: const Key('settings-smoke-run'),
                    onPressed: app.installedModelId == null || busy ? null : app.runSmokeTest,
                    icon: const Icon(Icons.fact_check_outlined),
                    label: Text(s.t('settings.smoke.run')),
                  ),
                  Padding(
                    padding: const EdgeInsets.only(top: 4),
                    child: Text(s.t('settings.smoke.hint', {'n': (app.smokeTotal == 0 ? 10 : app.smokeTotal) + 2}), key: const Key('smoke-hint'), style: Theme.of(context).textTheme.bodySmall),
                  ),
                  if (smoking)
                    Padding(
                      padding: const EdgeInsets.only(top: 8),
                      child: Text(
                        s.t('settings.smoke.running', {'n': app.smokeProgress + 1, 'total': app.smokeTotal}),
                        key: const Key('smoke-running'),
                      ),
                    ),
                  if (smoking)
                    OutlinedButton.icon(
                      key: const Key('smoke-cancel'),
                      onPressed: app.cancelSmokeTest,
                      icon: const Icon(Icons.cancel_outlined),
                      label: Text(s.t('settings.smoke.cancel')),
                    ),
                  if (app.smokeRecord != null) ...[
                    const SizedBox(height: 8),
                    Text(_smokeSummary(s, app.smokeRecord!), key: const Key('smoke-summary')),
                    Text(
                      s.t('settings.smoke.offline', {
                        'label': (app.smokeRecord!['offline_label'] ?? '').toString(),
                        'n': '${(app.smokeRecord!['network'] as Map)['sample_count']}',
                      }),
                      key: const Key('smoke-offline'),
                    ),
                    Text(s.t('settings.smoke.label'), key: const Key('smoke-label')),
                    if (app.smokeFilePath != null)
                      SelectableText(s.t('settings.smoke.file', {'path': app.smokeFilePath!}), key: const Key('smoke-file')),
                  ],
                  if (app.smokeProblemKey != null)
                    Padding(
                      padding: const EdgeInsets.only(top: 8),
                      child: Text(
                        s.t(app.smokeProblemKey!),
                        key: const Key('smoke-problem'),
                        style: TextStyle(color: Theme.of(context).colorScheme.error),
                      ),
                    ),
                  const Divider(height: 32),
                  Text(s.t('settings.language')),
                  const SizedBox(height: 8),
                  SegmentedButton<AppLang>(
                    key: const Key('settings-lang'),
                    segments: const [
                      ButtonSegment(value: AppLang.el, label: Text('Ελληνικά')),
                      ButtonSegment(value: AppLang.en, label: Text('English')),
                    ],
                    selected: {app.lang},
                    onSelectionChanged: (v) => app.setLang(v.first),
                  ),
                  const SizedBox(height: 16),
                  Text(s.t('settings.theme')),
                  const SizedBox(height: 8),
                  SegmentedButton<AppTheme>(
                    key: const Key('settings-theme'),
                    segments: [
                      ButtonSegment(value: AppTheme.system, label: Text(s.t('settings.theme.system'))),
                      ButtonSegment(value: AppTheme.light, label: Text(s.t('settings.theme.light'))),
                      ButtonSegment(value: AppTheme.dark, label: Text(s.t('settings.theme.dark'))),
                    ],
                    selected: {app.theme},
                    onSelectionChanged: (v) => app.setTheme(v.first),
                  ),
                  const Divider(height: 32),
                  SwitchListTile(
                    key: const Key('settings-telemetry'),
                    contentPadding: EdgeInsets.zero,
                    title: Text(s.t('settings.telemetry')),
                    subtitle: Text(s.t('settings.telemetry.note')),
                    value: app.telemetryOptIn,
                    onChanged: app.setTelemetry,
                  ),
                  ListTile(
                    key: const Key('settings-licences'),
                    contentPadding: EdgeInsets.zero,
                    leading: const Icon(Icons.description_outlined),
                    title: Text(s.t('settings.licences')),
                    trailing: const Icon(Icons.chevron_right),
                    onTap: () => Navigator.of(context).push(MaterialPageRoute<void>(builder: (_) => const LicencesScreen())),
                  ),
                  const SizedBox(height: 8),
                  const DisclaimerCard(),
                  const SizedBox(height: 16),
                  OutlinedButton.icon(
                    key: const Key('settings-delete'),
                    onPressed: busy ? null : () => _confirmDelete(context, app),
                    icon: const Icon(Icons.delete_outline),
                    label: Text(s.t('settings.delete')),
                  ),
                ],
              ),
            ),
          ),
        );
      },
    );
  }
}
