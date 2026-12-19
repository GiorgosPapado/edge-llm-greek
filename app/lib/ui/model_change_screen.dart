import 'package:material_ui/material_ui.dart';

import '../app/app_controller.dart';
import '../app/strings.dart';
import 'app_scope.dart';

String _size(ModelOption o, Strings s) => o.candidate.downloadGb == null
    ? s.t('rec.sizeUnknown')
    : '${o.candidate.downloadGb!.toStringAsFixed(1)} GB';

/// Model manager: the catalog candidates with predicted fit, a confirmation, and the progress/failure of the change.
class ModelChangeScreen extends StatefulWidget {
  const ModelChangeScreen({super.key});

  @override
  State<ModelChangeScreen> createState() => _ModelChangeScreenState();
}

class _ModelChangeScreenState extends State<ModelChangeScreen> {
  bool _started = false;

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    if (_started) return;
    _started = true;
    final app = AppScope.of(context);
    Future<void>.microtask(app.loadModelOptions);
  }

  Future<void> _pick(AppController app, ModelOption o) async {
    final s = app.s;
    final ok = await showDialog<bool>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: Text(s.t('model.change.confirmTitle', {'name': o.candidate.id})),
        content: SingleChildScrollView(
          child: Column(mainAxisSize: MainAxisSize.min, crossAxisAlignment: CrossAxisAlignment.start, children: [
            Text(s.t('model.change.confirmBody', {
              'size': _size(o, s),
              'current': app.installedModelId ?? s.t('settings.noModel'),
            })),
            if (o.warnings.isNotEmpty || o.unscored) ...[
              const SizedBox(height: 12),
              Text(s.t('model.change.confirmWarnings'), style: Theme.of(ctx).textTheme.titleSmall),
              for (final w in o.warnings)
                Padding(padding: const EdgeInsets.only(top: 2), child: Text('• $w', key: const Key('confirm-warning'))),
            ],
          ]),
        ),
        actions: [
          TextButton(key: const Key('change-no'), onPressed: () => Navigator.pop(ctx, false), child: Text(s.t('common.cancel'))),
          FilledButton(key: const Key('change-yes'), onPressed: () => Navigator.pop(ctx, true), child: Text(s.t('model.change.confirmYes'))),
        ],
      ),
    );
    if (ok == true) await app.changeModel(o.candidate.id);
  }

  @override
  Widget build(BuildContext context) {
    final app = AppScope.of(context);
    return ListenableBuilder(
      listenable: app,
      builder: (context, _) {
        final s = app.s;
        final cs = Theme.of(context).colorScheme;
        final busy = app.modelChangeBusy;
        final status = app.modelChangeStatus;
        final frac = app.totalBytes == 0 ? null : (app.downloadedBytes / app.totalBytes).clamp(0.0, 1.0);
        return PopScope(
          canPop: !busy,
          child: Scaffold(
            appBar: AppBar(title: Text(s.t('model.change.title'))),
            body: SafeArea(
              child: ListView(
                padding: const EdgeInsets.all(16),
                children: [
                  Text(s.t('model.change.current', {'name': app.installedModelId ?? s.t('settings.noModel')}), key: const Key('change-current')),
                  const SizedBox(height: 4),
                  Text(s.t('model.change.intro')),
                  const SizedBox(height: 4),
                  Text(s.t('model.change.estimate'), key: const Key('change-estimate')),
                  const SizedBox(height: 12),
                  if (busy) ...[
                    Text(
                      switch (status) {
                        ModelChangeStatus.preparing => s.t('model.change.preparing'),
                        ModelChangeStatus.selfTest => s.t('model.change.selftest'),
                        _ => s.t('model.change.downloading'),
                      },
                      key: const Key('change-status'),
                      style: Theme.of(context).textTheme.titleMedium,
                    ),
                    const SizedBox(height: 8),
                    LinearProgressIndicator(
                      key: const Key('change-progress'),
                      value: status == ModelChangeStatus.downloading ? frac : null,
                      minHeight: 8,
                    ),
                    if (status == ModelChangeStatus.downloading)
                      Padding(
                        padding: const EdgeInsets.only(top: 8),
                        child: Text(s.t('dl.progress', {'done': formatBytes(app.downloadedBytes), 'total': formatBytes(app.totalBytes)})),
                      ),
                    const SizedBox(height: 12),
                    if (status == ModelChangeStatus.downloading)
                      OutlinedButton(key: const Key('change-cancel'), onPressed: app.cancelModelChange, child: Text(s.t('dl.cancel'))),
                  ] else ...[
                    if (status == ModelChangeStatus.failed)
                      Card(
                        color: cs.errorContainer,
                        child: Padding(
                          padding: const EdgeInsets.all(12),
                          child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                            Text(
                              s.t('model.change.failed', {'why': s.t(app.modelChangeFailureKey ?? 'dl.fail.other')}),
                              key: const Key('change-failed'),
                              style: TextStyle(color: cs.onErrorContainer),
                            ),
                            const SizedBox(height: 8),
                            Wrap(spacing: 12, children: [
                              FilledButton(key: const Key('change-retry'), onPressed: app.retryModelChange, child: Text(s.t('common.retry'))),
                              OutlinedButton(key: const Key('change-keep'), onPressed: app.dismissModelChange, child: Text(s.t('model.change.keep'))),
                            ]),
                          ]),
                        ),
                      ),
                    if (status == ModelChangeStatus.done)
                      Card(
                        child: ListTile(
                          leading: const Icon(Icons.check_circle_outline),
                          title: Text(s.t('model.change.done'), key: const Key('change-done')),
                          trailing: TextButton(onPressed: app.dismissModelChange, child: Text(s.t('common.close'))),
                        ),
                      ),
                    if (app.modelOptionsFailed)
                      Text(s.t('model.change.optionsFailed'), key: const Key('change-options-failed'), style: TextStyle(color: cs.error)),
                    for (final o in app.modelOptions)
                      Card(
                        key: Key('option-${o.candidate.id}'),
                        child: ListTile(
                          enabled: !o.installed,
                          title: Text(o.candidate.id),
                          subtitle: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                            Text(s.t('model.change.download', {'size': _size(o, s)})),
                            Text(!o.fitKnown
                                ? s.t('model.change.fitUnknown')
                                : (o.fits ? s.t('model.change.fits') : s.t('model.change.noFit'))),
                            if (o.unscored) Text(s.t('model.change.unscored'), key: Key('unscored-${o.candidate.id}')),
                          ]),
                          trailing: o.installed
                              ? Chip(label: Text(s.t('model.change.installed')))
                              : (o.recommended ? Chip(key: Key('recommended-${o.candidate.id}'), label: Text(s.t('model.change.recommended'))) : null),
                          onTap: o.installed ? null : () => _pick(app, o),
                        ),
                      ),
                  ],
                ],
              ),
            ),
          ),
        );
      },
    );
  }
}
