import 'package:material_ui/material_ui.dart';

import '../app/app_controller.dart';
import '../app/strings.dart';
import '../device/recommender.dart';
import 'app_scope.dart';

String _size(Candidate c, Strings s) =>
    c.downloadGb == null ? s.t('rec.sizeUnknown') : '${c.downloadGb!.toStringAsFixed(1)} GB';

/// Device probe in progress.
class ProbeScreen extends StatelessWidget {
  const ProbeScreen({super.key});

  @override
  Widget build(BuildContext context) {
    final app = AppScope.of(context);
    return ListenableBuilder(listenable: app, builder: (context, _) => _body(context, app.s));
  }

  Widget _body(BuildContext context, Strings s) {
    return Scaffold(
      appBar: AppBar(title: Text(s.t('probe.title'))),
      body: Center(
        child: Padding(
          padding: const EdgeInsets.all(24),
          child: Column(mainAxisSize: MainAxisSize.min, children: [
            const CircularProgressIndicator(),
            const SizedBox(height: 16),
            Text(s.t('probe.running'), textAlign: TextAlign.center),
          ]),
        ),
      ),
    );
  }
}

/// Recommendation: shows download size, lets the user override, and says
/// "not feasible" plainly when that is the answer.
class RecommendationScreen extends StatelessWidget {
  const RecommendationScreen({super.key});

  @override
  Widget build(BuildContext context) {
    final app = AppScope.of(context);
    return ListenableBuilder(
      listenable: app,
      builder: (context, _) {
        final s = app.s;
        final rec = app.recommendation!;
        final d = app.device!;
        final cs = Theme.of(context).colorScheme;
        final tt = Theme.of(context).textTheme;
        return Scaffold(
          appBar: AppBar(title: Text(s.t('rec.title'))),
          body: SafeArea(
            child: ListView(
              padding: const EdgeInsets.all(16),
              children: [
                Text(s.t('rec.device', {'ram': d.ramGb, 'free': d.freeStorageGb})),
                if (app.speed != null) Text(s.t('rec.speed', {'tps': app.speed!.decodeTps})),
                const SizedBox(height: 12),
                if (rec.feasible && rec.chosen != null)
                  Card(
                    key: const Key('rec-card'),
                    child: ListTile(
                      leading: const Icon(Icons.check_circle_outline),
                      title: Text(s.t('rec.recommended', {'name': rec.chosen!.id})),
                      subtitle: Text(s.t('rec.download', {'size': _size(rec.chosen!, s)})),
                    ),
                  )
                else
                  Card(
                    key: const Key('rec-not-feasible'),
                    color: cs.errorContainer,
                    child: Padding(
                      padding: const EdgeInsets.all(16),
                      child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                        Row(children: [
                          Icon(Icons.block, color: cs.onErrorContainer),
                          const SizedBox(width: 8),
                          Expanded(
                            child: Text(s.t('rec.notFeasible'),
                                style: tt.titleMedium?.copyWith(color: cs.onErrorContainer)),
                          ),
                        ]),
                        const SizedBox(height: 8),
                        // Reason text comes from the recommender (English, technical).
                        Text(s.t('rec.reason', {'reason': rec.reason}), style: TextStyle(color: cs.onErrorContainer)),
                      ]),
                    ),
                  ),
                if (rec.feasible && rec.heuristic)
                  Padding(
                    padding: const EdgeInsets.only(top: 8),
                    child: Text(s.t('rec.heuristic'), key: const Key('rec-heuristic')),
                  ),
                if (rec.feasible && rec.uncertain)
                  Padding(
                    padding: const EdgeInsets.only(top: 8),
                    child: Text(s.t('rec.uncertain', {'note': rec.note}), key: const Key('rec-uncertain')),
                  ),
                const SizedBox(height: 16),
                Text(s.t('rec.choose'), style: tt.titleSmall),
                for (final e in rec.evaluations)
                  _CandidateTile(
                    key: Key('cand-${e.candidate.id}'),
                    evaluation: e,
                    selected: app.selectedId == e.candidate.id,
                    size: _size(e.candidate, s),
                    selectedLabel: s.t('rec.selected'),
                    onTap: () => app.select(e.candidate.id),
                  ),
                if (app.selectionRefused)
                  Padding(
                    padding: const EdgeInsets.only(top: 8),
                    child: Text(s.t('rec.refused'), key: const Key('rec-refused'), style: TextStyle(color: cs.error)),
                  ),
                if (app.selectionWarnings.isNotEmpty && !app.selectionRefused) ...[
                  const SizedBox(height: 8),
                  Text(s.t('rec.warnings'), style: tt.titleSmall),
                  for (final w in app.selectionWarnings)
                    Padding(
                      padding: const EdgeInsets.only(left: 8, top: 2),
                      child: Row(crossAxisAlignment: CrossAxisAlignment.start, children: [
                        const Icon(Icons.warning_amber, size: 16),
                        const SizedBox(width: 6),
                        Expanded(child: Text(w)),
                      ]),
                    ),
                ],
                const SizedBox(height: 24),
                FilledButton(
                  key: const Key('rec-start'),
                  onPressed: app.selectedId == null ? null : app.startDownload,
                  child: Text(s.t('rec.start')),
                ),
              ],
            ),
          ),
        );
      },
    );
  }
}

class _CandidateTile extends StatelessWidget {
  const _CandidateTile({
    super.key,
    required this.evaluation,
    required this.selected,
    required this.size,
    required this.selectedLabel,
    required this.onTap,
  });
  final Evaluation evaluation;
  final bool selected;
  final String size;
  final String selectedLabel;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    final c = evaluation.candidate;
    return Semantics(
      selected: selected,
      child: ListTile(
        selected: selected,
        leading: Icon(selected ? Icons.radio_button_checked : Icons.radio_button_unchecked),
        title: Text('${c.id}${selected ? ' ($selectedLabel)' : ''}'),
        subtitle: Text('$size${evaluation.feasible ? '' : '  ⚠ ${evaluation.failures.length}'}'),
        onTap: onTap,
      ),
    );
  }
}

/// Download progress with pause / resume / cancel, and the self-test step.
class DownloadScreen extends StatelessWidget {
  const DownloadScreen({super.key});

  @override
  Widget build(BuildContext context) {
    final app = AppScope.of(context);
    return ListenableBuilder(
      listenable: app,
      builder: (context, _) {
        final s = app.s;
        final selfTest = app.phase == AppPhase.selfTest;
        final paused = app.phase == AppPhase.paused;
        final frac = app.totalBytes == 0 ? null : (app.downloadedBytes / app.totalBytes).clamp(0.0, 1.0);
        final pct = frac == null ? '' : '${(frac * 100).round()}%';
        return Scaffold(
          appBar: AppBar(title: Text(s.t('dl.title'))),
          body: SafeArea(
            child: ListView(
              padding: const EdgeInsets.all(16),
              children: [
                Text(
                  selfTest ? s.t('dl.selftest') : (paused ? s.t('dl.paused') : s.t('dl.downloading')),
                  key: const Key('dl-status'),
                  style: Theme.of(context).textTheme.titleMedium,
                ),
                const SizedBox(height: 12),
                Semantics(
                  label: s.t('dl.title'),
                  value: pct,
                  child: LinearProgressIndicator(
                    key: const Key('dl-progress'),
                    value: selfTest ? null : frac,
                    minHeight: 8,
                  ),
                ),
                const SizedBox(height: 8),
                if (!selfTest)
                  Text(
                    '$pct  ${s.t('dl.progress', {'done': formatBytes(app.downloadedBytes), 'total': formatBytes(app.totalBytes)})}',
                  ),
                const SizedBox(height: 24),
                if (!selfTest)
                  Wrap(spacing: 12, runSpacing: 8, children: [
                    if (paused)
                      FilledButton.icon(
                        key: const Key('dl-resume'),
                        onPressed: app.resumeDownload,
                        icon: const Icon(Icons.play_arrow),
                        label: Text(s.t('dl.resume')),
                      )
                    else
                      FilledButton.icon(
                        key: const Key('dl-pause'),
                        onPressed: app.pauseDownload,
                        icon: const Icon(Icons.pause),
                        label: Text(s.t('dl.pause')),
                      ),
                    OutlinedButton.icon(
                      key: const Key('dl-cancel'),
                      onPressed: app.cancelDownload,
                      icon: const Icon(Icons.close),
                      label: Text(s.t('dl.cancel')),
                    ),
                  ]),
              ],
            ),
          ),
        );
      },
    );
  }
}

/// A failed probe/download/self-test, with the reason and a way back.
class FailureScreen extends StatelessWidget {
  const FailureScreen({super.key});

  @override
  Widget build(BuildContext context) {
    final app = AppScope.of(context);
    return ListenableBuilder(
      listenable: app,
      builder: (context, _) {
        final s = app.s;
        final key = app.failureKey ?? 'dl.fail.other';
        final why = s.t(key);
        final msg = key.startsWith('dl.fail.') ? s.t('dl.failed', {'why': why}) : why;
        return Scaffold(
          appBar: AppBar(title: Text(s.t('dl.title'))),
          body: SafeArea(
            child: Padding(
              padding: const EdgeInsets.all(16),
              child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                Row(children: [
                  Icon(Icons.error_outline, color: Theme.of(context).colorScheme.error),
                  const SizedBox(width: 8),
                  Expanded(child: Text(msg, key: const Key('failure-text'))),
                ]),
                const SizedBox(height: 24),
                FilledButton(
                  key: const Key('failure-retry'),
                  onPressed: app.dismissFailure,
                  child: Text(s.t('common.retry')),
                ),
              ]),
            ),
          ),
        );
      },
    );
  }
}
