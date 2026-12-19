part of 'app_controller.dart';

/// Smoke-test runner of [AppController] (a part of it: it shares the controller's private state).
extension AppControllerSmoke on AppController {
  Future<NetworkType?> _network() async {
    try {
      return await services.connectivity.current();
    } on Object {
      return null;
    }
  }

  /// Stops the running smoke test after the current question is cancelled. The partial result is written with
  /// `run_status` = `cancelled/partial`; the model is restored.
  Future<void> cancelSmokeTest() async {
    if (smokeStatus != SmokeStatus.running) return;
    _smokeCancel = true;
    try {
      await chat?.stop();
      await services.runtime.cancel();
    } on Object {
      // the loop still ends at the next check; the restore in runSmokeTest's finally handles the runtime
    }
  }

  Future<void> _awaitChatIdle(ChatController c) async {
    for (var i = 0; i < 50 && c.busy; i++) {
      await Future<void>.delayed(const Duration(milliseconds: 100));
    }
    if (c.busy) throw StateError('chat still busy');
  }

  void _smokeEnd(SmokeStatus status, String? problem) {
    smokeStatus = status;
    smokeProblemKey = problem;
    _changed();
  }

  /// Runs the fixed smoke questions (`assets/smoke_questions.json`) through the REAL chat path ([ChatController.ask]:
  /// pipeline, gate, runtime, prompt builder), then writes `smoke_<UTC stamp>.json` next to the speed-probe file. The
  /// runtime is unloaded and loaded fresh first and restored afterwards, exactly like the speed probe; it excludes the
  /// probe and a model change ([heavyBusy]). With no loadable model nothing is run and no result is invented. Each
  /// question has a timeout; [cancelSmokeTest] ends the run early. A cancelled or timed-out run writes a PARTIAL file
  /// (`run_status`), a failed model restore marks the run failed. "Offline answer proven" needs EVERY network reading
  /// to be none; airplane mode must be switched on by hand beforehand.
  Future<void> runSmokeTest() async {
    if (heavyBusy) return;
    smokeStatus = SmokeStatus.running; // first: closes the double-tap window while the questions load
    _smokeCancel = false;
    smokeRecord = null;
    smokeFilePath = null;
    smokeProblemKey = null;
    smokeProgress = 0;
    smokeTotal = 0;
    _changed();
    try {
      final c = chat;
      final loadQuestions = services.loadSmokeQuestions;
      if (phase != AppPhase.ready || installedModelId == null || c == null || loadQuestions == null) {
        return _smokeEnd(SmokeStatus.unavailable, 'smoke.unavailable');
      }
      final List<SmokeQuestion> questions;
      try {
        questions = parseSmokeQuestions(await loadQuestions());
      } on Object {
        return _smokeEnd(SmokeStatus.failed, 'smoke.noQuestions');
      }
      smokeTotal = questions.length;
      _changed();
      final run = _SmokeRun(DateTime.now().toUtc());
      try {
        await _smokeExecute(c, questions, run);
      } on Object {
        run.problem = 'smoke.failed';
        run.rebuild = true; // the runtime or chat may be in an unknown state: unload, reload, fresh chat
      } finally {
        await _restoreActiveModel(rebuildChat: run.rebuild);
      }
      if (run.problem == 'smoke.loadFailed') return _smokeEnd(SmokeStatus.unavailable, run.problem);
      if (run.problem != null) return _smokeEnd(SmokeStatus.failed, run.problem);
      await _smokeFinish(run, questions);
    } finally {
      // Never stay in "running": it locks the composer, back navigation and the other actions for good.
      if (smokeStatus == SmokeStatus.running) _smokeEnd(SmokeStatus.failed, smokeProblemKey ?? 'smoke.failed');
    }
  }

  /// Everything between "unload" and "questions done": sets [run].problem / [run].status, never the controller state.
  Future<void> _smokeExecute(ChatController c, List<SmokeQuestion> questions, _SmokeRun run) async {
    await c.stop();
    await _awaitChatIdle(c);
    await services.runtime.cancel();
    await services.runtime.unload();
    try {
      run.dev = await services.deviceProbe.readDeviceInfo();
    } on Object {
      run.dev = null;
    }
    run.before = await _thermal();
    run.net.add(await _network());
    final clock = Stopwatch()..start();
    try {
      await _reloadActive();
    } on Object {
      run.problem = 'smoke.loadFailed';
    }
    run.loadSeconds = clock.elapsedMilliseconds / 1000;
    if (run.problem != null) return;
    for (var i = 0; i < questions.length; i++) {
      if (_smokeCancel) {
        run.status = 'cancelled/partial';
        break;
      }
      final (m, timedOut) = await _smokeAsk(c, questions[i]);
      run.records.add(smokeQuestionRecord(questions[i], m, coldStart: i == 0));
      smokeProgress = run.records.length;
      if (timedOut) {
        run.status = 'timeout/partial';
        run.rebuild = true; // the orphaned generation holds the chat: build a new one
        break;
      }
      run.net.add(await _network());
      _changed();
    }
    if (_smokeCancel && run.status == 'complete') run.status = 'cancelled/partial';
    run.after = await _thermal();
    run.net.add(await _network());
  }

  /// One question through the real chat; (message, timedOut). The smoke question does not stay in the user's chat.
  Future<(ChatMessage, bool)> _smokeAsk(ChatController c, SmokeQuestion q) async {
    final first = c.messages.length;
    try {
      await c.ask(q.text).timeout(smokeQuestionTimeout);
    } on TimeoutException {
      try {
        await c.stop();
        await services.runtime.cancel();
      } on Object {
        // the chat is rebuilt anyway
      }
      final pending = c.messages.length > first + 1 ? c.messages.last : ChatMessage.assistant(q.text);
      pending
        ..status = AnswerStatus.error
        ..errorReason = 'timeout';
      return (pending, true);
    }
    final ok = c.messages.length == first + 2 && c.messages.last.role == MessageRole.assistant;
    final m = ok
        ? c.messages.last
        : (ChatMessage.assistant(q.text)
          ..status = AnswerStatus.error
          ..errorReason = 'busy');
    // Copy what the record needs before the message leaves the chat.
    c.discardFrom(first);
    return (m, false);
  }

  /// Builds and writes the record after a restored model. A restore that failed marks the run failed (the record says so).
  Future<void> _smokeFinish(_SmokeRun run, List<SmokeQuestion> questions) async {
    final restored = phase == AppPhase.ready && chat != null;
    if (!restored) run.status = 'restore_failed';
    final record = await _smokeRecord(run, questions.length);
    if (!restored) record['note'] = 'the model could not be restored after the run; the app is in the failed state';
    smokeRecord = record;
    smokeFilePath = await _writeResultFile('smoke', record, run.started);
    smokeProblemKey = !restored
        ? 'smoke.restoreFailed'
        : run.status == 'timeout/partial'
            ? 'smoke.timeout'
            : run.status == 'cancelled/partial'
                ? 'smoke.cancelled'
                : (smokeFilePath == null ? 'smoke.fileNotWritten' : null);
    smokeStatus = restored ? SmokeStatus.done : SmokeStatus.failed;
    _changed();
  }
}

/// Mutable state of one smoke run (private to the controller).
class _SmokeRun {
  _SmokeRun(this.started);
  final DateTime started;
  final NetworkWatch net = NetworkWatch();
  final List<Map<String, Object?>> records = [];
  DeviceInfo? dev;
  Map<String, Object?>? before;
  Map<String, Object?>? after;
  double? loadSeconds;
  String? problem;
  String status = 'complete';
  bool rebuild = false;
}
