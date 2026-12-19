part of 'app_controller.dart';

/// Model manager (list, change, roll back) of [AppController]. Part of it: shares the controller's private state.
extension AppControllerModelChange on AppController {
  /// Reads the device again and lists every catalog candidate with its predicted fit. A candidate without a quality
  /// score is listed (with a warning) instead of being a dead end: the safety intent of the first-run refusal is kept
  /// by showing the warning in the list and in the confirmation, not by hiding larger models.
  Future<void> loadModelOptions() async {
    modelOptionsFailed = false;
    try {
      final d = await services.deviceProbe.readDeviceInfo();
      final rec = Recommender(services.catalog).recommend(d);
      modelOptions = [
        for (final c in services.catalog.candidates)
          () {
            final ev = rec.evaluations.where((e) => e.candidate.id == c.id);
            final e = ev.isEmpty ? null : ev.first;
            return ModelOption(
              candidate: c,
              evaluation: e,
              recommended: rec.chosen?.id == c.id,
              installed: c.id == installedModelId,
              warnings: e != null ? [...e.failures, if (e.unscored) unscoredWarning] : [rec.reason],
            );
          }(),
      ];
    } on Object {
      modelOptions = const [];
      modelOptionsFailed = true;
    }
    _changed();
  }

  /// Installs [candidateId] next to the active model (A/B slots, ranged download, SHA-256, self-test). The old model
  /// is deleted only after the new one loaded and the chat is rebuilt on it. Every failure leaves the old model
  /// active and loaded, and sets [modelChangeFailureKey]; nothing is deleted before success.
  Future<void> changeModel(String candidateId) async {
    // One runtime: a change and a speed probe must never unload/load it concurrently (runSpeedProbe checks the reverse).
    if (heavyBusy || phase != AppPhase.ready) return;
    Candidate? c;
    for (final x in services.catalog.candidates) {
      if (x.id == candidateId) c = x;
    }
    if (c == null || c.id == installedModelId) return;

    modelChangeTargetId = c.id;
    modelChangeFailureKey = null;
    modelChangeStatus = ModelChangeStatus.preparing;
    downloadedBytes = 0;
    totalBytes = 0;
    _client.reset();
    _changed();

    final prevPointer = await _slots.readPointer();
    final prevId = installedModelId;
    try {
      await _manager.discardStash();
      await chat?.stop();
      await services.runtime.cancel();
      final entry = await _fetchEntry(c);
      totalBytes = entry.size;
      if (services.wifiOnly && await services.connectivity.current() != NetworkType.wifi) {
        throw DownloadException(DownloadFailure.wifiRequired);
      }
      // The old model stays on disk until the new one works, so the new one needs room next to it.
      if (await services.freeSpace.freeBytes(services.dataDir) < 2 * entry.size) {
        throw DownloadException(DownloadFailure.lowSpace);
      }
      modelChangeStatus = ModelChangeStatus.downloading;
      _changed();
      final result = await _slots.install(_manager, entry, _selfTest, modelId: c.id);
      if (result == InstallResult.rolledBack) {
        await _failChange('dl.fail.selfTest');
        return;
      }
      // The pointer now names the new slot AND the new model id (one atomic write). Load it for real; if that or
      // the chat rebuild fails, point back at the old model.
      try {
        installedModelId = c.id;
        await _enterReady();
      } on Object {
        installedModelId = prevId;
        final newSlot = await _slots.activeSlot();
        if (prevPointer != null) await _slots.restorePointer(prevPointer);
        if (newSlot != null && newSlot != prevPointer?['active']) {
          try {
            await _slots.deleteSlot(newSlot);
          } on Object catch (e) {
            debugPrint('could not delete slot $newSlot: $e'); // swept at the next start
          }
        }
        // The runtime may hold the new model (the failure came after its load): unload, load the old one, rebuild chat.
        await _failChange('model.change.loadFailed', rebuildChat: true);
        return;
      }
      // The change is a success from here on. A failing delete leaves one slot the next start's sweep removes.
      final oldSlot = prevPointer?['active'] as String?;
      try {
        if (oldSlot != null && oldSlot != await _slots.activeSlot()) await _slots.deleteSlot(oldSlot);
        await _slots.clearPrevious();
      } on Object catch (e) {
        debugPrint('leftover model slot $oldSlot after a successful change: $e');
      }
      restoredPreviousModel = false;
      modelChangeStatus = ModelChangeStatus.done;
      await loadModelOptions(); // refreshes the "installed" marker; notifies
      _changed();
    } on DownloadInterrupted catch (e) {
      await _manager.discardStash();
      if (e.cancelled) {
        await _restoreActiveModel();
        modelChangeStatus = ModelChangeStatus.idle;
        _changed();
      } else {
        await _failChange('dl.fail.other');
      }
    } on StartupFailure catch (e) {
      await _failChange(e.key);
    } on DownloadException catch (e) {
      await _failChange('dl.fail.${e.failure.name}');
    } on Object {
      await _failChange('dl.fail.other');
    }
  }

  /// Aborts a running model change (download phase). The old model stays.
  void cancelModelChange() {
    if (modelChangeStatus == ModelChangeStatus.downloading) _client.requestCancel();
  }

  /// Retries the model that failed.
  Future<void> retryModelChange() async {
    final id = modelChangeTargetId;
    if (id == null || modelChangeStatus != ModelChangeStatus.failed) return;
    modelChangeStatus = ModelChangeStatus.idle;
    await changeModel(id);
  }

  /// Leaves the failed/done state. After a failure this is "keep the current model": it is already active and loaded.
  void dismissModelChange() {
    if (modelChangeBusy) return;
    modelChangeStatus = ModelChangeStatus.idle;
    modelChangeFailureKey = null;
    modelChangeTargetId = null;
    _changed();
  }

  Future<void> _failChange(String key, {bool rebuildChat = false}) async {
    await _restoreActiveModel(rebuildChat: rebuildChat);
    modelChangeFailureKey = key;
    modelChangeStatus = ModelChangeStatus.failed;
    _changed();
  }

  /// Makes sure the (unchanged) active model is loaded again after an aborted change. If even that fails the app says
  /// so on the failure screen instead of continuing without a model. [rebuildChat] is for a rollback after the
  /// runtime may have held the NEW model: it unloads, loads the restored model and builds a fresh chat on it.
  Future<void> _restoreActiveModel({bool rebuildChat = false}) async {
    try {
      if (rebuildChat) {
        await services.runtime.unload();
        await _enterReady();
      } else {
        await _reloadActive();
      }
    } on Object {
      _fail('start.runtime', AppPhase.loading);
    }
  }

  Future<void> _reloadActive() async {
    final rt = services.runtime;
    if (rt.state != RuntimeState.unloaded) return;
    final file = await _slots.activeFile();
    if (file == null) throw StateError('no active model');
    await rt.load(file.path);
  }
}
