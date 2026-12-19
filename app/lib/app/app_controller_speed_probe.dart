part of 'app_controller.dart';

/// Speed-probe runner of [AppController] (a part of it: it shares the controller's private state).
extension AppControllerSpeedProbe on AppController {
  /// Runs the speed probe against the INSTALLED model, shows the result and writes a JSON file (with the metadata
  /// block of docs/REPORTING.md) to the external files dir. The chat runtime is unloaded meanwhile so two models are
  /// never in memory at once, and reloaded afterwards. No number is shown unless the probe returned one.
  Future<void> runSpeedProbe() async {
    if (heavyBusy) return;
    probeResult = null;
    probeFilePath = null;
    probeProblemKey = null;
    probeRecord = null;
    if (phase != AppPhase.ready || installedModelId == null) {
      speedProbeStatus = SpeedProbeStatus.unavailable;
      probeProblemKey = 'speed.unavailable';
      _changed();
      return;
    }
    speedProbeStatus = SpeedProbeStatus.running;
    _changed();
    DeviceInfo? dev;
    Map<String, Object?>? before;
    Map<String, Object?>? after;
    SpeedProbeResult? r;
    String? problem;
    final started = DateTime.now().toUtc();
    try {
      try {
        // Inside the try: if any of these throws, the model is still restored and the status still leaves "running".
        await chat?.stop();
        await services.runtime.cancel();
        await services.runtime.unload();
        try {
          dev = await services.deviceProbe.readDeviceInfo();
        } on Object {
          dev = null;
        }
        before = await _thermal();
        r = await services.speedProbe.run();
        after = await _thermal();
      } on SpeedProbeUnavailable {
        problem = 'speed.unavailable';
      } on Object {
        problem = 'speed.failed';
      } finally {
        await _restoreActiveModel();
      }
      if (r == null) {
        speedProbeStatus = problem == 'speed.unavailable' ? SpeedProbeStatus.unavailable : SpeedProbeStatus.failed;
        probeProblemKey = problem;
        _changed();
        return;
      }
      probeResult = r;
      final record = await _probeRecord(r, dev, started, before, after);
      probeRecord = record;
      probeFilePath = await _writeResultFile('speed_probe', record, started);
      if (probeFilePath == null) probeProblemKey = 'speed.fileNotWritten';
      speedProbeStatus = SpeedProbeStatus.done;
      _changed();
    } finally {
      // Never stay in "running" (it would lock the Change model and Run buttons and the composer for good).
      if (speedProbeStatus == SpeedProbeStatus.running) {
        speedProbeStatus = SpeedProbeStatus.failed;
        probeProblemKey ??= 'speed.failed';
        _changed();
      }
    }
  }

  Future<Map<String, Object?>?> _thermal() async {
    try {
      return await services.thermalSample?.call();
    } on Object {
      return null;
    }
  }
}
