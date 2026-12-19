/// Device facts read on first run, and the injected probes that read them.
library;

class DeviceInfo {
  const DeviceInfo({
    required this.ramGb,
    required this.freeStorageGb,
    required this.soc,
    required this.osVersion,
    this.model,
  });

  /// Marketing/model string as the OS reports it (manufacturer + model); null when not read. Unverified.
  final String? model;

  /// Physical RAM in GB (1e9 bytes).
  final double ramGb;
  final double freeStorageGb;
  final String soc;
  final String osVersion;
}

/// Result of the few-second decode-speed micro-probe. It cannot see thermal
/// throttling (plan P6), so it is reported next to the recommendation and
/// never replaces the safety margin.
class SpeedProbeResult {
  const SpeedProbeResult({required this.decodeTps, required this.loadSeconds});
  final double decodeTps;
  final double loadSeconds;
}

abstract class DeviceProbe {
  Future<DeviceInfo> readDeviceInfo();
}

abstract class SpeedProbe {
  /// Decodes a small test prompt with a small model and reports the speed.
  Future<SpeedProbeResult> run({
    Duration timeout = const Duration(seconds: 10),
  });
}

class FakeDeviceProbe implements DeviceProbe {
  FakeDeviceProbe(this.info);
  final DeviceInfo info;
  @override
  Future<DeviceInfo> readDeviceInfo() async => info;
}

class FakeSpeedProbe implements SpeedProbe {
  FakeSpeedProbe(this.result);
  final SpeedProbeResult result;
  @override
  Future<SpeedProbeResult> run({
    Duration timeout = const Duration(seconds: 10),
  }) async => result;
}
