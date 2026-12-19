/// Android implementations of the injected probes, backed by the
/// `edge_llm/platform` MethodChannel (android/.../PlatformProbe.kt).
///
/// Every read either returns a real value or throws [PlatformProbeException].
/// Missing, null, wrongly typed or non-positive values are never replaced by
/// zeros or defaults. Not yet run on a real phone.
library;

import 'dart:io';

import 'package:flutter/services.dart';

import '../device/device_info.dart';
import '../download/interfaces.dart';

const String platformChannelName = 'edge_llm/platform';

enum ProbeFailure { unavailable, malformed, platformError }

class PlatformProbeException implements Exception {
  PlatformProbeException(this.failure, this.detail);
  final ProbeFailure failure;
  final String detail;
  @override
  String toString() => 'PlatformProbeException(${failure.name}) $detail';
}

/// Calls [method]; maps channel errors to [PlatformProbeException] and
/// requires a Map result.
Future<Map<Object?, Object?>> _callMap(
  MethodChannel ch,
  String method, [
  Object? args,
]) async {
  final r = await _call<Object?>(ch, method, args);
  if (r is Map) return r;
  throw PlatformProbeException(ProbeFailure.malformed, '$method: not a map');
}

Future<T?> _call<T>(MethodChannel ch, String method, [Object? args]) async {
  try {
    return await ch.invokeMethod<T>(method, args);
  } on MissingPluginException {
    throw PlatformProbeException(ProbeFailure.unavailable, '$method: no plugin');
  } on PlatformException catch (e) {
    throw PlatformProbeException(ProbeFailure.platformError, '$method: ${e.code}');
  }
}

int _posInt(Map<Object?, Object?> m, String key) {
  final v = m[key];
  if (v is int && v > 0) return v;
  throw PlatformProbeException(ProbeFailure.malformed, '$key missing or not a positive int');
}

String _str(Map<Object?, Object?> m, String key) {
  final v = m[key];
  if (v is String && v.trim().isNotEmpty) return v.trim();
  throw PlatformProbeException(ProbeFailure.malformed, '$key missing or empty');
}

String? _optStr(Map<Object?, Object?> m, String key) {
  final v = m[key];
  return v is String && v.trim().isNotEmpty ? v.trim() : null;
}

String? _deviceModel(String? manufacturer, String? model) {
  final parts = [manufacturer, model].whereType<String>().toList();
  return parts.isEmpty ? null : parts.join(' ');
}

class AndroidDeviceProbe implements DeviceProbe {
  AndroidDeviceProbe({MethodChannel? channel, this.minSdk = 33})
      : _ch = channel ?? const MethodChannel(platformChannelName);
  final MethodChannel _ch;

  /// Plan Q1 placeholder: Android 13+.
  final int minSdk;

  @override
  Future<DeviceInfo> readDeviceInfo() async {
    final m = await _callMap(_ch, 'deviceInfo');
    final ramBytes = _posInt(m, 'totalMemBytes');
    final sdk = _posInt(m, 'sdkInt');
    if (sdk < minSdk) {
      throw PlatformProbeException(ProbeFailure.unavailable, 'sdk $sdk < minSdk $minSdk');
    }
    final release = _str(m, 'release');

    // SoC: manufacturer + model if both are real, else the hardware string.
    final mfr = _optStr(m, 'socManufacturer');
    final model = _optStr(m, 'socModel');
    final hw = _optStr(m, 'hardware');
    bool known(String? s) => s != null && s.toLowerCase() != 'unknown';
    final String soc;
    if (known(mfr) && known(model)) {
      soc = '$mfr $model';
    } else if (known(model)) {
      soc = model!;
    } else if (known(hw)) {
      soc = hw!;
    } else {
      throw PlatformProbeException(ProbeFailure.malformed, 'soc unidentifiable');
    }

    final freeBytes = await AndroidFreeSpaceProvider(channel: _ch).freeBytes(Directory(''));
    return DeviceInfo(
      ramGb: ramBytes / 1e9,
      freeStorageGb: freeBytes / 1e9,
      soc: soc,
      osVersion: 'Android $release (SDK $sdk)',
      model: _deviceModel(_optStr(m, 'manufacturer'), _optStr(m, 'model')),
    );
  }
}

class AndroidConnectivityProbe implements ConnectivityProbe {
  AndroidConnectivityProbe({MethodChannel? channel})
      : _ch = channel ?? const MethodChannel(platformChannelName);
  final MethodChannel _ch;

  /// wifi only when the active network is Wi-Fi/Ethernet AND unmetered; a
  /// metered Wi-Fi (hotspot) counts as mobile. Unknown values throw.
  @override
  Future<NetworkType> current() async {
    final m = await _callMap(_ch, 'networkType');
    final t = m['transport'];
    if (t == 'none') return NetworkType.none;
    final metered = m['metered'];
    if (metered is! bool) {
      throw PlatformProbeException(ProbeFailure.malformed, 'metered missing');
    }
    switch (t) {
      case 'wifi':
      case 'ethernet':
        return metered ? NetworkType.mobile : NetworkType.wifi;
      case 'cellular':
        return NetworkType.mobile;
      case 'other':
        // Unknown transport: treat as the conservative (non-wifi) answer.
        return NetworkType.mobile;
    }
    throw PlatformProbeException(ProbeFailure.malformed, 'transport unknown: $t');
  }
}

class AndroidFreeSpaceProvider implements FreeSpaceProvider {
  AndroidFreeSpaceProvider({MethodChannel? channel})
      : _ch = channel ?? const MethodChannel(platformChannelName);
  final MethodChannel _ch;

  /// Free bytes on the volume holding [dir] (empty path = app files dir).
  @override
  Future<int> freeBytes(Directory dir) async {
    final v = await _call<Object?>(_ch, 'freeBytes', {'path': dir.path});
    if (v is int && v >= 0) return v;
    throw PlatformProbeException(ProbeFailure.malformed, 'freeBytes not a non-negative int');
  }
}

/// One thermal/battery reading. Fields the device does not report are null.
class ThermalSample {
  const ThermalSample({this.thermalStatus, this.batteryTempC, this.batteryPercent});
  final int? thermalStatus; // PowerManager.THERMAL_STATUS_* 0..6
  final double? batteryTempC;
  final double? batteryPercent;

  /// Shape consumed like Python `bench.sustained` sampler dicts.
  Map<String, Object?> toJson() => {
        'thermal_status': thermalStatus,
        'battery_temp_c': batteryTempC,
        'battery_percent': batteryPercent,
      };
}

class ThermalSampler {
  ThermalSampler({MethodChannel? channel})
      : _ch = channel ?? const MethodChannel(platformChannelName);
  final MethodChannel _ch;

  /// Throws if no field at all is usable (an all-null sample is a failure).
  Future<ThermalSample> sample() async {
    final m = await _callMap(_ch, 'thermal');
    final st = m['thermalStatus'];
    final status = st is int && st >= 0 && st <= 6 ? st : null;
    final t = m['batteryTempC'];
    final temp = t is num && t > -40 && t < 150 ? t.toDouble() : null;
    final p = m['batteryPercent'];
    final pct = p is num && p >= 0 && p <= 100 ? p.toDouble() : null;
    if (status == null && temp == null && pct == null) {
      throw PlatformProbeException(ProbeFailure.malformed, 'thermal: no valid field');
    }
    return ThermalSample(thermalStatus: status, batteryTempC: temp, batteryPercent: pct);
  }

  /// Process peak RSS (VmHWM) in bytes.
  Future<int> peakRssBytes() async {
    final v = await _call<Object?>(_ch, 'peakRssBytes');
    if (v is int && v > 0) return v;
    throw PlatformProbeException(ProbeFailure.malformed, 'peakRssBytes missing');
  }
}
