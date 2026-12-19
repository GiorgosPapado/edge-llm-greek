// Composition of real Android probes over the demo services, driven through a
// MOCKED MethodChannel. Needs no phone and measures nothing: it pins that the
// three probes are swapped, everything else stays fake and named in the banner,
// and a probe failure ends in the controller's failed state (no default value).
// Run: flutter test test/app/real_probes_test.dart
import 'dart:io';

import 'package:edge_llm_app/app/app_controller.dart';
import 'package:edge_llm_app/app/demo.dart';
import 'package:edge_llm_app/app/real_probes.dart';
import 'package:edge_llm_app/app/services.dart';
import 'package:edge_llm_app/platform/android_probes.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  const ch = MethodChannel('test/real_probes');
  final messenger = TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
  late Directory dir;

  setUp(() => dir = Directory.systemTemp.createTempSync('edge_llm_real_'));
  tearDown(() {
    messenger.setMockMethodCallHandler(ch, null);
    dir.deleteSync(recursive: true);
  });

  void mock(Object? Function(MethodCall) h) => messenger.setMockMethodCallHandler(ch, (c) async => h(c));

  Object? phone(MethodCall c, {int sdk = 34}) {
    switch (c.method) {
      case 'deviceInfo':
        return {
          'totalMemBytes': 8000000000,
          'sdkInt': sdk,
          'release': '14',
          'socManufacturer': 'Qualcomm',
          'socModel': 'SM8550',
          'hardware': 'qcom',
        };
      case 'freeBytes':
        return 20000000000;
      case 'networkType':
        return {'transport': 'wifi', 'metered': false};
    }
    return null;
  }

  AppServices real() => withRealPlatformProbes(
        demoServices(dir),
        device: AndroidDeviceProbe(channel: ch),
        connectivity: AndroidConnectivityProbe(channel: ch),
        freeSpace: AndroidFreeSpaceProvider(channel: ch),
      );

  test('swaps exactly the three probes; the other fakes stay named', () {
    final base = demoServices(dir);
    final s = real();
    expect(s.deviceProbe, isA<AndroidDeviceProbe>());
    expect(s.connectivity, isA<AndroidConnectivityProbe>());
    expect(s.freeSpace, isA<AndroidFreeSpaceProvider>());
    for (final gone in ['device probe', 'connectivity', 'free space']) {
      expect(s.fakes, isNot(contains(gone)), reason: '$gone is real now');
    }
    expect(s.fakes, equals([for (final f in base.fakes) if (!realPlatformProbeFakes.contains(f)) f]));
    expect(s.fakes, containsAll(['runtime', 'manifest verifier', 'embedder', 'index bundle', 'model catalog', 'speed probe']));
    expect(s.isDemo, isTrue, reason: 'the DEMO banner must stay while any fake remains');
    expect(s.wifiOnly, base.wifiOnly);
  });

  test('device info comes from the channel, not from a default', () async {
    mock(phone);
    final d = await real().deviceProbe.readDeviceInfo();
    expect(d.ramGb, 8.0);
    expect(d.soc, 'Qualcomm SM8550');
    expect(d.osVersion, 'Android 14 (SDK 34)');
  });

  test('a phone below minSdk ends in the failed state with probe.failed', () async {
    mock((c) => phone(c, sdk: 30));
    final c = AppController(real());
    await c.start();
    await c.acceptOnboarding();
    await c.probeDevice();
    expect(c.phase, AppPhase.failed);
    expect(c.failureKey, 'probe.failed');
  });

  test('a missing platform implementation fails the probe instead of faking numbers', () async {
    // No handler registered: MissingPluginException -> PlatformProbeException.
    final c = AppController(real());
    await c.start();
    await c.acceptOnboarding();
    await c.probeDevice();
    expect(c.phase, AppPhase.failed);
    expect(c.failureKey, 'probe.failed');
  });
}
