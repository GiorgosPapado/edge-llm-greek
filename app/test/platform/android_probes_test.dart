import 'dart:io';

import 'package:edge_llm_app/download/interfaces.dart';
import 'package:edge_llm_app/platform/android_probes.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  const ch = MethodChannel('test/platform');
  final messenger = TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;

  void mock(Object? Function(MethodCall) h) =>
      messenger.setMockMethodCallHandler(ch, (c) async => h(c));
  void mockThrow(Object e) =>
      messenger.setMockMethodCallHandler(ch, (c) async => throw e);

  tearDown(() => messenger.setMockMethodCallHandler(ch, null));

  Map<String, Object?> info({Map<String, Object?> over = const {}}) => {
        'totalMemBytes': 8000000000,
        'sdkInt': 34,
        'release': '14',
        'socManufacturer': 'Qualcomm',
        'socModel': 'SM8550',
        'hardware': 'qcom',
        ...over,
      };

  group('AndroidDeviceProbe', () {
    test('reads values (Greek/English/Greeklish soc strings pass through)', () async {
      for (final model in ['SM8550', 'Επεξεργαστής', 'Epexergastis']) {
        mock((c) => c.method == 'deviceInfo' ? info(over: {'socModel': model}) : 20000000000);
        final d = await AndroidDeviceProbe(channel: ch).readDeviceInfo();
        expect(d.ramGb, 8.0);
        expect(d.freeStorageGb, 20.0);
        expect(d.soc, 'Qualcomm $model');
        expect(d.osVersion, 'Android 14 (SDK 34)');
      }
    });

    test('falls back to hardware when soc unknown', () async {
      mock((c) => c.method == 'deviceInfo'
          ? info(over: {'socManufacturer': 'unknown', 'socModel': 'unknown'})
          : 1000000000);
      expect((await AndroidDeviceProbe(channel: ch).readDeviceInfo()).soc, 'qcom');
    });

    test('missing/odd values fail explicitly', () async {
      final bad = <Map<String, Object?>>[
        info(over: {'totalMemBytes': null}),
        info(over: {'totalMemBytes': 0}),
        info(over: {'totalMemBytes': '8000'}),
        info(over: {'sdkInt': null}),
        info(over: {'release': ''}),
        info(over: {'socManufacturer': null, 'socModel': 'unknown', 'hardware': 'unknown'}),
      ];
      for (final b in bad) {
        mock((c) => c.method == 'deviceInfo' ? b : 1000);
        await expectLater(AndroidDeviceProbe(channel: ch).readDeviceInfo(),
            throwsA(isA<PlatformProbeException>().having((e) => e.failure, 'f', ProbeFailure.malformed)),
            reason: '$b');
      }
    });

    test('sdk below minSdk is refused', () async {
      mock((c) => info(over: {'sdkInt': 32}));
      await expectLater(AndroidDeviceProbe(channel: ch).readDeviceInfo(),
          throwsA(isA<PlatformProbeException>()));
    });

    test('non-map result and missing plugin', () async {
      mock((c) => 'oops');
      await expectLater(AndroidDeviceProbe(channel: ch).readDeviceInfo(), throwsA(isA<PlatformProbeException>()));
      messenger.setMockMethodCallHandler(ch, null);
      await expectLater(
          AndroidDeviceProbe(channel: ch).readDeviceInfo(),
          throwsA(isA<PlatformProbeException>().having((e) => e.failure, 'f', ProbeFailure.unavailable)));
    });
  });

  group('AndroidConnectivityProbe', () {
    Future<NetworkType> run(Map<String, Object?> m) async {
      mock((c) => m);
      return AndroidConnectivityProbe(channel: ch).current();
    }

    test('mapping', () async {
      expect(await run({'transport': 'wifi', 'metered': false}), NetworkType.wifi);
      expect(await run({'transport': 'ethernet', 'metered': false}), NetworkType.wifi);
      expect(await run({'transport': 'wifi', 'metered': true}), NetworkType.mobile);
      expect(await run({'transport': 'cellular', 'metered': true}), NetworkType.mobile);
      expect(await run({'transport': 'other', 'metered': false}), NetworkType.mobile);
      expect(await run({'transport': 'none', 'metered': null}), NetworkType.none);
    });

    test('odd values throw', () async {
      await expectLater(run({'transport': 'wifi'}), throwsA(isA<PlatformProbeException>()));
      await expectLater(run({'transport': 'satellite', 'metered': false}), throwsA(isA<PlatformProbeException>()));
      await expectLater(run({}), throwsA(isA<PlatformProbeException>()));
    });
  });

  group('AndroidFreeSpaceProvider', () {
    test('passes path and returns bytes', () async {
      Object? args;
      mock((c) {
        args = c.arguments;
        return 12345;
      });
      expect(await AndroidFreeSpaceProvider(channel: ch).freeBytes(Directory('/data/models')), 12345);
      expect((args as Map)['path'], '/data/models');
    });

    test('null, string, negative, platform error fail', () async {
      for (final v in [null, '5', -1]) {
        mock((c) => v);
        await expectLater(AndroidFreeSpaceProvider(channel: ch).freeBytes(Directory('/x')),
            throwsA(isA<PlatformProbeException>()));
      }
      mockThrow(PlatformException(code: 'probe_failed'));
      await expectLater(
          AndroidFreeSpaceProvider(channel: ch).freeBytes(Directory('/x')),
          throwsA(isA<PlatformProbeException>().having((e) => e.failure, 'f', ProbeFailure.platformError)));
    });
  });

  group('ThermalSampler', () {
    test('valid sample and json shape', () async {
      mock((c) => {'thermalStatus': 2, 'batteryTempC': 37.5, 'batteryPercent': 80.0});
      final s = await ThermalSampler(channel: ch).sample();
      expect(s.toJson(), {'thermal_status': 2, 'battery_temp_c': 37.5, 'battery_percent': 80.0});
    });

    test('partial keeps nulls, never zeros; out-of-range dropped', () async {
      mock((c) => {'thermalStatus': 99, 'batteryTempC': null, 'batteryPercent': 55});
      final s = await ThermalSampler(channel: ch).sample();
      expect(s.thermalStatus, isNull);
      expect(s.batteryTempC, isNull);
      expect(s.batteryPercent, 55.0);
    });

    test('all-invalid throws', () async {
      mock((c) => {'thermalStatus': 'hot', 'batteryTempC': 900});
      await expectLater(ThermalSampler(channel: ch).sample(), throwsA(isA<PlatformProbeException>()));
    });

    test('peak rss', () async {
      mock((c) => 3000000000);
      expect(await ThermalSampler(channel: ch).peakRssBytes(), 3000000000);
      mock((c) => null);
      await expectLater(ThermalSampler(channel: ch).peakRssBytes(), throwsA(isA<PlatformProbeException>()));
    });
  });
}
