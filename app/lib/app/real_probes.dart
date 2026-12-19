import '../platform/android_probes.dart';
import 'services.dart';

/// Fake names that [withRealPlatformProbes] replaces with real Android probes.
const realPlatformProbeFakes = {'device probe', 'connectivity', 'free space'};

/// Returns [base] with the device probe, connectivity probe and free-space
/// provider replaced by the real Android implementations (`edge_llm/platform`
/// MethodChannel). Everything else stays as in [base]: the runtime, speed probe,
/// verifier, HTTP, embedder, index and catalog remain whatever [base] injected,
/// and their entries stay in `fakes`, so the DEMO banner keeps naming them.
///
/// Nothing here has run on a real phone yet. A probe failure surfaces as the
/// controller's `probe.failed` state; no value is ever defaulted.
AppServices withRealPlatformProbes(AppServices base, {AndroidDeviceProbe? device, AndroidConnectivityProbe? connectivity, AndroidFreeSpaceProvider? freeSpace}) {
  return AppServices(
    dataDir: base.dataDir,
    deviceProbe: device ?? AndroidDeviceProbe(),
    speedProbe: base.speedProbe,
    catalog: base.catalog,
    runtime: base.runtime,
    verifier: base.verifier,
    httpClient: base.httpClient,
    manifestUrl: base.manifestUrl,
    connectivity: connectivity ?? AndroidConnectivityProbe(),
    freeSpace: freeSpace ?? AndroidFreeSpaceProvider(),
    loadBundle: base.loadBundle,
    embedder: base.embedder,
    loadLicences: base.loadLicences,
    loadSmokeQuestions: base.loadSmokeQuestions,
    queryTransform: base.queryTransform,
    fakes: [for (final f in base.fakes) if (!realPlatformProbeFakes.contains(f)) f],
    bannerKey: base.bannerKey,
    wifiOnly: base.wifiOnly,
  );
}
