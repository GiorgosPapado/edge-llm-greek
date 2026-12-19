/// [LlmRuntime] on llama.cpp (GGUF), CPU, Android arm64 first.
///
/// Native work (model load, decode) runs on the binding's own background
/// isolate, never on the UI isolate. Nothing here fabricates output: every
/// failure is a [RuntimeFailure]. Peak memory comes from the platform channel
/// (`peakRssBytes`, VmHWM); where that channel does not exist (desktop, tests)
/// it stays 0, which means "not measured".
///
/// NOT yet run on a phone.
library;

import 'dart:async';

import '../device/device_info.dart';
import '../platform/android_probes.dart';
import 'llama_port.dart';
import 'llm_runtime.dart';

/// Defaults of the llama runtime; the real composition and the speed-probe metadata read these same values.
const int defaultLlamaThreads = 4;
const int defaultLlamaContextSize = 4096;

class LlamaRuntime implements LlmRuntime {
  LlamaRuntime({
    required this.modelPath,
    this.threads = defaultLlamaThreads,
    this.contextSize = defaultLlamaContextSize,
    this.loadTimeout = const Duration(seconds: 120),
    LlamaPort? port,
    Future<int> Function()? peakRss,
  })  : _port = port ?? LlamadartPort(),
        _peakRss = peakRss ?? ThermalSampler().peakRssBytes;

  final String modelPath;
  final int threads;
  final int contextSize;

  /// A load that takes longer fails with [RuntimeFailure] and frees the model.
  final Duration loadTimeout;

  final LlamaPort _port;
  final Future<int> Function() _peakRss;

  RuntimeState _state = RuntimeState.unloaded;
  bool _loading = false;
  int _peak = 0;
  double? _loadSeconds;
  LlamaGeneration? _current;
  bool _cancelRequested = false;

  @override
  RuntimeState get state => _state;

  @override
  int get peakMemoryBytes => _peak;

  /// Wall-clock seconds of the last successful [load] (null before one).
  double? get loadSeconds => _loadSeconds;

  Future<void> _sampleMemory() async {
    try {
      final v = await _peakRss();
      if (v > _peak) _peak = v;
    } on Object {
      // No channel (desktop/tests) or unreadable: leave the value, never invent one.
    }
  }

  /// Loads the model. [modelPath] overrides the constructor path when it is
  /// non-empty; [contextTokens] overrides [contextSize] only when it differs
  /// from the interface default (4096).
  @override
  Future<void> load(String modelPath, {int contextTokens = 4096}) async {
    if (_state != RuntimeState.unloaded || _loading) throw RuntimeFailure('already loaded');
    final path = modelPath.isEmpty ? this.modelPath : modelPath;
    final ctx = contextTokens != 4096 ? contextTokens : contextSize;
    if (path.isEmpty) throw RuntimeFailure('no model path');
    if (ctx < 256) throw RuntimeFailure('contextSize $ctx too small');
    if (threads < 1) throw RuntimeFailure('threads must be >= 1');
    _loading = true;
    final sw = Stopwatch()..start();
    final loadFuture = _port.load(modelPath: path, contextSize: ctx, threads: threads);
    try {
      await loadFuture.timeout(loadTimeout);
    } on TimeoutException {
      // The native load cannot be interrupted: free the model as soon as it returns.
      unawaited(loadFuture.then<void>((_) => _port.dispose(), onError: (Object _) {}));
      throw RuntimeFailure('load timed out after ${loadTimeout.inSeconds}s');
    } on LlamaPortException catch (e) {
      throw RuntimeFailure(e.message);
    } on Object catch (e) {
      throw RuntimeFailure('load failed: $e');
    } finally {
      _loading = false;
    }
    _loadSeconds = sw.elapsedMicroseconds / 1e6;
    _peak = 0;
    _state = RuntimeState.loaded;
    await _sampleMemory();
  }

  @override
  Stream<String> generate(GenerationRequest request) async* {
    if (_state == RuntimeState.unloaded) throw RuntimeFailure('not loaded');
    if (_state == RuntimeState.generating) throw RuntimeFailure('already generating');
    _state = RuntimeState.generating;
    _cancelRequested = false;
    LlamaGeneration? gen;
    try {
      try {
        gen = _port.start(
          prompt: request.prompt,
          maxTokens: request.maxTokens,
          temperature: request.temperature,
          stopSequences: request.stop,
        );
      } on LlamaPortException catch (e) {
        throw RuntimeFailure(e.message);
      }
      _current = gen;
      var n = 0;
      await for (final piece in gen.pieces) {
        if (_cancelRequested) break;
        if (piece.isEmpty) continue;
        yield piece;
        if (++n % 16 == 0) unawaited(_sampleMemory());
      }
      try {
        await gen.done;
      } on LlamaPortException catch (e) {
        if (!_cancelRequested) throw RuntimeFailure(e.message);
      }
    } finally {
      // Also runs when the consumer cancels its subscription mid-stream.
      gen?.cancel();
      _current = null;
      if (_state == RuntimeState.generating) _state = RuntimeState.loaded;
      if (gen != null) {
        try {
          await gen.done;
        } on Object {
          // already reported above, or cancelled
        }
        await _sampleMemory();
      }
    }
  }

  @override
  Future<void> cancel() async {
    if (_state != RuntimeState.generating) return;
    _cancelRequested = true;
    _current?.cancel();
  }

  @override
  Future<void> unload() async {
    _cancelRequested = true;
    _current?.cancel();
    // Wait for the decode loop to leave before freeing the context under it.
    final g = _current;
    if (g != null) {
      try {
        await g.done.timeout(const Duration(seconds: 10));
      } on Object {
        // free anyway
      }
    }
    _state = RuntimeState.unloaded;
    _peak = 0;
    await _port.dispose();
  }
}

/// Fixed probe prompt and decode cap (recorded in the speed-probe result file).
const String defaultSpeedProbePrompt = 'Η ελιά είναι δέντρο που καλλιεργείται στη Μεσόγειο. Η καλλιέργεια της ελιάς ξεκινά';
const int defaultSpeedProbeMaxTokens = 48;

/// Real decode micro-probe: decodes a short fixed prompt on a loaded
/// [LlamaRuntime] and reports tokens per second of the DECODE phase only
/// (first piece to last piece, so prefill is excluded). Pieces are counted as
/// tokens; the binding emits one piece per token, so a multi-byte token split
/// across pieces can make the count differ by a few percent.
///
/// It runs seconds, so it does not see thermal throttling (plan P6).
class LlamaSpeedProbe implements SpeedProbe {
  LlamaSpeedProbe({
    required this.runtime,
    this.maxTokens = defaultSpeedProbeMaxTokens,
    this.minTokens = 8,
    this.prompt = defaultSpeedProbePrompt,
  });

  /// Must be loaded by the caller (the probe times decode, and takes
  /// `loadSeconds` from the runtime's own measured load).
  final LlamaRuntime runtime;
  final int maxTokens;

  /// Fewer decoded pieces than this is a failure, not a (noisy) number.
  final int minTokens;
  final String prompt;

  @override
  Future<SpeedProbeResult> run({Duration timeout = const Duration(seconds: 10)}) async {
    final load = runtime.loadSeconds;
    if (runtime.state != RuntimeState.loaded || load == null) {
      throw RuntimeFailure('speed probe needs a loaded model');
    }
    final clock = Stopwatch()..start();
    Duration? first;
    Duration? last;
    var n = 0;
    final stream = runtime.generate(GenerationRequest(prompt: prompt, maxTokens: maxTokens));
    final done = Completer<void>();
    final sub = stream.listen(
      (_) {
        first ??= clock.elapsed;
        last = clock.elapsed;
        n++;
      },
      onError: (Object e, StackTrace s) {
        if (!done.isCompleted) done.completeError(e, s);
      },
      onDone: () {
        if (!done.isCompleted) done.complete();
      },
    );
    try {
      await done.future.timeout(timeout);
    } on TimeoutException {
      await runtime.cancel();
    } finally {
      await sub.cancel();
    }
    final f = first;
    final l = last;
    if (f == null || l == null || n < minTokens) {
      throw RuntimeFailure('speed probe decoded only $n pieces (need $minTokens)');
    }
    final seconds = (l - f).inMicroseconds / 1e6;
    if (seconds <= 0) throw RuntimeFailure('speed probe: zero decode time');
    return SpeedProbeResult(decodeTps: (n - 1) / seconds, loadSeconds: load);
  }
}
