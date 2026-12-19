/// Small seam between [LlamaRuntime] and the llama.cpp binding, so unit tests
/// run with [FakeLlamaPort] and need no native library.
///
/// The real implementation is [LlamadartPort] (package `llamadart`, pinned in
/// pubspec.yaml), which loads the model and decodes on a background isolate.
library;

import 'dart:async';

import 'package:llamadart/llamadart.dart' as ld;

/// Error from the binding. [LlamaRuntime] maps it to `RuntimeFailure`.
class LlamaPortException implements Exception {
  LlamaPortException(this.message);
  final String message;
  @override
  String toString() => 'LlamaPortException: $message';
}

/// One running generation.
abstract class LlamaGeneration {
  /// Token pieces, one per token where the binding allows it. Errors are NOT
  /// delivered here: they come from [done].
  Stream<String> get pieces;

  /// Asks the decode loop to stop. Safe to repeat and after completion.
  void cancel();

  /// Completes after cleanup. Throws [LlamaPortException] if generation failed;
  /// completes normally when it finished or was cancelled.
  Future<void> get done;
}

abstract class LlamaPort {
  /// Loads [modelPath]. Throws [LlamaPortException].
  Future<void> load({required String modelPath, required int contextSize, required int threads});

  /// Starts decoding [prompt] (already rendered with a chat template).
  LlamaGeneration start({
    required String prompt,
    required int maxTokens,
    required double temperature,
    List<String> stopSequences = const [],
  });

  /// Frees model and context. Safe to repeat.
  Future<void> dispose();
}

/// llama.cpp through the `llamadart` package, CPU only (no GPU offload: Android
/// GPU paths are experimental and the plan measures CPU first).
class LlamadartPort implements LlamaPort {
  ld.LlamaEngine? _engine;

  @override
  Future<void> load({required String modelPath, required int contextSize, required int threads}) async {
    await dispose();
    final engine = ld.LlamaEngine(ld.LlamaBackend());
    try {
      await engine.setModel(
        ld.LlamaModel(ld.ModelSource.path(modelPath)),
        params: ld.ModelParams(
          contextSize: contextSize,
          numberOfThreads: threads,
          numberOfThreadsBatch: threads,
          device: ld.ComputeDevice.cpu,
          gpuLayers: 0,
        ),
      );
    } on ld.LlamaException catch (e) {
      await engine.dispose();
      throw LlamaPortException('load failed: $e');
    } on Object {
      await engine.dispose();
      rethrow;
    }
    _engine = engine;
  }

  @override
  LlamaGeneration start({
    required String prompt,
    required int maxTokens,
    required double temperature,
    List<String> stopSequences = const [],
  }) {
    final engine = _engine;
    if (engine == null) throw LlamaPortException('not loaded');
    final task = engine.generateTask(
      prompt,
      params: ld.GenerationParams(
        maxTokens: maxTokens,
        temp: temperature,
        stopSequences: stopSequences,
        penalty: 1.0, // no repetition penalty: answers must be able to copy context words
        streamBatchTokenThreshold: 1,
        streamBatchByteThreshold: 1,
      ),
    );
    return _LlamadartGeneration(task);
  }

  @override
  Future<void> dispose() async {
    final e = _engine;
    _engine = null;
    if (e != null) await e.dispose();
  }
}

class _LlamadartGeneration implements LlamaGeneration {
  _LlamadartGeneration(this._task);
  final ld.TextGenerationTask _task;

  @override
  Stream<String> get pieces => _task.events;

  @override
  void cancel() => _task.cancel();

  @override
  Future<void> get done async {
    final c = await _task.done;
    final err = c.error;
    if (err != null) throw LlamaPortException('$err');
  }
}

/// Deterministic port for tests.
class FakeLlamaPort implements LlamaPort {
  FakeLlamaPort({
    this.script = const ['Καλη', 'μέρα'],
    this.loadError,
    this.generateError,
    this.loadDelay = Duration.zero,
    this.pieceDelay = Duration.zero,
  });

  final List<String> script;
  final String? loadError;

  /// If set, generation emits the script and then fails with this message.
  final String? generateError;
  final Duration loadDelay;
  final Duration pieceDelay;

  bool loaded = false;
  int disposeCount = 0;
  final List<String> prompts = [];
  final List<List<String>> stops = [];
  FakeGeneration? last;

  @override
  Future<void> load({required String modelPath, required int contextSize, required int threads}) async {
    if (loadDelay > Duration.zero) await Future<void>.delayed(loadDelay);
    if (loadError != null) throw LlamaPortException(loadError!);
    loaded = true;
  }

  @override
  LlamaGeneration start({
    required String prompt,
    required int maxTokens,
    required double temperature,
    List<String> stopSequences = const [],
  }) {
    if (!loaded) throw LlamaPortException('not loaded');
    prompts.add(prompt);
    stops.add(stopSequences);
    return last = FakeGeneration(script.take(maxTokens).toList(), generateError, pieceDelay);
  }

  @override
  Future<void> dispose() async {
    loaded = false;
    disposeCount++;
  }
}

class FakeGeneration implements LlamaGeneration {
  FakeGeneration(this._script, this._error, this._delay) {
    _run();
  }
  final List<String> _script;
  final String? _error;
  final Duration _delay;
  final _controller = StreamController<String>();
  final _done = Completer<void>();
  bool cancelled = false;

  Future<void> _run() async {
    for (final p in _script) {
      await Future<void>.delayed(_delay);
      if (cancelled) break;
      _controller.add(p);
    }
    await _controller.close();
    if (_error != null && !cancelled) {
      _done.completeError(LlamaPortException(_error));
    } else {
      _done.complete();
    }
  }

  @override
  Stream<String> get pieces => _controller.stream;

  @override
  void cancel() => cancelled = true;

  @override
  Future<void> get done => _done.future;
}
