/// Runtime abstraction: the rest of the app talks only to [LlmRuntime], so the
/// engine can be swapped (decision matrix in docs/plans/PLAN_edge-llm.md).
///
/// How the real engines would implement it (NOT written yet, no native code):
///
/// * llama.cpp via `dart:ffi`: `load` calls `llama_model_load_from_file` and
///   creates a context on a background isolate (never the UI isolate);
///   `generate` runs the decode loop in that isolate and forwards each piece
///   through a `SendPort`, which feeds the returned stream; `cancel` sets an
///   atomic flag the loop checks between tokens; `unload` frees context and
///   model; `peakMemoryBytes` reads process RSS (`/proc/self/status` VmHWM).
/// * LiteRT-LM via a platform channel: a Kotlin `MethodChannel` handles
///   `load`, `cancel`, `unload`, `peakMemory`; tokens arrive on an
///   `EventChannel` that backs the [Stream]. The channel contract carries the
///   same [GenerationRequest] fields.
///
/// Both must honour the same contract: one generation at a time, `cancel`
/// ends the stream normally (no error), and errors are [RuntimeFailure].
library;

/// Failure raised by any runtime implementation.
class RuntimeFailure implements Exception {
  RuntimeFailure(this.message);
  final String message;
  @override
  String toString() => 'RuntimeFailure: $message';
}

/// Parameters of one generation.
class GenerationRequest {
  const GenerationRequest({
    required this.prompt,
    this.maxTokens = 256,
    this.temperature = 0.0,
    this.stop = const [],
  });
  final String prompt;

  /// Extra stop strings (the template's turn terminator); empty = model EOS only.
  final List<String> stop;
  final int maxTokens;
  final double temperature;
}

enum RuntimeState { unloaded, loaded, generating }

abstract class LlmRuntime {
  RuntimeState get state;

  /// Loads the model file. Throws [RuntimeFailure] if it cannot.
  Future<void> load(String modelPath, {int contextTokens = 4096});

  /// Streams token pieces. The stream completes after the last token or after
  /// [cancel]. Throws [RuntimeFailure] when not loaded or already generating.
  Stream<String> generate(GenerationRequest request);

  /// Stops the running generation; a no-op when idle.
  Future<void> cancel();

  /// Frees the model. Safe to call when already unloaded.
  Future<void> unload();

  /// Peak resident memory in bytes since [load] (0 when unloaded).
  int get peakMemoryBytes;
}
