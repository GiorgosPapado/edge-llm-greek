import 'llm_runtime.dart';

/// Deterministic in-memory runtime for tests. Emits [script] tokens, one per
/// event-loop turn (so `cancel` can interleave). Peak memory is a fixed fake.
class FakeRuntime implements LlmRuntime {
  FakeRuntime({
    this.script = const ['Καλη', 'μέρα', ' ', 'kalimera'],
    this.fakePeakBytes = 1000000,
    this.failLoad = false,
  });

  final List<String> script;
  final int fakePeakBytes;
  final bool failLoad;

  RuntimeState _state = RuntimeState.unloaded;
  bool _cancelled = false;
  int _peak = 0;
  int loadCount = 0;

  @override
  RuntimeState get state => _state;

  @override
  int get peakMemoryBytes => _peak;

  @override
  Future<void> load(String modelPath, {int contextTokens = 4096}) async {
    if (failLoad) throw RuntimeFailure('cannot load $modelPath');
    if (_state != RuntimeState.unloaded) {
      throw RuntimeFailure('already loaded');
    }
    loadCount++;
    _peak = fakePeakBytes;
    _state = RuntimeState.loaded;
  }

  @override
  Stream<String> generate(GenerationRequest request) async* {
    if (_state == RuntimeState.unloaded) throw RuntimeFailure('not loaded');
    if (_state == RuntimeState.generating) {
      throw RuntimeFailure('already generating');
    }
    _state = RuntimeState.generating;
    _cancelled = false;
    try {
      var n = 0;
      for (final t in script) {
        if (n >= request.maxTokens) break;
        await Future<void>.delayed(Duration.zero);
        if (_cancelled) break;
        yield t;
        n++;
      }
    } finally {
      if (_state == RuntimeState.generating) _state = RuntimeState.loaded;
    }
  }

  @override
  Future<void> cancel() async {
    if (_state == RuntimeState.generating) _cancelled = true;
  }

  @override
  Future<void> unload() async {
    _cancelled = true;
    _state = RuntimeState.unloaded;
    _peak = 0;
  }
}
