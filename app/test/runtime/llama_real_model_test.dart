@Tags(['model'])
library;

// Real llama.cpp on the desktop host (NOT a phone). Opt-in:
//   EDGE_LLM_TEST_GGUF=<path to Qwen3-0.6B-Q4_K_M.gguf> flutter test test/runtime/llama_real_model_test.dart -t model
// Skips with a reason when the variable is unset. `make test` needs no weights.
import 'dart:io';

import 'package:edge_llm_app/prompt/prompt_builder.dart';
import 'package:edge_llm_app/runtime/llama_runtime.dart';
import 'package:edge_llm_app/runtime/llm_runtime.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  final path = Platform.environment['EDGE_LLM_TEST_GGUF'];
  final skip = (path == null || !File(path).existsSync()) ? 'EDGE_LLM_TEST_GGUF not set or file missing' : null;

  test('real model: Greek grounded prompt streams, cancel works, probe measures', () async {
    final r = LlamaRuntime(modelPath: path!, threads: 4, contextSize: 2048, peakRss: () async => throw StateError('desktop'));
    await r.load(path);
    addTearDown(r.unload);
    final prompt = const PromptBuilder().build(
      question: 'Πότε ανθίζει η ελιά;',
      chunks: const [ContextChunk('Η ελιά ανθίζει τον Μάιο, ανάλογα με την περιοχή.')],
      chatTemplate: ChatTemplates.qwen3,
    );
    final sw = Stopwatch()..start();
    final pieces = await r.generate(GenerationRequest(prompt: prompt, maxTokens: 64)).toList();
    // ignore: avoid_print
    print('pieces=${pieces.length} secs=${sw.elapsedMilliseconds / 1000} load=${r.loadSeconds}\nANSWER: ${pieces.join()}');
    expect(pieces, isNotEmpty);
    expect(pieces.join().trim(), isNotEmpty);

    // cancel mid-stream ends normally, runtime is reusable
    var n = 0;
    await for (final _ in r.generate(GenerationRequest(prompt: prompt, maxTokens: 200))) {
      if (++n == 3) await r.cancel();
    }
    expect(n, lessThan(100));
    expect(r.state, RuntimeState.loaded);

    final res = await LlamaSpeedProbe(runtime: r).run(timeout: const Duration(seconds: 30));
    // ignore: avoid_print
    print('probe decodeTps=${res.decodeTps} loadSeconds=${res.loadSeconds}');
    expect(res.decodeTps, greaterThan(0));
  }, skip: skip, timeout: const Timeout(Duration(minutes: 5)));
}
