import 'package:edge_llm_app/runtime/fake_runtime.dart';
import 'package:edge_llm_app/runtime/llm_runtime.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  test('load, generate (Greek/English/Greeklish tokens), unload', () async {
    final rt = FakeRuntime(script: ['Γεια', ' σου', ' hello', ' kalimera']);
    await rt.load('m.gguf');
    expect(rt.state, RuntimeState.loaded);
    expect(rt.peakMemoryBytes, 1000000);
    final out = await rt
        .generate(const GenerationRequest(prompt: 'Τι;'))
        .toList();
    expect(out.join(), 'Γεια σου hello kalimera');
    expect(rt.state, RuntimeState.loaded);
    await rt.unload();
    expect(rt.state, RuntimeState.unloaded);
    expect(rt.peakMemoryBytes, 0);
    await rt.unload(); // idempotent
  });

  test('maxTokens limits output', () async {
    final rt = FakeRuntime();
    await rt.load('m');
    final out = await rt
        .generate(const GenerationRequest(prompt: 'x', maxTokens: 2))
        .toList();
    expect(out.length, 2);
  });

  test('cancel ends the stream normally with fewer tokens', () async {
    final rt = FakeRuntime(script: List.filled(50, 'a'));
    await rt.load('m');
    final got = <String>[];
    await for (final t in rt.generate(const GenerationRequest(prompt: 'x'))) {
      got.add(t);
      if (got.length == 3) await rt.cancel();
    }
    expect(got.length, 3);
    expect(rt.state, RuntimeState.loaded);
  });

  test('generate before load fails; failing load raises RuntimeFailure', () {
    expect(
      FakeRuntime().generate(const GenerationRequest(prompt: 'x')).toList(),
      throwsA(isA<RuntimeFailure>()),
    );
    expect(
      FakeRuntime(failLoad: true).load('missing'),
      throwsA(isA<RuntimeFailure>()),
    );
  });

  test('second concurrent generation is refused', () async {
    final rt = FakeRuntime();
    await rt.load('m');
    final first = rt.generate(const GenerationRequest(prompt: 'a')).toList();
    await Future<void>.delayed(Duration.zero);
    expect(
      rt.generate(const GenerationRequest(prompt: 'b')).toList(),
      throwsA(isA<RuntimeFailure>()),
    );
    await first;
  });
}
