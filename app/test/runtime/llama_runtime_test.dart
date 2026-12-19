import 'dart:async';

import 'package:edge_llm_app/runtime/llama_port.dart';
import 'package:edge_llm_app/runtime/llama_runtime.dart';
import 'package:edge_llm_app/runtime/llm_runtime.dart';
import 'package:flutter_test/flutter_test.dart';

LlamaRuntime make(FakeLlamaPort port, {Duration loadTimeout = const Duration(seconds: 5), Future<int> Function()? rss}) =>
    LlamaRuntime(
      modelPath: 'm.gguf',
      port: port,
      loadTimeout: loadTimeout,
      peakRss: rss ?? () async => 123456,
    );

Future<List<String>> collect(Stream<String> s) => s.toList();

void main() {
  test('load, stream Greek/English/Greeklish pieces, back to loaded', () async {
    final port = FakeLlamaPort(script: ['Καλη', 'μέρα', ' ', 'kalimera', ' hello']);
    final r = make(port);
    await r.load('m.gguf');
    expect(r.state, RuntimeState.loaded);
    expect(r.loadSeconds, isNotNull);
    final out = await collect(r.generate(const GenerationRequest(prompt: 'p')));
    expect(out.join(), 'Καλημέρα kalimera hello');
    expect(port.prompts, ['p']);
    expect(r.state, RuntimeState.loaded);
    expect(r.peakMemoryBytes, 123456);
  });

  test('stop strings of the request reach the port', () async {
    final port = FakeLlamaPort(script: ['a']);
    final r = make(port);
    await r.load('m.gguf');
    await collect(r.generate(const GenerationRequest(prompt: 'p', stop: ['<turn|>'])));
    await collect(r.generate(const GenerationRequest(prompt: 'p')));
    expect(port.stops, [
      ['<turn|>'],
      <String>[],
    ]);
  });

  test('maxTokens respected', () async {
    final r = make(FakeLlamaPort(script: ['a', 'b', 'c']));
    await r.load('m.gguf');
    expect(await collect(r.generate(const GenerationRequest(prompt: 'p', maxTokens: 2))), ['a', 'b']);
  });

  test('load failure is RuntimeFailure and stays unloaded', () async {
    final r = make(FakeLlamaPort(loadError: 'bad gguf'));
    await expectLater(r.load('m.gguf'), throwsA(isA<RuntimeFailure>().having((e) => e.message, 'm', 'bad gguf')));
    expect(r.state, RuntimeState.unloaded);
    await expectLater(collect(r.generate(const GenerationRequest(prompt: 'p'))), throwsA(isA<RuntimeFailure>()));
  });

  test('load timeout fails and frees the model afterwards', () async {
    final port = FakeLlamaPort(loadDelay: const Duration(milliseconds: 200));
    final r = make(port, loadTimeout: const Duration(milliseconds: 20));
    await expectLater(r.load('m.gguf'), throwsA(isA<RuntimeFailure>()));
    expect(r.state, RuntimeState.unloaded);
    await Future<void>.delayed(const Duration(milliseconds: 300));
    expect(port.disposeCount, 1);
    expect(port.loaded, isFalse);
  });

  test('double load and bad parameters', () async {
    final r = make(FakeLlamaPort());
    await r.load('m.gguf');
    await expectLater(r.load('m.gguf'), throwsA(isA<RuntimeFailure>()));
    final bad = LlamaRuntime(modelPath: 'm', threads: 0, port: FakeLlamaPort(), peakRss: () async => 1);
    await expectLater(bad.load('m'), throwsA(isA<RuntimeFailure>()));
  });

  test('cancel ends the stream normally without error', () async {
    final port = FakeLlamaPort(script: List.generate(50, (i) => 't$i'), pieceDelay: const Duration(milliseconds: 5));
    final r = make(port);
    await r.load('m.gguf');
    final got = <String>[];
    await for (final t in r.generate(const GenerationRequest(prompt: 'p'))) {
      got.add(t);
      if (got.length == 3) await r.cancel();
    }
    expect(got.length, lessThan(10));
    expect(port.last!.cancelled, isTrue);
    expect(r.state, RuntimeState.loaded);
    // can generate again afterwards
    expect(await collect(r.generate(const GenerationRequest(prompt: 'p', maxTokens: 1))), ['t0']);
  });

  test('consumer cancelling the subscription frees the runtime', () async {
    final port = FakeLlamaPort(script: List.generate(50, (i) => 't$i'), pieceDelay: const Duration(milliseconds: 5));
    final r = make(port);
    await r.load('m.gguf');
    await r.generate(const GenerationRequest(prompt: 'p')).first;
    expect(r.state, RuntimeState.loaded);
    expect(port.last!.cancelled, isTrue);
  });

  test('second generate while generating throws', () async {
    final r = make(FakeLlamaPort(script: ['a', 'b'], pieceDelay: const Duration(milliseconds: 20)));
    await r.load('m.gguf');
    final first = collect(r.generate(const GenerationRequest(prompt: 'p')));
    await Future<void>.delayed(const Duration(milliseconds: 5));
    await expectLater(collect(r.generate(const GenerationRequest(prompt: 'p'))), throwsA(isA<RuntimeFailure>()));
    expect((await first).length, 2);
  });

  test('generation failure surfaces as RuntimeFailure after partial output, runtime recovers', () async {
    final r = make(FakeLlamaPort(script: ['a'], generateError: 'decode failed'));
    await r.load('m.gguf');
    final got = <String>[];
    await expectLater(
      () async {
        await for (final t in r.generate(const GenerationRequest(prompt: 'p'))) {
          got.add(t);
        }
      }(),
      throwsA(isA<RuntimeFailure>().having((e) => e.message, 'm', 'decode failed')),
    );
    expect(got, ['a']);
    expect(r.state, RuntimeState.loaded);
  });

  test('unload mid-generation, then peak is 0 and state unloaded; unload twice is safe', () async {
    final port = FakeLlamaPort(script: List.generate(50, (i) => 't$i'), pieceDelay: const Duration(milliseconds: 5));
    final r = make(port);
    await r.load('m.gguf');
    final f = collect(r.generate(const GenerationRequest(prompt: 'p')));
    await Future<void>.delayed(const Duration(milliseconds: 20));
    await r.unload();
    await f;
    await r.unload();
    expect(r.state, RuntimeState.unloaded);
    expect(r.peakMemoryBytes, 0);
    expect(port.loaded, isFalse);
  });

  test('peak memory stays 0 (not faked) when the channel is missing', () async {
    final r = make(FakeLlamaPort(), rss: () async => throw StateError('no channel'));
    await r.load('m.gguf');
    expect(r.peakMemoryBytes, 0);
  });

  group('LlamaSpeedProbe', () {
    test('reports decode tps from real pieces and the measured load time', () async {
      final port = FakeLlamaPort(script: List.generate(30, (i) => 't$i'), pieceDelay: const Duration(milliseconds: 10));
      final r = make(port);
      await r.load('m.gguf');
      final res = await LlamaSpeedProbe(runtime: r, maxTokens: 30).run();
      // 10 ms/piece nominal -> ~100 tps; timers are coarse, so only a sane band is asserted.
      expect(res.decodeTps, inInclusiveRange(20, 120));
      expect(res.loadSeconds, r.loadSeconds);
      expect(r.state, RuntimeState.loaded);
    });

    test('unloaded runtime throws instead of returning a number', () async {
      final r = make(FakeLlamaPort());
      await expectLater(LlamaSpeedProbe(runtime: r).run(), throwsA(isA<RuntimeFailure>()));
    });

    test('too few pieces throws', () async {
      final r = make(FakeLlamaPort(script: ['a', 'b']));
      await r.load('m.gguf');
      await expectLater(LlamaSpeedProbe(runtime: r).run(), throwsA(isA<RuntimeFailure>()));
    });

    test('timeout cancels generation; enough pieces still gives a measured result', () async {
      final port = FakeLlamaPort(script: List.generate(500, (i) => 't$i'), pieceDelay: const Duration(milliseconds: 5));
      final r = make(port);
      await r.load('m.gguf');
      final res = await LlamaSpeedProbe(runtime: r, maxTokens: 500).run(timeout: const Duration(milliseconds: 300));
      expect(res.decodeTps, greaterThan(10));
      expect(port.last!.cancelled, isTrue);
      expect(r.state, RuntimeState.loaded);
    });
  });
}
