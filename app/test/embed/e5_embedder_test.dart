// E5Embedder behaviour with FakeOnnxSession (no native code, no weights): prefixes, mask-aware mean pooling,
// L2 normalisation, batching, failure paths, lazy loading, plus parity with the REAL int8 model's recorded hidden
// states (tests/fixtures/conformance/embedder_e5_small_int8.json, 40 Greek / English / Greeklish sentences, 1e-5).
import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:edge_llm_app/embed/e5_embedder.dart';
import 'package:edge_llm_app/embed/fake_onnx_session.dart';
import 'package:edge_llm_app/embed/onnx_session.dart';
import 'package:edge_llm_app/embed/tokenizer.dart';
import 'package:flutter_test/flutter_test.dart';

const _fixture = '../tests/fixtures/conformance/embedder_e5_small_int8.json';
const _assetPath = '../models/multilingual-e5-small/tokenizer.edgetok';

Float32List _f32(String b64) {
  final bytes = base64Decode(b64);
  return Float32List.view(Uint8List.fromList(bytes).buffer);
}

/// Hand-made tokenizer: one id per character code (a..z -> 1000+), `<s>`=0, `</s>`=2, pad=1.
List<TokenizerOutput> _charTokenize(List<String> texts, {int? maxLength}) {
  final rows = [
    for (final t in texts) [0, ...t.runes.map((r) => r), 2],
  ];
  final limit = maxLength ?? 512;
  final cut = [
    for (final r in rows)
      r.length > limit ? [...r.sublist(0, limit - 1), 2] : r,
  ];
  final w = cut.fold<int>(0, (a, r) => math.max(a, r.length));
  return [
    for (final r in cut)
      TokenizerOutput(
        [...r, ...List.filled(w - r.length, 1)],
        [...List.filled(r.length, 1), ...List.filled(w - r.length, 0)],
      ),
  ];
}

/// Hidden state of token id i = [i, 1, 0, ...] so pooled vectors are easy to predict.
Float32List _simpleHidden(List<int> ids, int hidden) {
  final out = Float32List(ids.length * hidden);
  for (var t = 0; t < ids.length; t++) {
    out[t * hidden] = ids[t].toDouble();
    out[t * hidden + 1] = 1;
  }
  return out;
}

E5Embedder _embedder(
  FakeOnnxSession s, {
  int hidden = 4,
  int batch = 8,
  Duration? timeout,
}) => E5Embedder(
  loadTokenizer: () async => _charTokenize,
  loadSession: () async => s,
  hiddenSize: hidden,
  batchSize: batch,
  timeout: timeout ?? const Duration(seconds: 5),
);

void main() {
  group('E5Embedder with a fake session', () {
    test('mean pools over the mask only, then L2 normalises', () async {
      final s = FakeOnnxSession(
        hiddenSize: 4,
        lookup: (ids) => _simpleHidden(ids, 4),
      );
      final e = _embedder(s);
      // 'a' vs 'longer text' so the batch is padded; pad positions hold 1000.0 and must not leak in.
      final out = await e.embedQueries(['a', 'longer text']);
      for (final v in out) {
        expect(
          math.sqrt(v.fold<double>(0, (a, x) => a + x * x)),
          closeTo(1, 1e-9),
        );
      }
      final ids = [0, ...'query: a'.runes, 2];
      final mean0 = ids.fold<int>(0, (a, x) => a + x) / ids.length;
      final n = math.sqrt(mean0 * mean0 + 1);
      expect(out[0][0], closeTo(mean0 / n, 1e-9));
      expect(out[0][1], closeTo(1 / n, 1e-9));
      expect(out[0][2], 0);
    });

    test(
      'query and passage roles add different prefixes; call is the query role',
      () async {
        final seen = <String>[];
        List<TokenizerOutput> spy(List<String> t, {int? maxLength}) {
          seen.addAll(t);
          return _charTokenize(t, maxLength: maxLength);
        }

        final s = FakeOnnxSession(
          hiddenSize: 4,
          lookup: (ids) => _simpleHidden(ids, 4),
        );
        final e = E5Embedder(
          loadTokenizer: () async => spy,
          loadSession: () async => s,
          hiddenSize: 4,
        );
        await e.embedQueries(['ελιά']);
        await e.embedPassages(['elia']);
        await e(['Pote?']);
        expect(seen, ['query: ελιά', 'passage: elia', 'query: Pote?']);
      },
    );

    test('batches by batchSize and keeps the order', () async {
      final s = FakeOnnxSession(
        hiddenSize: 4,
        lookup: (ids) => _simpleHidden(ids, 4),
      );
      final e = _embedder(s, batch: 2);
      final texts = ['a', 'bb', 'ccc', 'dddd', 'eeeee'];
      final all = await e.embedQueries(texts);
      expect(s.calls.map((c) => c.batch), [2, 2, 1]);
      for (var i = 0; i < texts.length; i++) {
        final solo = (await _embedder(
          FakeOnnxSession(
            hiddenSize: 4,
            lookup: (ids) => _simpleHidden(ids, 4),
          ),
        ).embedQueries([texts[i]]))[0];
        for (var d = 0; d < 4; d++) {
          expect(all[i][d], closeTo(solo[d], 1e-9), reason: 'row $i dim $d');
        }
      }
    });

    test('empty input returns empty without loading anything', () async {
      var loaded = 0;
      final e = E5Embedder(
        loadTokenizer: () async {
          loaded++;
          return _charTokenize;
        },
        loadSession: () async => FakeOnnxSession(
          hiddenSize: 4,
          lookup: (ids) => _simpleHidden(ids, 4),
        ),
        hiddenSize: 4,
      );
      expect(loaded, 0, reason: 'construction must not load');
      expect(await e.embedQueries([]), isEmpty);
      expect(loaded, 0);
    });

    test('a failed load surfaces as EmbedderException and is retried on the next call', () async {
      var tries = 0;
      final e = E5Embedder(
        loadTokenizer: () async => _charTokenize,
        loadSession: () async {
          if (tries++ == 0) throw const FileSystemException('no model');
          return FakeOnnxSession(
            hiddenSize: 4,
            lookup: (ids) => _simpleHidden(ids, 4),
          );
        },
        hiddenSize: 4,
      );
      await expectLater(
        e.embedQueries(['x']),
        throwsA(isA<EmbedderException>()),
      );
      expect((await e.embedQueries(['x'])).length, 1);
    });

    test('session failure, timeout, wrong hidden size, NaN and zero output all throw', () async {
      await expectLater(
        _embedder(
          FakeOnnxSession(
            hiddenSize: 4,
            lookup: (ids) => _simpleHidden(ids, 4),
            failWith: StateError('boom'),
          ),
        ).embedQueries(['x']),
        throwsA(
          isA<EmbedderException>().having(
            (e) => e.message,
            'message',
            contains('failed'),
          ),
        ),
      );
      await expectLater(
        _embedder(
          FakeOnnxSession(
            hiddenSize: 4,
            lookup: (ids) => _simpleHidden(ids, 4),
            delay: const Duration(milliseconds: 300),
          ),
          timeout: const Duration(milliseconds: 20),
        ).embedQueries(['x']),
        throwsA(
          isA<EmbedderException>().having(
            (e) => e.message,
            'message',
            contains('timed out'),
          ),
        ),
      );
      await expectLater(
        _embedder(
          FakeOnnxSession(
            hiddenSize: 5,
            lookup: (ids) => _simpleHidden(ids, 5),
          ),
        ).embedQueries(['x']),
        throwsA(
          isA<EmbedderException>().having(
            (e) => e.message,
            'message',
            contains('hidden size'),
          ),
        ),
      );
      await expectLater(
        _embedder(
          FakeOnnxSession(
            hiddenSize: 4,
            lookup: (ids) =>
                Float32List(ids.length * 4)
                  ..fillRange(0, ids.length * 4, double.nan),
          ),
        ).embedQueries(['x']),
        throwsA(isA<EmbedderException>()),
      );
      await expectLater(
        _embedder(
          FakeOnnxSession(
            hiddenSize: 4,
            lookup: (ids) => Float32List(ids.length * 4),
          ),
        ).embedQueries(['x']),
        throwsA(
          isA<EmbedderException>().having(
            (e) => e.message,
            'message',
            contains('zero'),
          ),
        ),
      );
    });

    test(
      'dispose releases the session, is idempotent, and later calls throw',
      () async {
        final s = FakeOnnxSession(
          hiddenSize: 4,
          lookup: (ids) => _simpleHidden(ids, 4),
        );
        final e = _embedder(s);
        await e.embedQueries(['x']);
        await e.dispose();
        await e.dispose();
        expect(s.disposed, isTrue);
        await expectLater(
          e.embedQueries(['x']),
          throwsA(isA<EmbedderException>()),
        );
      },
    );

    test('rejects bad construction arguments', () {
      FakeOnnxSession f() =>
          FakeOnnxSession(hiddenSize: 4, lookup: (ids) => Float32List(0));
      for (final bad in [
        () => E5Embedder(
          loadTokenizer: () async => _charTokenize,
          loadSession: () async => f(),
          batchSize: 0,
        ),
        () => E5Embedder(
          loadTokenizer: () async => _charTokenize,
          loadSession: () async => f(),
          maxLength: 513,
        ),
        () => E5Embedder(
          loadTokenizer: () async => _charTokenize,
          loadSession: () async => f(),
          hiddenSize: 0,
        ),
      ]) {
        expect(bad, throwsArgumentError);
      }
    });

    test('truncates to maxLength before the session sees it', () async {
      final s = FakeOnnxSession(
        hiddenSize: 4,
        lookup: (ids) => _simpleHidden(ids, 4),
      );
      final e = E5Embedder(
        loadTokenizer: () async => _charTokenize,
        loadSession: () async => s,
        hiddenSize: 4,
        maxLength: 16,
      );
      await e.embedQueries(['x' * 100]);
      expect(s.calls.single.seqLen, 16);
    });
  });

  group('conformance with the recorded real int8 hidden states', () {
    final file = File(_fixture);
    final fx = file.existsSync()
        ? jsonDecode(file.readAsStringSync()) as Map<String, dynamic>
        : null;
    final skip = fx == null ? 'fixture missing: $_fixture' : null;
    final rows = fx == null
        ? const <Map<String, dynamic>>[]
        : [for (final r in fx['rows'] as List) r as Map<String, dynamic>];
    const hs = 384;

    // The fake tokenizer returns the recorded ids for the recorded (already prefixed) text; the fake session returns
    // the recorded hidden states for those ids. So only the embedder's own logic is under test.
    Map<String, Map<String, dynamic>> byText() => {
      for (final r in rows) r['text'] as String: r,
    };
    Map<String, Map<String, dynamic>> byIds() => {
      for (final r in rows) (r['input_ids'] as List).join(','): r,
    };

    E5Embedder build({int batch = 8, FakeOnnxSession? session}) {
      final texts = byText();
      final ids = byIds();
      List<TokenizerOutput> tokenize(List<String> t, {int? maxLength}) {
        final rs = [
          for (final x in t) List<int>.from(texts[x]!['input_ids'] as List),
        ];
        final w = rs.fold<int>(0, (a, r) => math.max(a, r.length));
        return [
          for (final r in rs)
            TokenizerOutput(
              [...r, ...List.filled(w - r.length, 1)],
              [...List.filled(r.length, 1), ...List.filled(w - r.length, 0)],
            ),
        ];
      }

      final fake =
          session ??
          FakeOnnxSession(
            hiddenSize: hs,
            lookup: (i) => _f32(ids[i.join(',')]!['hidden'] as String),
          );
      return E5Embedder(
        loadTokenizer: () async => tokenize,
        loadSession: () async => fake,
        hiddenSize: hs,
        batchSize: batch,
      );
    }

    for (final batch in [1, 3, 40]) {
      test(
        'all ${rows.length} rows match the numpy pooling to 1e-5 (batch $batch)',
        () async {
          final e = build(batch: batch);
          for (final role in ['query', 'passage']) {
            final sel = [
              for (final r in rows)
                if (r['role'] == role) r,
            ];
            final prefix = role == 'query' ? e5QueryPrefix : e5PassagePrefix;
            // The recorded text already carries its prefix; the embedder adds it, so feed the unprefixed text.
            final plain = [
              for (final r in sel)
                (r['text'] as String).substring(prefix.length),
            ];
            final out = role == 'query'
                ? await e.embedQueries(plain)
                : await e.embedPassages(plain);
            expect(out.length, sel.length);
            for (var i = 0; i < sel.length; i++) {
              final want = _f32(sel[i]['embedding'] as String);
              for (var d = 0; d < hs; d++) {
                expect(
                  out[i][d],
                  closeTo(want[d], 1e-5),
                  reason: '${sel[i]['category']} ${sel[i]['text']} dim $d',
                );
              }
            }
          }
        },
      );
    }

    test('using the wrong role makes the tokenizer lookup fail (prefix handling is real)', () async {
      final e = build();
      final r = rows.firstWhere((r) => r['role'] == 'query');
      final plain = (r['text'] as String).substring(e5QueryPrefix.length);
      await expectLater(e.embedPassages([plain]), throwsA(anything));
    }, skip: skip);

    test(
      'with the real tokenizer asset the ids equal the recorded ids',
      () async {
        final asset = File(_assetPath);
        if (!asset.existsSync()) {
          markTestSkipped(
            'real tokenizer asset missing: run `python scripts/build_tokenizer_asset.py`',
          );
          return;
        }
        final tok = EdgeTokenizer.fromBytes(asset.readAsBytesSync());
        for (final r in rows) {
          final out = tok.encode(
            r['text'] as String,
            maxLength: fx!['meta']['max_tokens'] as int,
          );
          expect(
            out.ids,
            (r['input_ids'] as List).cast<int>(),
            reason: r['text'] as String,
          );
        }
      },
      skip: skip,
    );
  }, skip: File(_fixture).existsSync() ? null : 'fixture missing: $_fixture');
}
