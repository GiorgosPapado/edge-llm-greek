import 'dart:math' as math;
import 'dart:typed_data';

/// Maps text to embedding vectors (injected; the model itself is not part of this library).
typedef Embedder = Future<List<List<double>>> Function(List<String> texts);

/// Exact cosine search over an fp32 or int8 matrix (row-major). Rows are unit length; int8 uses one scale per
/// row (scale = max|x| / 127), as written by the Python bundle. fp16 bundles are rejected, not guessed.
class DenseIndex {
  DenseIndex._(this.dtype, this.rows, this.dim, this._f32, this._i8, this._scales);

  final String dtype;
  final int rows;
  final int dim;
  final Float32List? _f32;
  final Int8List? _i8;
  final Float32List? _scales;

  static const supportedDtypes = ['fp32', 'int8'];

  factory DenseIndex.fp32(Float32List matrix, int dim) {
    _checkShape(matrix.length, dim);
    return DenseIndex._('fp32', matrix.length ~/ dim, dim, matrix, null, null);
  }

  factory DenseIndex.int8(Int8List matrix, Float32List scales, int dim) {
    _checkShape(matrix.length, dim);
    if (scales.length != matrix.length ~/ dim) throw ArgumentError('int8 matrix needs one scale per row');
    return DenseIndex._('int8', matrix.length ~/ dim, dim, null, matrix, scales);
  }

  /// Builds from raw vectors: L2-normalises rows, then optionally quantises (round half to even, like numpy rint).
  factory DenseIndex.fromVectors(List<List<double>> vectors, {String dtype = 'fp32'}) {
    if (!supportedDtypes.contains(dtype)) throw ArgumentError('dtype must be one of $supportedDtypes');
    final dim = vectors.isEmpty ? 0 : vectors.first.length;
    final unit = [for (final v in vectors) _unit(v)];
    if (dtype == 'fp32') {
      return DenseIndex.fp32(Float32List.fromList([for (final r in unit) ...r]), dim);
    }
    final q = Int8List(unit.length * dim);
    final scales = Float32List(unit.length);
    for (var i = 0; i < unit.length; i++) {
      final m = unit[i].fold<double>(0, (a, x) => math.max(a, x.abs()));
      final s = m == 0 ? 1.0 : Float32List.fromList([m / 127.0])[0];
      scales[i] = s;
      for (var j = 0; j < dim; j++) {
        q[i * dim + j] = _rint(unit[i][j] / s).clamp(-127, 127);
      }
    }
    return DenseIndex.int8(q, scales, dim);
  }

  static void _checkShape(int length, int dim) {
    if (dim <= 0 || length % dim != 0) throw ArgumentError('matrix length $length is not a multiple of dim $dim');
  }

  static List<double> _unit(List<double> v) {
    final n = math.sqrt(v.fold<double>(0, (a, x) => a + x * x));
    return n == 0 ? List<double>.from(v) : [for (final x in v) x / n];
  }

  static int _rint(double x) {
    final f = x.floorToDouble();
    final d = x - f;
    if (d < 0.5) return f.toInt();
    if (d > 0.5) return f.toInt() + 1;
    return f.toInt().isEven ? f.toInt() : f.toInt() + 1;
  }

  int get length => rows;

  /// Cosine similarity of every row with [query] (query is normalised here; a zero query gives zeros).
  List<double> similarities(List<double> query) {
    if (query.length != dim) throw ArgumentError('query dim ${query.length} != index dim $dim');
    final q = _unit(query);
    final out = List<double>.filled(rows, 0.0);
    for (var i = 0; i < rows; i++) {
      var sum = 0.0;
      final base = i * dim;
      if (dtype == 'fp32') {
        for (var j = 0; j < dim; j++) {
          sum += _f32![base + j] * q[j];
        }
      } else {
        for (var j = 0; j < dim; j++) {
          sum += _i8![base + j] * q[j];
        }
        sum *= _scales![i];
      }
      out[i] = sum;
    }
    return out;
  }

  /// Top-k (row, similarity), ties broken by lower row index.
  List<({int index, double score})> topK(List<double> query, [int k = 10]) {
    final s = similarities(query);
    final order = List<int>.generate(rows, (i) => i)
      ..sort((a, b) {
        final c = s[b].compareTo(s[a]);
        return c != 0 ? c : a.compareTo(b);
      });
    return [for (final i in order.take(k)) (index: i, score: s[i])];
  }

  Future<List<({int index, double score})>> search(String query, Embedder embedder, [int k = 10]) async {
    final v = await embedder([query]);
    return topK(v.first, k);
  }
}
