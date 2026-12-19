// Retrieval variants from the Greeklish engine: Greek and English stay exactly as typed, Greeklish is transliterated
// with the original kept as a second variant. Greek, English and Greeklish cases. Needs nothing external.
import 'package:edge_llm_app/text/greeklish.dart';
import 'package:edge_llm_app/text/query_transform.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  final vocab = Vocabulary.fromTexts([
    'Ο δάκος της ελιάς προσβάλλει τους καρπούς το καλοκαίρι.',
    'Το σιτάρι σπέρνεται τον Νοέμβριο.',
  ]);
  final transform = greeklishQueryTransform(vocab);

  test('Greek question is retrieved exactly as typed', () async {
    expect(await transform('Ποιος ο δάκος της ελιάς;'), ['Ποιος ο δάκος της ελιάς;']);
  });

  test('English question is retrieved exactly as typed', () async {
    expect(await transform('How to control the olive fly?'), ['How to control the olive fly?']);
  });

  test('Greeklish is transliterated with accented corpus forms, original kept as the second variant', () async {
    final v = await transform('dakos tis elias');
    expect(v.first, 'δάκος της ελιάς');
    expect(v.last, 'dakos tis elias');
  });

  test('uppercase and visual Greeklish', () async {
    expect((await transform('DAKOS TIS ELIAS')).first, 'δάκος της ελιάς');
    expect((await transform('sitari 3lias')).first, contains('σιτάρι'));
  });

  test('empty and blank input give no variant (the pipeline then falls back to the question)', () async {
    expect(await transform(''), isEmpty);
    expect(await transform('  	 '), isEmpty);
  });
}
