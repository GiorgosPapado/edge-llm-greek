import 'dart:convert';
import 'dart:io';

import 'package:edge_llm_app/licences/licence_notices.dart';
import 'package:flutter_test/flutter_test.dart';

String rows(List<Map<String, dynamic>> r) => jsonEncode({'rows': r});

void main() {
  final sample = rows([
    {
      'id': 'llama',
      'name': 'Llama 3.2 1B / 3B',
      'kind': 'llm',
      'licence_id': 'Llama 3.2 Community Licence (reported)',
      'obligations': ['attribution', 'Built with Llama'],
      'status': 'unverified',
      'decision': 'candidate',
    },
    {
      'id': 'mit',
      'name': 'Fake MIT runtime',
      'kind': 'runtime',
      'licence_id': 'MIT',
      'obligations': ['notice'],
      'status': 'verified',
      'verified_on': '2026-11-01',
      'source_url': 'https://example.org/LICENSE',
      'verifier': 'someone',
    },
    // verified without a date must NOT be shown as verified
    {
      'id': 'nodate',
      'name': 'Undated',
      'kind': 'llm',
      'licence_id': 'X',
      'obligations': ['notice'],
      'status': 'verified',
    },
    {'id': 'none', 'name': 'No obligations', 'kind': 'llm', 'licence_id': 'Apache-2.0 (reported)'},
    {
      'id': 'nc',
      'name': 'Excluded',
      'kind': 'llm',
      'licence_id': 'CC-BY-NC',
      'obligations': ['attribution'],
      'decision': 'excluded',
    },
  ]);

  test('unverified is shown as unverified, verified needs a date', () {
    final n = LicenceNotices.parse(sample);
    final byId = {for (final r in n.rows) r.id: r};
    expect(byId['llama']!.isVerified, isFalse);
    expect(byId['llama']!.displayLine, contains('unverified'));
    expect(byId['mit']!.isVerified, isTrue);
    expect(byId['mit']!.displayLine, contains('verified on 2026-11-01'));
    expect(byId['nodate']!.isVerified, isFalse);
    expect(byId['nodate']!.statusLabel, contains('unverified'));
    expect(n.unverifiedCount, 4);
  });

  test('lists obligations, skips excluded and obligation-free rows', () {
    final n = LicenceNotices.parse(sample);
    expect(n.obligationEntries.map((r) => r.id), ['llama', 'mit', 'nodate']);
    expect(n.needsBuiltWithLlama, isTrue);
    expect(n.obligationEntries.first.displayLine, contains('Built with Llama'));
  });

  test('Greek, English and Greeklish names survive parsing', () {
    final n = LicenceNotices.parse(rows([
      for (final name in ['Μοντέλο Γεωργίας', 'Farm model', 'Montelo Georgias'])
        {'id': name, 'name': name, 'kind': 'llm', 'licence_id': 'Apache-2.0', 'obligations': ['notice']},
    ]));
    expect(n.obligationEntries.map((r) => r.name), ['Μοντέλο Γεωργίας', 'Farm model', 'Montelo Georgias']);
  });

  test('the exported asset parses and every row is unverified today', () {
    final n = LicenceNotices.parse(File('assets/licences.json').readAsStringSync());
    expect(n.rows, isNotEmpty);
    expect(n.rows.every((r) => r.isVerified == (r.status == 'verified' && r.verifiedOn != null)), isTrue);
    expect(n.rows.any((r) => r.sourceUrl != null && r.sourceUrl!.startsWith('PLACEHOLDER')), isFalse);
  });
}
