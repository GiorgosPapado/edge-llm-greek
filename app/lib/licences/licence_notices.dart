import 'dart:convert';

import 'package:flutter/services.dart' show rootBundle;

const String licencesAsset = 'assets/licences.json';

/// One register row as exported by tools/export_licences_for_app.py.
class LicenceNotice {
  LicenceNotice({
    required this.id,
    required this.name,
    required this.kind,
    required this.licenceId,
    required this.obligations,
    required this.status,
    required this.decision,
    this.verifiedOn,
    this.sourceUrl,
    this.verifier,
  });

  final String id;
  final String name;
  final String kind;

  /// As reported in the register; free text until verified.
  final String licenceId;
  final List<String> obligations;
  final String status;
  final String decision;
  final String? verifiedOn;
  final String? sourceUrl;
  final String? verifier;

  factory LicenceNotice.fromJson(Map<String, dynamic> j) => LicenceNotice(
        id: j['id'] as String,
        name: j['name'] as String,
        kind: j['kind'] as String,
        licenceId: j['licence_id'] as String,
        obligations: ((j['obligations'] ?? <dynamic>[]) as List).cast<String>(),
        status: (j['status'] ?? 'unverified') as String,
        decision: (j['decision'] ?? 'candidate') as String,
        verifiedOn: j['verified_on'] as String?,
        sourceUrl: j['source_url'] as String?,
        verifier: j['verifier'] as String?,
      );

  /// Verified only when the register says so AND carries a date. Anything
  /// else is shown as unverified, never silently upgraded.
  bool get isVerified => status == 'verified' && verifiedOn != null && verifiedOn!.isNotEmpty;

  bool get hasObligations => obligations.isNotEmpty;

  /// The Llama licences require the "Built with Llama" attribution.
  bool get requiresBuiltWithLlama =>
      obligations.any((o) => o.toLowerCase().contains('built with llama'));

  /// Status line for the screen.
  String get statusLabel => isVerified ? 'verified on $verifiedOn' : 'unverified (reported, not checked)';

  /// One-line text for the notices list.
  String get displayLine {
    final ob = hasObligations ? ' Obligations: ${obligations.join(', ')}.' : '';
    return '$name: $licenceId. $statusLabel.$ob';
  }
}

class LicenceNotices {
  LicenceNotices(this.rows);
  final List<LicenceNotice> rows;

  factory LicenceNotices.parse(String json) {
    final list = (jsonDecode(json) as Map<String, dynamic>)['rows'] as List;
    return LicenceNotices(list.cast<Map<String, dynamic>>().map(LicenceNotice.fromJson).toList());
  }

  static Future<LicenceNotices> loadAsset() async =>
      LicenceNotices.parse(await rootBundle.loadString(licencesAsset));

  /// Rows that impose attribution/notice obligations, excluding models the
  /// project has ruled out. Order follows the register.
  List<LicenceNotice> get obligationEntries =>
      rows.where((r) => r.hasObligations && r.decision != 'excluded').toList();

  /// True when a shipped "Built with Llama" notice is required by any
  /// obligation entry. Callers should pass only shipped rows in practice.
  bool get needsBuiltWithLlama => obligationEntries.any((r) => r.requiresBuiltWithLlama);

  int get unverifiedCount => rows.where((r) => !r.isVerified).length;
}
