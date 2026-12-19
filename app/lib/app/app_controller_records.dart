part of 'app_controller.dart';

/// Result-file records (speed probe, smoke test) and their writer. Part of [AppController].
extension AppControllerRecords on AppController {
  Map<String, Object?> _deviceRecord(DeviceInfo? dev) => {
        'model': dev?.model,
        'ram_gb': dev?.ramGb,
        'free_storage_gb': dev?.freeStorageGb,
        'soc': dev?.soc,
        'os': dev?.osVersion,
        'specs_note': 'as read from the OS by the app, not verified against vendor specs',
      };

  /// Identity of the installed model for result files: id, file, size, quant, and sha256/revision from the signed
  /// manifest entry (null when that cannot be read; said, not invented).
  Future<Map<String, Object?>> _modelRecord() async {
    final file = await _slots.activeFile();
    String? sha;
    String? shaSource;
    String? quant;
    String? revision;
    try {
      for (final c in services.catalog.candidates) {
        if (c.id == installedModelId) {
          quant = c.quant;
          final e = await _fetchEntry(c);
          if (file != null && e.name == file.uri.pathSegments.last) {
            sha = e.sha256;
            shaSource = 'signed manifest entry; the file was checked against it when installed';
            revision = modelRevisionFromUrl(e.url);
          }
        }
      }
    } on Object {
      sha = null;
    }
    return {
      'id': installedModelId,
      'file': file?.uri.pathSegments.last,
      'size_bytes': installedModelBytes,
      'sha256': sha,
      'sha256_source': shaSource ?? 'unavailable',
      'quant': quant,
      'model_revision': revision,
      'model_revision_note': revision == null
          ? 'no commit-pinned /resolve/<sha>/ in the manifest URL (or the manifest was unreadable)'
          : 'commit sha parsed from the signed manifest URL',
    };
  }

  Map<String, Object?> _runtimeRecord() {
    final meta = services.runtimeMeta;
    return {
      'name_version': meta['runtime'],
      'threads': meta['threads'],
      'ctx': meta['ctx'],
      'max_tokens': meta['max_tokens'],
    };
  }

  Future<Map<String, Object?>> _probeRecord(
    SpeedProbeResult r,
    DeviceInfo? dev,
    DateTime started,
    Map<String, Object?>? before,
    Map<String, Object?>? after,
  ) async {
    final promptChars = services.runtimeMeta['prompt_chars'];
    return {
      'label': services.measuresOnDevice ? speedProbeLabelPhone : speedProbeLabelStub,
      'app_version': appVersion,
      'timestamp_utc': started.toIso8601String(),
      'git_sha': null,
      'git_sha_note': 'not stamped into the app build; identify the build by app_version and the APK',
      'source_results_file': 'this file',
      'device': _deviceRecord(dev),
      'model': await _modelRecord(),
      'runtime': _runtimeRecord(),
      'prompt_tokens': null,
      'prompt_note': 'token count not available in the app; fixed Greek prompt'
          '${promptChars == null ? '' : ' of $promptChars characters'}',
      'warmup_runs': 0,
      'repeat_runs': 1,
      'result': {'decode_tps': r.decodeTps, 'load_seconds': r.loadSeconds},
      'thermal_before': before,
      'thermal_after': after,
      'thermal_note': before == null && after == null ? 'thermal/battery state not available on this device' : null,
      'caveats': [
        'charging state and screen state were not recorded',
        'one short run; does not see thermal throttling; not a sustained result',
        'model was loaded fresh for this probe; load_seconds is that load',
      ],
    };
  }

  /// Writes `<prefix>_<UTC stamp>.json` to the external files dir; null when there is no such dir or the write failed.
  Future<String?> _writeResultFile(String prefix, Map<String, Object?> record, DateTime started) async {
    try {
      final dir = await services.externalDir?.call();
      if (dir == null) return null;
      await dir.create(recursive: true);
      final stamp = started.toIso8601String().replaceAll(RegExp(r'[-:]'), '').replaceAll(RegExp(r'\.\d+'), '');
      final f = File('${dir.path}/${prefix}_$stamp.json');
      await f.writeAsString(const JsonEncoder.withIndent('  ').convert(record), flush: true);
      return f.path;
    } on Object {
      return null;
    }
  }

  Future<Map<String, Object?>> _smokeRecord(_SmokeRun run, int planned) async {
    final c = chat;
    final g = gate;
    return {
      'label': services.measuresOnDevice ? smokeLabelPhone : smokeLabelStub,
      'run_status': run.status,
      'questions_planned': planned,
      'questions_run': run.records.length,
      'app_version': appVersion,
      'timestamp_utc': run.started.toIso8601String(),
      'git_sha': null,
      'git_sha_note': 'not stamped into the app build; identify the build by app_version and the APK',
      'source_results_file': 'this file',
      'device': _deviceRecord(run.dev),
      'device_specs': 'as read, unverified',
      'is_emulator': null,
      'is_emulator_note': 'not read by the app',
      'repeat_runs': 1,
      'warmup_runs': 0,
      'model': await _modelRecord(),
      'runtime': _runtimeRecord(),
      'sampler': c?.sampler,
      'chat': {'template': c?.chatTemplate, 'max_tokens': c?.maxTokens, 'top_k': 4},
      'gate': {
        'score_name': g?.score,
        'threshold': g?.threshold,
        'status': g?.status,
        'results_file': g?.resultsFile,
        'fallback': gateFallback,
      },
      'index_version': indexVersion,
      'index_chunks': indexChunkCount,
      'network': run.net.toJson(),
      'offline_label': run.net.label,
      'model_load_seconds': run.loadSeconds,
      'ttft_comparable_to_budget': false,
      'ttft_note': 'time to first token includes retrieval and query embedding, uses a short prompt (far below 2k '
          'tokens), the first question is a cold start, and each value is one observation: NOT the plan\'s '
          'p50 <= 4 s at 2k tokens budget metric',
      'thermal_before': run.before,
      'thermal_after': run.after,
      'thermal_note': run.before == null && run.after == null ? 'thermal/battery state not available on this device' : null,
      'summary': smokeSummary(run.records, chunkCount: indexChunkCount),
      'questions': run.records,
      'caveats': [
        'invented corpus and invented questions; a functional smoke, not a quality evaluation',
        'single run; no repeats, no warm-up; timings are one sample',
        'charging state and screen state were not recorded',
        'the model was loaded fresh for this run; the first question may include warm-up cost',
        'keywords_present_substring is a substring check, not a correctness check',
      ],
    };
  }
}
