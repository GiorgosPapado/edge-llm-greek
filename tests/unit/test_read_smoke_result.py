"""tools/read_smoke_result.py: validates a pulled smoke_*.json (fixture is INVENTED, not a measurement).

Text cases: Greek, informal Greek (no accents), Greeklish and English questions are in the fixture.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import read_smoke_result as rsr  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "smoke" / "smoke_sample.json"


@pytest.fixture()
def rec() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def test_fixture_is_valid_and_covers_the_variants(rec):
    assert rsr.validate(rec) == []
    assert {q["variant"] for q in rec["questions"]} == {"el", "greeklish", "en", "el_informal"}
    assert any(q["in_sample"] for q in rec["questions"])


def test_cli_prints_a_table_and_exits_zero(capsys):
    assert rsr.main(["x", str(FIXTURE)]) == 0
    out = capsys.readouterr().out
    assert (
        "f-1" in out
        and "offline answer proven" in out
        and "not a quality claim" in out
        and out.rstrip().endswith("valid")
    )


@pytest.mark.parametrize(
    "path", [["device"], ["model"], ["runtime"], ["gate"], ["network"], ["summary"], ["label"], ["index_version"]]
)
def test_missing_metadata_is_reported(rec, path):
    del rec[path[0]]
    assert any(path[0] in p for p in rsr.validate(rec))


def test_missing_question_field_is_reported(rec):
    del rec["questions"][0]["top4_ids"]
    assert any("question f-1" in p and "top4_ids" in p for p in rsr.validate(rec))


def test_offline_label_without_all_none_samples_is_rejected(rec):
    rec["network"]["samples"][2] = "wifi"
    problems = rsr.validate(rec)
    assert any("offline answer proven" in p for p in problems)
    assert any("network.offline" in p for p in problems)


def test_online_run_with_not_offline_label_is_valid(rec):
    rec["network"].update(offline=False, label=rsr.NOT_OFFLINE, samples=["wifi"] * 6, sample_count=6)
    rec["offline_label"] = rsr.NOT_OFFLINE
    assert rsr.validate(rec) == []


def test_empty_samples_never_prove_offline(rec):
    rec["network"]["samples"] = []
    assert rsr.validate(rec)


def test_stub_label_cannot_claim_offline(rec):
    rec["label"] = rsr.STUB_LABEL
    assert any("STUB" in p for p in rsr.validate(rec))


def test_foreign_label_and_quality_wording_rejected(rec):
    rec["label"] = "phone measurement: high quality answers"
    problems = rsr.validate(rec)
    assert any("label" in p for p in problems)
    assert any("quality claim" in p for p in problems)


def test_summary_must_match_rows(rec):
    rec["summary"]["answerable_answered"] = 3
    assert any("summary.answerable_answered" in p for p in rsr.validate(rec))


def test_answered_needs_a_time_and_refused_has_no_text(rec):
    rec["questions"][0]["time_to_first_token_ms"] = None
    rec["questions"][3]["answer"] = "Παρίσι"
    problems = rsr.validate(rec)
    assert any("time to first token" in p for p in problems)
    assert any("refused but has answer text" in p for p in problems)


def test_overlong_answer_rejected(rec):
    rec["questions"][0]["answer"] = "α" * 601
    assert any("600" in p for p in rsr.validate(rec))


def test_unreadable_file_exit_code(tmp_path, capsys):
    bad = tmp_path / "smoke_x.json"
    bad.write_text("{not json", encoding="utf-8")
    assert rsr.main(["x", str(bad)]) == 2
    assert rsr.main(["x"]) == 2


def test_invalid_file_exit_code_one(tmp_path, rec, capsys):
    rec = copy.deepcopy(rec)
    del rec["gate"]
    p = tmp_path / "smoke_y.json"
    p.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    assert rsr.main(["x", str(p)]) == 1
    assert "INVALID" in capsys.readouterr().err


def test_sampler_is_required(rec):
    del rec["sampler"]
    assert any("sampler" in p for p in rsr.validate(rec))
    rec["sampler"] = {"temperature": 0.0}
    assert any("sampler: missing field 'top_p'" in p for p in rsr.validate(rec))


@pytest.mark.parametrize("key", ["repeat_runs", "warmup_runs", "device_specs", "run_status", "ttft_note"])
def test_run_metadata_is_required(rec, key):
    del rec[key]
    assert any(key in p for p in rsr.validate(rec))


def test_row_needs_prompt_chars_and_cold_start(rec):
    del rec["questions"][0]["prompt_chars"]
    del rec["questions"][1]["cold_start"]
    problems = rsr.validate(rec)
    assert any("question f-1" in p and "prompt_chars" in p for p in problems)
    assert any("question f-2" in p and "cold_start" in p for p in problems)


def test_ttft_must_not_claim_budget_comparability(rec):
    rec["ttft_comparable_to_budget"] = True
    assert any("ttft_comparable_to_budget" in p for p in rsr.validate(rec))


def test_unknown_run_status_rejected_and_partial_is_valid(rec):
    rec["run_status"] = "cancelled/partial"
    assert rsr.validate(rec) == []
    rec["run_status"] = "done"
    assert any("run_status" in p for p in rsr.validate(rec))


def test_quality_wording_in_caveats_and_summary_note_is_rejected_but_negation_passes(rec):
    assert "not an accuracy" in rec["summary"]["note"]
    assert rsr.validate(rec) == []
    rec["caveats"].append("High quality answers")
    assert any("high quality" in p for p in rsr.validate(rec))
    rec["caveats"].pop()
    rec["summary"]["note"] = "the accuracy is good"
    assert any("accuracy" in p for p in rsr.validate(rec))


def test_summary_note_is_required(rec):
    del rec["summary"]["note"]
    assert any("summary.note" in p for p in rsr.validate(rec))


def test_answered_with_and_guard_counts_are_checked_against_rows(rec):
    rec["summary"]["answered_with_keywords_present_substring"] = 5
    rec["summary"]["answers_with_guard_flags"] = 2
    problems = rsr.validate(rec)
    assert any("answered_with_keywords_present_substring" in p for p in problems)
    assert any("answers_with_guard_flags" in p for p in problems)


def test_headline_excludes_english_and_in_sample_rows(rec):
    # f-6 is in-sample: counting it in the headline must be flagged. f-5 is English: same.
    rec["summary"]["not_found_total"] += 1
    rec["summary"]["answerable_total"] += 1
    problems = rsr.validate(rec)
    assert any("summary.not_found_total" in p for p in problems)
    assert any("summary.answerable_total" in p for p in problems)
    rec2 = json.loads(FIXTURE.read_text(encoding="utf-8"))
    rec2["summary"]["english"]["answerable_total"] = 0
    assert any("summary.english" in p for p in rsr.validate(rec2))


def test_per_variant_and_in_sample_lists_are_required(rec):
    del rec["summary"]["per_variant"]["en"]
    rec["summary"]["in_sample"] = []
    problems = rsr.validate(rec)
    assert any("per_variant" in p for p in problems)
    assert any("in_sample" in p for p in problems)


def test_sample_count_must_match(rec):
    rec["network"]["sample_count"] = 3
    assert any("sample_count" in p for p in rsr.validate(rec))


def test_restore_failed_needs_a_note(rec):
    rec["run_status"] = "restore_failed"
    assert any("restore_failed" in p for p in rsr.validate(rec))
    rec["note"] = "the model could not be restored"
    assert rsr.validate(rec) == []


def test_cli_prints_greek_under_a_non_utf8_console(tmp_path):
    """A cp1252 console used to crash on Greek text: the CLI must switch its streams to UTF-8."""
    import os
    import subprocess

    env = {**os.environ, "PYTHONIOENCODING": "cp1252", "PYTHONUTF8": "0"}
    proc = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "read_smoke_result.py"), str(FIXTURE)],
        capture_output=True,
        env=env,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
    assert proc.stdout.decode("utf-8").rstrip().endswith("valid")


def test_shipped_questions_are_fresh_and_keywords_are_in_gold_passages():
    """The 10 questions are not copied from data/eval, and their keywords are in the gold passage."""
    import unicodedata

    def fold(t: str) -> str:
        t = "".join(c for c in unicodedata.normalize("NFD", t.lower()) if unicodedata.category(c) != "Mn")
        return t.replace("\u03c2", "\u03c3")

    qs = json.loads((ROOT / "app" / "assets" / "smoke_questions.json").read_text(encoding="utf-8"))["questions"]
    passages: dict[str, str] = {}
    seen: set[str] = set()
    for f in (ROOT / "data" / "eval").rglob("*.jsonl"):
        for line in f.read_text(encoding="utf-8").splitlines():
            try:
                d = json.loads(line)
            except ValueError:
                continue
            for k in ("question", "text"):
                if isinstance(d.get(k), str):
                    seen.add(fold(d[k]))
            if f.name == "passages.jsonl" and f.parent.name == "synthetic_retrieval":
                passages[d["id"]] = fold(d["text"])
    assert len(qs) == 10
    for q in qs:
        assert fold(q["text"]) not in seen, f"{q['id']} is copied from data/eval"
        assert q["in_sample"] is False and q["source_overlap"]
        for k in q.get("keywords", []):
            alts = [fold(a) for a in k.split("|")]
            assert not any(a in fold(q["text"]) for a in alts), f"{q['id']}: keyword {k} is in the question"
        if q["expected_kind"] == "answerable":
            assert any(a in passages[q["gold_id"]] for k in q["keywords"] for a in [fold(k.split("|")[0])]), q["id"]
