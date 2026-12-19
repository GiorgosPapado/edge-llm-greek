"""Stop rule, selection rule and T2 artefact check (train/stop_rule.py). Pure; no weights or GPU.

The rule is language-free (numbers only); the T2 record and the labels carry Greek, English and Greeklish names so the
refusal messages are checked on non-ASCII text too. Run: pytest tests/unit/test_stop_rule.py
"""

from __future__ import annotations

import pytest

from edge_llm.compress.task_eval_quality import SCORER_VERSION
from edge_llm.train import stop_rule as sr


def contrast(diff: float, excludes: bool = False, testable: bool = True) -> dict:
    return {"mean_diff": diff, "excludes_zero": excludes if testable else None, "testable": testable}


GOOD = {"false_refusal": contrast(0.0), "floor_passed": True, "bpc_base": 1.0, "bpc_sft": 1.02}


def verdict(**over) -> sr.StopVerdict:
    return sr.stop_verdict(**{**GOOD, **over})


# ------------------------------------------------------------ stop rule truth table


def test_clean_rung_passes():
    v = verdict()
    assert v.passes and not v.stop and not v.reasons and not v.incomplete


@pytest.mark.parametrize(
    ("fr", "floor", "bpc_sft", "expect_stop"),
    [  # every combination of the three criteria: stop iff any fires
        (contrast(0.2, True), True, 1.0, True),  # false refusal up, CI excludes 0
        (contrast(0.2, False), True, 1.0, False),  # up but CI includes 0: not a stop
        (contrast(-0.2, True), True, 1.0, False),  # false refusal DOWN with CI excluding 0: fine
        (contrast(0.0), False, 1.0, True),  # floor fails (Greek-script ratio)
        (contrast(0.0), True, 1.051, True),  # bits-per-char +5.1%
        (contrast(0.0), True, 1.05, False),  # exactly +5%: not "more than 5%"
        (contrast(0.0), True, 0.9, False),  # better held-out bpc
        (contrast(0.3, True), False, 1.2, True),  # all three
    ],
)
def test_stop_truth_table(fr, floor, bpc_sft, expect_stop):
    v = verdict(false_refusal=fr, floor_passed=floor, bpc_sft=bpc_sft)
    assert v.stop is expect_stop and (not expect_stop or v.reasons) and not v.incomplete
    assert v.passes is (not expect_stop)


def test_reasons_name_the_criteria():
    v = verdict(false_refusal=contrast(0.2, True), floor_passed=False, bpc_sft=1.2)
    text = " | ".join(v.reasons)
    assert "false refusal" in text and "floor" in text and "bits-per-char" in text and "+20.0%" in text


@pytest.mark.parametrize(
    ("over", "needle"),
    [
        ({"bpc_sft": None}, "bits-per-char missing"),
        ({"bpc_base": None}, "bits-per-char missing"),
        ({"bpc_base": 0}, "bits-per-char missing"),
        ({"floor_passed": None}, "floor result missing"),
        ({"false_refusal": None}, "false-refusal contrast missing"),
        ({"false_refusal": contrast(0.3, testable=False)}, "not testable"),
    ],
)
def test_missing_evidence_never_passes_silently(over, needle):
    v = verdict(**over)
    assert not v.stop and not v.passes and any(needle in m for m in v.incomplete)


def test_flags_are_reported_but_never_stop():
    v = verdict(copy_any=contrast(0.21), disclaimer_when_needed=contrast(-0.1))
    assert (
        v.passes and len(v.flags) == 2 and "copy_any up" in v.flags[0] and "disclaimer-when-needed down" in v.flags[1]
    )
    assert verdict(copy_any=contrast(0.20), disclaimer_when_needed=contrast(0.0)).flags == ()
    assert verdict(copy_any=contrast(0.9), disclaimer_when_needed=contrast(-0.9)).stop is False
    assert v.as_dict()["passes"] is True


# ------------------------------------------------------------ selection rule


def cand(label, kf, copy=0.1, bpc=0.01, ok=True, vs_arm=None) -> sr.Candidate:
    v = verdict() if ok else verdict(floor_passed=False)
    return sr.Candidate(label, v, kf, copy, bpc, vs_arm)


def vs(**metrics):
    return {m: contrast(d, ex) for m, (d, ex) in metrics.items()}


def test_selection_takes_highest_key_fact_among_passing_rungs():
    out = sr.select_rung([cand("r4", 0.50), cand("r8", 0.70), cand("r16", 0.90, ok=False)], arm_results_given=False)
    assert out["selected"] == "r8" and out["verdict"] == sr.VERDICT_SELECTED
    assert out["arm_check"].startswith("not run") and out["ranking"] == ["r8", "r4"]
    assert "optimistic" in out["note"]


def test_selection_ties_go_to_copy_any_then_bpc():
    out = sr.select_rung(
        [cand("a", 0.7, copy=0.3), cand("b", 0.7, copy=0.1, bpc=0.04), cand("c", 0.7, copy=0.1, bpc=0.02)], False
    )
    assert out["ranking"] == ["c", "b", "a"]


def test_no_passing_rung_selects_nothing():
    out = sr.select_rung([cand("r4", 0.5, ok=False), sr.Candidate("r8", verdict(bpc_sft=None), 0.9, 0.1, None)])
    assert out["verdict"] == sr.VERDICT_NONE_PASS and out["selected"] is None  # incomplete evidence does not pass
    assert sr.select_rung([])["verdict"] == sr.VERDICT_NONE_PASS


def test_selected_rung_must_beat_the_best_arm_without_deterioration():
    better = vs(key_fact_noncopy=(0.15, False), false_refusal=(0.0, False))
    assert sr.select_rung([cand("r8", 0.7, vs_arm=better)])["verdict"] == sr.VERDICT_SELECTED
    # no primary metric better: the prompt arm suffices
    flat = vs(key_fact_noncopy=(0.0, False), copy_any=(0.1, False))
    out = sr.select_rung([cand("r8", 0.7, vs_arm=flat)])
    assert out["verdict"] == sr.VERDICT_ARM_SUFFICES and out["selected"] is None and out["candidate"] == "r8"
    # better on one metric but a CI-excluding-0 deterioration on another
    mixed = vs(key_fact_noncopy=(0.2, False), false_refusal=(0.1, True))
    out = sr.select_rung([cand("r8", 0.7, vs_arm=mixed)])
    assert out["verdict"] == sr.VERDICT_ARM_SUFFICES and out["arm_check"]["deteriorates"] == ["false_refusal"]
    # a worse point difference whose CI includes 0 is not a deterioration
    soft = vs(key_fact_noncopy=(0.2, False), false_refusal=(0.1, False))
    assert sr.select_rung([cand("r8", 0.7, vs_arm=soft)])["verdict"] == sr.VERDICT_SELECTED


def test_descriptive_only_contrasts_cannot_carry_the_verdict():
    cr = {"correct_refusal": contrast(0.33, testable=False)}  # 3 out-of-corpus clusters: not testable
    out = sr.select_rung([cand("r8", 0.7, vs_arm=cr)])
    assert out["verdict"] == sr.VERDICT_ARM_SUFFICES and out["arm_check"]["beats"] == []


def test_lower_is_better_directions():
    check = sr.beats_arm(
        vs(copy_any=(-0.2, False), failed_excl_copy=(-0.1, False), disclaimer_when_needed=(0.1, False))
    )
    assert check["beats"] == ["copy_any", "disclaimer_when_needed", "failed_excl_copy"] and check["ok"]
    worse = sr.beats_arm(vs(copy_any=(0.2, True), key_fact_noncopy=(0.3, False)))
    assert worse["deteriorates"] == ["copy_any"] and not worse["ok"]


def test_selection_needs_a_defined_key_fact():
    with pytest.raises(sr.StopRuleError, match="undefined"):
        sr.select_rung([cand("r8", None)], False)


# ------------------------------------------------------------ T2 artefacts


def record(**over) -> dict:
    base = {
        "sft_manifest_path": "runs/sft_export/run-ελληνικά/manifest.json", "sft_manifest_sha256": "a" * 64,
        "arm_id": "p2-abs", "arm_sha256": "b" * 64, "scorer_version": SCORER_VERSION,
        "stop_rule_verdict": verdict().as_dict(), "dev_report_sha256": "c" * 64,
    }  # fmt: skip
    return {**base, **over}


def test_t2_accepts_a_complete_record():
    sr.check_t2_artefacts(record(), SCORER_VERSION)


@pytest.mark.parametrize("field", sr.T2_FIELDS)
def test_t2_refuses_each_missing_artefact(field):
    r = record()
    del r[field]
    with pytest.raises(sr.StopRuleError, match=f"T2 refused.*{field} missing"):
        sr.check_t2_artefacts(r, SCORER_VERSION)
    with pytest.raises(sr.StopRuleError, match=f"{field} missing"):
        sr.check_t2_artefacts(record(**{field: ""}), SCORER_VERSION)


def test_t2_refuses_a_bad_sha_old_scorer_and_a_stopped_verdict():
    with pytest.raises(sr.StopRuleError) as e:
        sr.check_t2_artefacts(
            record(arm_sha256="xyz", scorer_version=1, stop_rule_verdict=verdict(floor_passed=False).as_dict()),
            SCORER_VERSION,
        )
    text = str(e.value)
    assert "arm_sha256 is not a sha256" in text and "scorer_version 1" in text and "did not pass" in text
    with pytest.raises(sr.StopRuleError, match="verdict dict"):
        sr.check_t2_artefacts(record(stop_rule_verdict="pass"), SCORER_VERSION)
    with pytest.raises(sr.StopRuleError, match="did not pass"):  # incomplete evidence is not a pass
        sr.check_t2_artefacts(record(stop_rule_verdict=verdict(bpc_sft=None).as_dict()), SCORER_VERSION)


def test_t2_lists_every_problem_at_once():
    with pytest.raises(sr.StopRuleError) as e:
        sr.check_t2_artefacts({}, SCORER_VERSION)
    assert all(f in str(e.value) for f in sr.T2_FIELDS)
    assert len(sr.T2_FIELDS) == 7
