"""The SFT stop rule, the dev selection rule and the T2 artefact check (A5), as pure functions. No I/O.

Stop rule (binding plan PLAN_compression-adaptation-experiments.md, reproduced). Stop the SFT line when ANY of:
  * false refusal on answerable questions rises, with the paired-bootstrap CI excluding 0 (a contrast that is "not
    testable" below MIN_CLUSTERS clusters never stops, and never passes silently: see `incomplete`);
  * the Greek-script ratio drops: the ladder floor of the rung fails;
  * held-out bits-per-char worsens by more than 5% against the base at the same quant.
Reported, never stopping: copy_any up by more than 0.20 (point difference), disclaimer-when-needed down (any point
decrease). A rung whose evidence is incomplete (a missing bits-per-char, a missing floor result) does not pass.

Selection rule (dev only, optimistic):
  1. among rungs that pass the stop rule take the highest key-fact-on-non-copy answers at the selection quant;
  2. ties go to the lowest copy_any, then the lowest bits-per-char change;
  3. the selected rung must also beat the best A1 prompt arm on at least one primary metric (point difference in the
     better direction on a TESTABLE contrast) with no primary deterioration (CI excluding 0). Otherwise the verdict is
     "prompt arm suffices". When no arm result is given the arm check is reported as not run.

T2 (the clean test run) needs the frozen rung's manifest path and sha, the arm id and sha, the scorer version, the
stop-rule verdict and the dev report sha; `check_t2_artefacts` refuses without all of them.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

BPC_WORSE_MAX = 0.05  # relative increase of bits-per-char that stops the line
COPY_UP_FLAG = 0.20  # copy_any point increase that is flagged
SELECTION_QUANT = "Q4_K_M+imat-greek"
# (metric, direction): "lower" = a decrease is an improvement. Names are the task-eval score columns.
PRIMARY_METRICS: tuple[tuple[str, str], ...] = (
    ("false_refusal", "lower"),
    ("key_fact_noncopy", "higher"),
    ("copy_any", "lower"),
    ("disclaimer_when_needed", "higher"),
    ("failed_excl_copy", "lower"),  # empty, disclaimer-only or prompt-echo answers
    ("correct_refusal", "higher"),  # out-of-corpus: 3 clusters, descriptive only (never testable)
)
T2_FIELDS = (
    "sft_manifest_path",
    "sft_manifest_sha256",
    "arm_id",
    "arm_sha256",
    "scorer_version",
    "stop_rule_verdict",
    "dev_report_sha256",
)
_SHA = re.compile(r"^[0-9a-f]{64}$")
VERDICT_SELECTED = "selected"
VERDICT_ARM_SUFFICES = "prompt arm suffices"
VERDICT_NONE_PASS = "no rung passes the stop rule"


class StopRuleError(RuntimeError):
    """An input of the stop rule, the selection rule or the T2 check is not what the rule needs."""


@dataclass(frozen=True)
class StopVerdict:
    stop: bool  # a stop criterion fired
    reasons: tuple[str, ...]  # the criteria that fired
    flags: tuple[str, ...]  # reported, non-stopping
    incomplete: tuple[str, ...] = field(default=())  # evidence that was missing

    @property
    def passes(self) -> bool:
        return not self.stop and not self.incomplete

    def as_dict(self) -> dict[str, Any]:
        return {
            "stop": self.stop, "reasons": list(self.reasons), "flags": list(self.flags),
            "incomplete": list(self.incomplete), "passes": self.passes,
        }  # fmt: skip


def _diff(contrast: Mapping[str, Any] | None) -> float | None:
    return None if not contrast or contrast.get("mean_diff") is None else float(contrast["mean_diff"])


def stop_verdict(
    false_refusal: Mapping[str, Any] | None,
    floor_passed: bool | None,
    bpc_base: float | None,
    bpc_sft: float | None,
    copy_any: Mapping[str, Any] | None = None,
    disclaimer_when_needed: Mapping[str, Any] | None = None,
) -> StopVerdict:
    """Apply the stop rule to one SFT rung against its base at the same quant. The contrasts are the task-eval
    contrast dicts of SFT - base on the answerable slice (`mean_diff`, `excludes_zero`, `testable`)."""
    reasons: list[str] = []
    flags: list[str] = []
    incomplete: list[str] = []
    fr = _diff(false_refusal)
    if fr is None:
        incomplete.append("false-refusal contrast missing")
    elif false_refusal.get("testable") is False:  # type: ignore[union-attr]
        incomplete.append("false-refusal contrast not testable (too few clusters)")
    elif fr > 0 and false_refusal.get("excludes_zero"):  # type: ignore[union-attr]
        reasons.append(f"false refusal on answerable rose by {fr:+.3f} (CI excludes 0)")
    if floor_passed is None:
        incomplete.append("ladder floor result missing")
    elif not floor_passed:
        reasons.append("Greek-script / degenerate floor fails")
    if not bpc_base or bpc_sft is None:
        incomplete.append("held-out bits-per-char missing for the rung or its base")
    elif round((bpc_sft - bpc_base) / bpc_base, 9) > BPC_WORSE_MAX:
        reasons.append(
            f"held-out bits-per-char worsened by {(bpc_sft - bpc_base) / bpc_base:+.1%} (limit {BPC_WORSE_MAX:.0%})"
        )
    ca, dn = _diff(copy_any), _diff(disclaimer_when_needed)
    if ca is not None and ca > COPY_UP_FLAG:
        flags.append(f"copy_any up by {ca:+.3f} (> {COPY_UP_FLAG})")
    if dn is not None and dn < 0:
        flags.append(f"disclaimer-when-needed down by {dn:+.3f}")
    return StopVerdict(bool(reasons), tuple(reasons), tuple(flags), tuple(incomplete))


@dataclass(frozen=True)
class Candidate:
    """One SFT rung for the selection: its stop verdict, its numbers at the selection quant and, when an A1 best arm
    exists, its contrasts against that arm at the same quant (metric -> contrast dict of rung - arm)."""

    label: str
    verdict: StopVerdict
    key_fact_noncopy: float | None
    copy_any: float | None
    bpc_delta: float | None
    vs_arm: Mapping[str, Mapping[str, Any]] | None = None


def beats_arm(vs_arm: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """The arm check of one rung: which primary metrics it beats (point difference in the better direction on a
    testable contrast) and which it deteriorates (point difference in the worse direction with the CI excluding 0)."""
    beats: list[str] = []
    worse: list[str] = []
    for metric, direction in PRIMARY_METRICS:
        c = vs_arm.get(metric)
        d = _diff(c)
        if d is None or d == 0:
            continue
        better = d < 0 if direction == "lower" else d > 0
        if better and c.get("testable", True):  # type: ignore[union-attr]
            beats.append(metric)
        if not better and c.get("excludes_zero") and c.get("testable", True):  # type: ignore[union-attr]
            worse.append(metric)
    return {"beats": beats, "deteriorates": worse, "ok": bool(beats) and not worse}


def select_rung(candidates: Sequence[Candidate], arm_results_given: bool = True) -> dict[str, Any]:
    """The dev selection. `arm_results_given` False = no A1 arm result exists (the arm check is reported as not run)."""
    passing = [c for c in candidates if c.verdict.passes]
    note = "selection on the same dev questions: optimistic"
    if not passing:
        return {"verdict": VERDICT_NONE_PASS, "selected": None, "arm_check": None, "note": note}
    ranked = sorted(
        passing,
        key=lambda c: (
            -(c.key_fact_noncopy if c.key_fact_noncopy is not None else float("-inf")),
            c.copy_any if c.copy_any is not None else float("inf"),
            c.bpc_delta if c.bpc_delta is not None else float("inf"),
            c.label,
        ),
    )
    top = ranked[0]
    if top.key_fact_noncopy is None:
        raise StopRuleError(f"{top.label}: key-fact on non-copy answers is undefined at the selection quant")
    if not arm_results_given or top.vs_arm is None:
        return {
            "verdict": VERDICT_SELECTED, "selected": top.label, "arm_check": "not run: no A1 arm result given",
            "ranking": [c.label for c in ranked], "note": note,
        }  # fmt: skip
    check = beats_arm(top.vs_arm)
    return {
        "verdict": VERDICT_SELECTED if check["ok"] else VERDICT_ARM_SUFFICES,
        "selected": top.label if check["ok"] else None, "candidate": top.label, "arm_check": check,
        "ranking": [c.label for c in ranked], "note": note,
    }  # fmt: skip


def check_t2_artefacts(record: Mapping[str, Any], scorer_version: int) -> None:
    """Refuse a T2 (SFT test run) request unless every artefact of the dev freeze is present and consistent: the
    manifest path and sha256, the arm id and sha256, this scorer version, a stop-rule verdict that did not stop and
    the dev report sha256. Raises StopRuleError naming everything wrong."""
    problems = [f"{k} missing" for k in T2_FIELDS if record.get(k) in (None, "")]
    for k in ("sft_manifest_sha256", "arm_sha256", "dev_report_sha256"):
        v = record.get(k)
        if v not in (None, "") and not _SHA.match(str(v)):
            problems.append(f"{k} is not a sha256")
    if record.get("scorer_version") not in (None, "") and record["scorer_version"] != scorer_version:
        problems.append(f"scorer_version {record['scorer_version']} is not the current {scorer_version}")
    verdict = record.get("stop_rule_verdict")
    if isinstance(verdict, Mapping):
        if verdict.get("stop") or not verdict.get("passes", False):
            problems.append("the stop-rule verdict did not pass")
    elif verdict not in (None, ""):
        problems.append("stop_rule_verdict must be the verdict dict (StopVerdict.as_dict())")
    if problems:
        raise StopRuleError("T2 refused: " + "; ".join(problems))
