"""Validate and print a pulled on-device smoke result (`smoke_<UTC stamp>.json`).

    adb pull /sdcard/Android/data/com.edgellm.edge_llm_app/files/smoke_<stamp>.json
    python tools/read_smoke_result.py smoke_<stamp>.json

Checks (docs/REPORTING.md): the metadata block is complete, every question record has every field, the label
rules hold (the "offline answer proven" label only when every network reading was `none`; the phone label only on
a real composition; no quality wording), and the summary counts agree with the rows.
Exit code 0 = valid, 1 = problems (printed), 2 = unreadable.
It prints what the file says; it adds no judgement and no quality claim.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

PHONE_LABEL = "phone measurement: functional smoke on an INVENTED corpus, single run, not a quality evaluation"
STUB_LABEL = "STUB BACKEND, not a measurement"
OFFLINE_PROVEN = "offline answer proven"
NOT_OFFLINE = "NOT offline: network was available"
NETWORK_UNKNOWN = "NOT offline: network state unknown"
KINDS = {"answerable", "not_found"}
OUTCOMES = {"answered", "refused", "error", "stopped"}
TOP_FIELDS = [
    "label",
    "run_status",
    "repeat_runs",
    "warmup_runs",
    "device_specs",
    "sampler",
    "ttft_comparable_to_budget",
    "ttft_note",
    "app_version",
    "timestamp_utc",
    "device",
    "model",
    "runtime",
    "chat",
    "gate",
    "index_version",
    "network",
    "offline_label",
    "model_load_seconds",
    "thermal_before",
    "thermal_after",
    "summary",
    "questions",
    "caveats",
]
DEVICE_FIELDS = ["model", "ram_gb", "soc", "os"]
MODEL_FIELDS = ["id", "file", "sha256", "quant", "model_revision"]
RUNTIME_FIELDS = ["name_version", "threads", "ctx"]
GATE_FIELDS = ["score_name", "threshold", "status"]
Q_FIELDS = [
    "id",
    "variant",
    "expected_kind",
    "outcome",
    "retrieval",
    "top4_ids",
    "gold_id",
    "gold_in_top4",
    "answer",
    "guard_flags",
    "keywords_found",
    "keywords_present_substring",
    "time_to_first_token_ms",
    "total_ms",
    "in_sample",
    "prompt_chars",
    "cold_start",
]
RETRIEVAL_FIELDS = ["gate_decision", "gate_score_name", "score", "threshold", "status", "fallback"]
GUARDS = ["nonGreek", "repetition", "dump", "noOverlap"]
SUMMARY_FIELDS = [
    "questions",
    "answerable_total",
    "answerable_answered",
    "answerable_refused",
    "not_found_total",
    "not_found_refused",
    "not_found_answered",
    "errors",
    "gold_in_top4",
]
RUN_STATUSES = {"complete", "cancelled/partial", "timeout/partial", "restore_failed"}
SAMPLER_FIELDS = ["temperature", "top_p", "top_k", "seed", "greedy", "note"]
HEADLINE_VARIANTS = {"el", "el_informal", "greeklish"}
# Wording that would turn a functional smoke into a quality claim.
QUALITY_WORDS = ("accuracy", "accurate", "good quality", "high quality", "passed the evaluation")


def _need(d: object, fields: list[str], where: str, problems: list[str]) -> dict:
    if not isinstance(d, dict):
        problems.append(f"{where}: not an object")
        return {}
    for f in fields:
        if f not in d:
            problems.append(f"{where}: missing field '{f}'")
    return d


def _quality_wording(texts: list[str]) -> list[str]:
    """Quality words that are claimed, not negated ("not an accuracy" is the honest wording and passes)."""
    out: list[str] = []
    for text in texts:
        low = text.lower()
        for w in QUALITY_WORDS:
            claimed = re.sub(rf"\b(not|no|never)\s+(an?\s+)?{re.escape(w)}", " ", low)
            if w in claimed:
                out.append(f"wording: '{w}' is a quality claim")
    return out


def _check_meta(top: dict, problems: list[str]) -> None:
    _need(top.get("device"), DEVICE_FIELDS, "device", problems)
    m = _need(top.get("model"), MODEL_FIELDS, "model", problems)
    _need(top.get("runtime"), RUNTIME_FIELDS, "runtime", problems)
    _need(top.get("gate"), GATE_FIELDS, "gate", problems)
    _need(top.get("sampler"), SAMPLER_FIELDS, "sampler", problems)
    for k in ("model_revision", "sha256"):
        if m and m.get(k) is None and f"{k}_note" not in m and k + "_source" not in m:
            problems.append(f"model: {k} is null without a note saying why")
    label = top.get("label")
    if label not in (PHONE_LABEL, STUB_LABEL):
        problems.append(f"label: not one of the two allowed labels: {label!r}")
    if top.get("run_status") not in RUN_STATUSES:
        problems.append(f"run_status: unknown value {top.get('run_status')!r}")
    if top.get("run_status") == "restore_failed" and not top.get("note"):
        problems.append("run_status restore_failed needs a 'note'")
    if top.get("ttft_comparable_to_budget") is not False:
        problems.append("ttft_comparable_to_budget must be false (smoke timings are not the budget metric)")
    if top.get("repeat_runs") is None or top.get("warmup_runs") is None:
        problems.append("repeat_runs and warmup_runs must be recorded")
    texts = [str(label), str(top.get("offline_label")), str(top.get("ttft_note"))]
    texts += [str(c) for c in top.get("caveats") or []]
    summary = top.get("summary")
    texts.append(str(summary.get("note")) if isinstance(summary, dict) else "")
    problems.extend(_quality_wording(texts))


def _check_network(top: dict, problems: list[str]) -> None:
    net = _need(top.get("network"), ["offline", "label", "samples"], "network", problems)
    samples = net.get("samples")
    off_label = top.get("offline_label")
    if not isinstance(samples, list):
        problems.append("network.samples: not a list")
        samples = []
    proven = bool(samples) and all(s == "none" for s in samples)
    if off_label not in (OFFLINE_PROVEN, NOT_OFFLINE, NETWORK_UNKNOWN):
        problems.append(f"offline_label: unknown value {off_label!r}")
    if (off_label == OFFLINE_PROVEN) != proven:
        problems.append(
            "offline_label: 'offline answer proven' must appear exactly when every network sample is 'none'"
            f" (samples: {samples})"
        )
    if net.get("offline") is not proven:
        problems.append(f"network.offline is {net.get('offline')!r} but the samples say {proven}")
    if net.get("label") != off_label:
        problems.append("network.label differs from offline_label")
    if top.get("label") == STUB_LABEL and off_label == OFFLINE_PROVEN:
        problems.append("a STUB run cannot carry 'offline answer proven'")
    if net.get("sample_count") != len(samples):
        problems.append("network.sample_count differs from the number of samples")


def _check_row(i: int, q: object, problems: list[str]) -> None:
    qid = q.get("id", f"#{i}") if isinstance(q, dict) else f"#{i}"
    where = f"question {qid}"
    q = _need(q, Q_FIELDS, where, problems)
    if not q:
        return
    _need(q.get("retrieval"), RETRIEVAL_FIELDS, f"{where}.retrieval", problems)
    _need(q.get("guard_flags"), GUARDS, f"{where}.guard_flags", problems)
    checks = [
        (q.get("expected_kind") not in KINDS, f"bad expected_kind {q.get('expected_kind')!r}"),
        (q.get("outcome") not in OUTCOMES, f"bad outcome {q.get('outcome')!r}"),
        (isinstance(q.get("answer"), str) and len(q["answer"]) > 600, "answer longer than 600 characters"),
        (
            q.get("outcome") == "answered" and q.get("time_to_first_token_ms") is None,
            "answered without a time to first token",
        ),
        (q.get("outcome") == "answered" and q.get("prompt_chars") is None, "answered without prompt_chars"),
        (q.get("outcome") == "refused" and bool(q.get("answer")), "refused but has answer text"),
        (q.get("expected_kind") == "answerable" and q.get("gold_id") is None, "answerable without gold_id"),
    ]
    problems.extend(f"{where}: {msg}" for bad, msg in checks if bad)


def _counts(rows: list[dict]) -> dict:
    ans = [r for r in rows if r.get("expected_kind") == "answerable"]
    nf = [r for r in rows if r.get("expected_kind") == "not_found"]
    return {
        "questions": len(rows),
        "answerable_total": len(ans),
        "answerable_answered": sum(r.get("outcome") == "answered" for r in ans),
        "answerable_refused": sum(r.get("outcome") == "refused" for r in ans),
        "not_found_total": len(nf),
        "not_found_refused": sum(r.get("outcome") == "refused" for r in nf),
        "not_found_answered": sum(r.get("outcome") == "answered" for r in nf),
        "errors": sum(r.get("outcome") in ("error", "stopped") for r in rows),
        "gold_in_top4": f"{sum(r.get('gold_in_top4') is True for r in ans)}/{len(ans)}",
    }


def _check_summary(summary: dict, rows: list[dict], problems: list[str]) -> None:
    headline = [r for r in rows if r.get("in_sample") is not True and r.get("variant") in HEADLINE_VARIANTS]
    english = [r for r in rows if r.get("in_sample") is not True and r.get("variant") == "en"]
    expect = _counts(headline)
    expect["answered_with_keywords_present_substring"] = sum(
        r.get("keywords_present_substring") is True for r in headline
    )
    expect["answers_with_guard_flags"] = sum(any((r.get("guard_flags") or {}).values()) for r in rows)
    for k, v in expect.items():
        if summary.get(k) != v:
            problems.append(f"summary.{k} is {summary.get(k)!r} but the rows give {v!r}")
    if summary.get("english") != _counts(english):
        problems.append("summary.english does not match the English rows")
    per = summary.get("per_variant")
    variants = {r.get("variant") for r in rows}
    if not isinstance(per, dict) or set(per) != variants:
        problems.append("summary.per_variant must list every variant of the rows")
    in_ids = sorted(r.get("id") for r in rows if r.get("in_sample") is True)
    listed = summary.get("in_sample")
    if not isinstance(listed, list) or sorted(x.get("id") for x in listed if isinstance(x, dict)) != in_ids:
        problems.append("summary.in_sample must list exactly the in-sample rows")
    if not summary.get("note"):
        problems.append("summary.note is missing")


def validate(rec: object) -> list[str]:
    """Problems found in a smoke record (empty list = valid). Missing means the KEY is absent; null is allowed
    where the app says why (for example a sha256 it could not read)."""
    problems: list[str] = []
    top = _need(rec, TOP_FIELDS, "file", problems)
    if not top:
        return problems
    summary = _need(top.get("summary"), SUMMARY_FIELDS, "summary", problems)
    _check_meta(top, problems)
    _check_network(top, problems)
    rows = top.get("questions")
    if not isinstance(rows, list) or not rows or not all(isinstance(r, dict) for r in rows):
        problems.append("questions: empty or not a list of objects")
        return problems
    for i, q in enumerate(rows):
        _check_row(i, q, problems)
    if summary:
        _check_summary(summary, rows, problems)
    return problems


def _cell(v: object, width: int) -> str:
    s = "-" if v is None else str(v)
    s = s.replace("\n", " ")
    return s if len(s) <= width else s[: width - 1] + "~"


def _count_line(c: dict) -> str:
    return (
        f"answerable answered {c.get('answerable_answered')}/{c.get('answerable_total')}, "
        f"refused {c.get('answerable_refused')}; "
        f"not_found refused {c.get('not_found_refused')}/{c.get('not_found_total')}, "
        f"answered {c.get('not_found_answered')}; gold in top 4: {c.get('gold_in_top4')}; errors {c.get('errors')}"
    )


def render(rec: dict) -> str:
    d, m, g = rec.get("device", {}), rec.get("model", {}), rec.get("gate", {})
    rt, net = rec.get("runtime", {}), rec.get("network", {})
    sha, rev = _cell(m.get("sha256"), 16), _cell(m.get("model_revision"), 12)
    head = f"{'id':<9}{'variant':<12}{'expect':<11}{'outcome':<9}{'score':>8} {'gold':<5}{'kwsub':<6}{'flags':<14}"
    lines = [
        f"label    : {rec.get('label')}  [{rec.get('run_status')}]",
        f"network  : {rec.get('offline_label')}  samples={net.get('samples')}",
        f"when     : {rec.get('timestamp_utc')}  app {rec.get('app_version')}  index {rec.get('index_version')}",
        f"device   : {d.get('model')} | {d.get('ram_gb')} GB | {d.get('soc')} | {d.get('os')}  (as read, unverified)",
        f"model    : {m.get('id')} {m.get('quant')} {m.get('file')} sha256={sha} rev={rev}",
        f"runtime  : {rt.get('name_version')} threads={rt.get('threads')} ctx={rt.get('ctx')}",
        f"gate     : {g.get('score_name')} threshold={g.get('threshold')} status={g.get('status')} "
        f"fallback={g.get('fallback')}",
        "",
        head + f"{'ttft ms':>8}{'total ms':>9}",
    ]
    yn = {True: "yes", False: "no", None: "-"}
    for q in rec.get("questions", []):
        flags = ",".join(k for k, v in (q.get("guard_flags") or {}).items() if v) or "-"
        score = (q.get("retrieval") or {}).get("score")
        score_s = "-" if score is None else f"{score:.3f}"
        gold = yn[q.get("gold_in_top4")]
        kw = yn[q.get("keywords_present_substring")]
        lines.append(
            f"{_cell(q.get('id'), 8):<9}{_cell(q.get('variant'), 11):<12}{_cell(q.get('expected_kind'), 10):<11}"
            f"{_cell(q.get('outcome'), 8):<9}{score_s:>8} {gold:<5}{kw:<6}{_cell(flags, 13):<14}"
            f"{_cell(q.get('time_to_first_token_ms'), 8):>8}{_cell(q.get('total_ms'), 8):>9}"
        )
    s = rec.get("summary", {})
    lines += ["", "HEADLINE (fresh Greek-script questions only): " + _count_line(s)]
    lines.append(
        "ENGLISH (reported apart, not a pass for the Greek-only product): " + _count_line(s.get("english") or {})
    )
    for row in s.get("in_sample") or []:
        lines.append(f"IN-SAMPLE (excluded from the headline): {row.get('id')} {row.get('outcome')}")
    for v, c in sorted((s.get("per_variant") or {}).items()):
        lines.append(f"  variant {v:<12} {_count_line(c)}")
    chance = s.get("gold_in_top4_chance") or {}
    lines += [
        f"gold in top 4 vs random chance {chance.get('random_chance_per_question')} "
        f"({chance.get('index_chunks')} chunks)",
        "counts of one run on an invented corpus; not an accuracy, not a quality claim",
        "kwsub = expected words occur as substrings in the answer: NOT a correctness check",
    ]
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    if hasattr(sys.stdout, "reconfigure"):  # Greek text must not crash a cp1252 console
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    if len(argv) != 2:
        print("usage: python tools/read_smoke_result.py smoke_<stamp>.json", file=sys.stderr)
        return 2
    try:
        rec = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        print(f"cannot read {argv[1]}: {e}", file=sys.stderr)
        return 2
    problems = validate(rec)
    if isinstance(rec, dict):
        try:
            print(render(rec))
        except (AttributeError, TypeError, ValueError):
            problems.append("table could not be rendered (malformed fields)")
    if problems:
        print("\nINVALID:", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        return 1
    print("\nvalid")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
