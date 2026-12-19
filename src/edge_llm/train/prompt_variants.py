"""A1 prompt arms (plan PLAN_a1-a5-scorer-fixes.md, phase 2): the app prompt, an abstractive-instruction variant and
three few-shot variants, composed on top of `rag.prompt.build_prompt` without changing it. Pure: no model, GPU,
network or clock; nothing loads at import.

Arms (ids are fixed; `arm_sha256` is the hash of everything an arm adds to the app prompt):

    p0      the app prompt, byte for byte (control)
    p0-abs  p0 + one extra Greek system line: own words, 1-3 sentences, no copied sentences, cite, keep rule 6
    p1-ext  one answerable example (extractive answer with the disclaimer, the SFT target style)
    p2-ext  p1-ext + one refusal example (answer = the app's refusal sentence)
    p2-abs  like p2-ext, with a short abstractive rewrite as the answerable example's answer (owner-reviewed)

Examples are earlier chatml turns (user = context block + question, assistant = answer + `<|im_end|>`, no think block
in the history); the empty think block stays on the final turn only. An example context holds the gold passage and
one distractor (the distractor first), so the answers cite [2] and the example teaches passage selection.

Data rule: example text comes from the TRAIN side of the old invented set's dev side only (`sft_data.load_old_dev`,
`split == "train"`). The composer reads only `data/train/fewshot_examples.v0.jsonl`; the v1 set is never an input.
Desktop proxy, not a phone measurement. Dev split only: optimistic.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from edge_llm.rag.bm25 import BM25Index
from edge_llm.rag.prompt import ADVICE_DISCLAIMER, NOT_FOUND_SENTENCE, build_prompt, system_message
from edge_llm.train.sft_data import OldDev, needs_disclaimer, render_answer

FEWSHOT_FILE = "data/train/fewshot_examples.v0.jsonl"
ALLOWED_INPUTS = (FEWSHOT_FILE,)
SPLIT_LABEL = "old-dev-train"
ORIGIN = "invented-old-dev-train"
SELECT_SALT = "fewshot-v0"
N_EXAMPLE_PASSAGES = 2  # gold + one distractor
CTX_LIMIT = 4096
N_PREDICT = 384  # the harness value (llama_server.N_PREDICT); a test pins the two together
IM_END = "<|im_end|>"
ASSISTANT_OPEN = "<|im_start|>assistant\n"
SYSTEM_OPEN = "<|im_start|>system\n"
APP_ARM = "app"  # no arm: the harness default, today's cache names

# One extra system line (Greek). "Rule 6" = the closing disclaimer rule of `system_message` (6th line).
ABSTRACTIVE_LINE = (
    "Διατύπωσε την απάντηση με δικά σου λόγια, σε 1-3 προτάσεις, χωρίς να αντιγράφεις ολόκληρες προτάσεις από τα "
    "αποσπάσματα, και παράθεσε την παραπομπή [1], [2]. Ο κανόνας για το κλείσιμο με την ενημερωτική πρόταση "
    "(δόσεις, φυτοφάρμακα, ψεκασμοί, υγεία) ισχύει όπως πριν."
)
KIND_ANSWER = "answerable"
KIND_REFUSAL = "refusal"
ROLE_EXAMPLE, ROLE_SPARE = "example", "spare"


class PromptVariantError(RuntimeError):
    """An arm, an example row or the token budget is not what the protocol requires."""


@dataclass(frozen=True)
class Shot:
    """One example turn pair: the context chunks and question the user turn is built from, and the answer."""

    question: str
    chunks: tuple[str, ...]
    answer: str


@dataclass(frozen=True)
class Arm:
    id: str
    description: str
    system_extra: str | None
    shots: tuple[str, ...]  # "answer_ext" | "answer_abs" | "refusal", in prompt order


ARMS: dict[str, Arm] = {
    a.id: a
    for a in (
        Arm("p0", "0-shot: the app prompt, byte for byte (control)", None, ()),
        Arm("p0-abs", "0-shot + one system line asking for an abstractive answer", ABSTRACTIVE_LINE, ()),
        Arm("p1-ext", "1 answerable example (extractive answer with the disclaimer)", None, ("answer_ext",)),
        Arm("p2-ext", "p1-ext + 1 refusal example", None, ("answer_ext", "refusal")),
        Arm("p2-abs", "1 abstractive answerable example + 1 refusal example", None, ("answer_abs", "refusal")),
    )
}
ARM_IDS = tuple(ARMS)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- example rows


def _rank(key: str) -> str:
    return sha256_text(f"{SELECT_SALT}|{key}")


def _bm25_top(passages: Mapping[str, str], query: str, k: int, exclude: Sequence[str] = ()) -> list[str]:
    ids = [i for i in sorted(passages) if i not in set(exclude)]
    index = BM25Index.build([passages[i] for i in ids])
    return [ids[i] for i, _ in index.top_k(query, k)]


def select_examples(old: OldDev, answers: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The deterministic example rows (no abstractive text yet; see `with_drafts`), from the old dev TRAIN side only:

    - `example`: one Greek answerable question whose answer needs the disclaimer (rank 0 of those, by passage)
    - `refusal`: one Greek near-domain out-of-corpus question, context = the 2 BM25-nearest train passages
    - spares: a second disclaimer question (another passage) and one that does not need it

    Context order is [distractor, gold]; the extractive answer cites [2]."""
    train = {p: t for p, t in old.passages.items() if old.passage_split[p] == "train"}
    pool = [
        q
        for q in old.questions
        if q["split"] == "train" and q["language"] == "el" and q["qid"] in answers  # fmt: skip
    ]
    by_flag: dict[bool, list[dict[str, Any]]] = {True: [], False: []}
    seen: set[tuple[bool, str]] = set()
    for q in sorted(pool, key=lambda q: (_rank(q["gold_id"]), _rank(q["qid"]))):
        flag = bool(answers[q["qid"]]["needs_disclaimer"])
        if (flag, q["gold_id"]) not in seen:  # one question per passage
            seen.add((flag, q["gold_id"]))
            by_flag[flag].append(q)
    if len(by_flag[True]) < 2 or not by_flag[False]:
        raise PromptVariantError("not enough train questions to select the examples")
    rows = []
    for role, q in ((ROLE_EXAMPLE, by_flag[True][0]), (ROLE_SPARE, by_flag[True][1]), (ROLE_SPARE, by_flag[False][0])):
        a = answers[q["qid"]]
        distractor = _bm25_top(train, q["question"], 1, exclude=(q["gold_id"],))[0]
        flag = bool(a["needs_disclaimer"])
        rows.append({
            "id": f"fewshot-{q['qid']}", "kind": KIND_ANSWER, "role": role, "origin": ORIGIN, "split": SPLIT_LABEL,
            "source_qid": q["qid"], "language": "el", "question": q["question"], "gold_id": q["gold_id"],
            "passage_ids": [distractor, q["gold_id"]], "needs_disclaimer": flag,
            "answer_extractive": render_answer(a["answer_sentences"], 2, flag), "answer_abstractive": None,
            "reviewed_by": None,
        })  # fmt: skip
    near = [r for r in old.ooc if r["split"] == "train" and r["language"] == "el" and r["kind"] == "near_domain"]
    r = min(near, key=lambda r: _rank(r["qid"]))
    rows.append({
        "id": f"fewshot-{r['qid']}", "kind": KIND_REFUSAL, "role": ROLE_EXAMPLE, "origin": ORIGIN,
        "split": SPLIT_LABEL, "source_qid": r["qid"], "language": "el", "question": r["question"], "gold_id": None,
        "passage_ids": _bm25_top(train, r["question"], N_EXAMPLE_PASSAGES), "needs_disclaimer": False,
        "answer_extractive": NOT_FOUND_SENTENCE, "answer_abstractive": None, "reviewed_by": None,
    })  # fmt: skip
    return rows


def with_drafts(rows: Sequence[Mapping[str, Any]], drafts: Mapping[str, str]) -> list[dict[str, Any]]:
    """Rows with the authored abstractive answers filled in (by source qid); every draft must match a row."""
    unknown = sorted(set(drafts) - {r["source_qid"] for r in rows})
    if unknown:
        raise PromptVariantError(f"drafts for qids that are not selected: {unknown}")
    return [{**r, "answer_abstractive": drafts.get(r["source_qid"], r["answer_abstractive"])} for r in rows]


def resolve_chunks(row: Mapping[str, Any], passages: Mapping[str, str]) -> tuple[str, ...]:
    missing = [p for p in row["passage_ids"] if p not in passages]
    if missing:
        raise PromptVariantError(f"{row['id']}: passages {missing} are not in the old dev train side")
    return tuple(passages[p] for p in row["passage_ids"])


def validate_rows(rows: Sequence[Mapping[str, Any]], passages: Mapping[str, str]) -> None:
    """Structure, context size, answer content and the disclaimer rule. `passages` = old dev TRAIN passages only."""
    kinds = [(r["kind"], r["role"]) for r in rows]
    if kinds.count((KIND_ANSWER, ROLE_EXAMPLE)) != 1 or kinds.count((KIND_REFUSAL, ROLE_EXAMPLE)) != 1:
        raise PromptVariantError("exactly one answerable example and one refusal example are required")
    for r in rows:
        chunks = resolve_chunks(r, passages)
        if len(chunks) != N_EXAMPLE_PASSAGES or r["split"] != SPLIT_LABEL or r["language"] != "el":
            raise PromptVariantError(f"{r['id']}: wants {N_EXAMPLE_PASSAGES} train passages and a Greek question")
        for field in ("answer_extractive", "answer_abstractive"):
            text = r[field]
            if text is not None and ("<|" in text or "|>" in text or not text.strip()):
                raise PromptVariantError(f"{r['id']}: {field} is empty or holds control tokens")
        if r["kind"] == KIND_ANSWER:
            gold = passages[r["gold_id"]]
            expected = needs_disclaimer(f"{r['question']} {gold}")
            for field in ("answer_extractive", "answer_abstractive"):
                text = r[field]
                if text is not None and expected != (ADVICE_DISCLAIMER in text):
                    raise PromptVariantError(
                        f"{r['id']}: {field} must {'carry' if expected else 'omit'} the disclaimer"
                    )
            if r["needs_disclaimer"] != expected:
                raise PromptVariantError(f"{r['id']}: needs_disclaimer differs from the rule-6 heuristic")
        elif r["answer_extractive"] != NOT_FOUND_SENTENCE:
            raise PromptVariantError(f"{r['id']}: a refusal example answers with the app's refusal sentence")


def dump_rows(rows: Sequence[Mapping[str, Any]]) -> str:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def load_rows(root: Path) -> list[dict[str, Any]]:
    """The committed example rows (the only file the composer reads)."""
    text = (Path(root) / FEWSHOT_FILE).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


# ---------------------------------------------------------------- arms


def abstractive_review_open(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """Ids of the abstractive answers the owner has not reviewed yet (p2-abs may not run while this is non-empty)."""
    return [r["id"] for r in rows if r["role"] == ROLE_EXAMPLE and r["answer_abstractive"] and not r["reviewed_by"]]


def shots_for(arm: Arm, rows: Sequence[Mapping[str, Any]], passages: Mapping[str, str]) -> tuple[Shot, ...]:
    """The example turns of an arm, in prompt order. `passages` = old dev train passages (id -> text)."""
    by_kind = {r["kind"]: r for r in rows if r["role"] == ROLE_EXAMPLE}
    out = []
    for spec in arm.shots:
        row = by_kind[KIND_REFUSAL if spec == "refusal" else KIND_ANSWER]
        answer = row["answer_abstractive"] if spec == "answer_abs" else row["answer_extractive"]
        if not answer:
            raise PromptVariantError(f"{row['id']}: no text for {spec}")
        out.append(Shot(row["question"], resolve_chunks(row, passages), answer))
    return tuple(out)


def _head() -> str:
    return f"{SYSTEM_OPEN}{system_message()}{IM_END}\n"


def _turn(shot: Shot) -> str:
    """User turn of the shot (built by the app builder, so the sanitising is identical) + its assistant turn."""
    user = build_prompt(shot.question, shot.chunks)[len(_head()) :]
    user_turn = user.partition(ASSISTANT_OPEN)[0]
    return f"{user_turn}{ASSISTANT_OPEN}{shot.answer}{IM_END}\n"


def compose(arm: Arm, question: str, chunks: Sequence[str], shots: Sequence[Shot] = ()) -> str:
    """The prompt of `arm` for one job. `p0` is `build_prompt(question, chunks)` itself; every arm ends with the
    identical final user turn and the app's empty think block."""
    base = build_prompt(question, chunks)
    if arm.id == "p0":
        return base
    if len(shots) != len(arm.shots):
        raise PromptVariantError(f"{arm.id} takes {len(arm.shots)} example(s), got {len(shots)}")
    head = _head()
    if not base.startswith(head):
        raise PromptVariantError("the app prompt no longer starts with the system turn this composer expects")
    final_turn = base[len(head) :]
    system = system_message() + (f"\n{arm.system_extra}" if arm.system_extra else "")
    return f"{SYSTEM_OPEN}{system}{IM_END}\n{''.join(_turn(s) for s in shots)}{final_turn}"


def arm_sha256(arm: Arm, shots: Sequence[Shot]) -> str:
    """Hash of what the arm adds to the app prompt: its id, extra system line and example turns (chunks + answers)."""
    payload = {
        "id": arm.id, "system_extra": arm.system_extra,
        "shots": [{"question": s.question, "chunks": list(s.chunks), "answer": s.answer} for s in shots],
    }  # fmt: skip
    return sha256_text(json.dumps(payload, sort_keys=True, ensure_ascii=False))


def apply_arm(jobs: Sequence[Any], arm: Arm, shots: Sequence[Shot]) -> list[Any]:
    """Jobs (`task_eval.Job`) with the arm's prompt and prompt hash; everything else is unchanged."""
    out = []
    for j in jobs:
        prompt = compose(arm, j.question, j.context, shots)
        out.append(dataclasses.replace(j, prompt=prompt, prompt_sha256=sha256_text(prompt)))
    return out


# ---------------------------------------------------------------- token budget


def token_stats(prompts: Sequence[str], encode: Callable[[str], list[int]]) -> dict[str, float | int]:
    """Prompt length in tokens (the model's own tokenizer, chatml special tokens included)."""
    sizes = [len(encode(p)) for p in prompts]
    return {"n": len(sizes), "mean": round(sum(sizes) / len(sizes), 1), "min": min(sizes), "max": max(sizes)}


def check_budget(max_prompt_tokens: int, n_predict: int = N_PREDICT, ctx: int = CTX_LIMIT) -> int:
    """Tokens left in the context after the longest prompt and a full answer; PromptVariantError when negative."""
    room = ctx - n_predict - max_prompt_tokens
    if room < 0:
        raise PromptVariantError(
            f"longest prompt {max_prompt_tokens} + n_predict {n_predict} exceeds the context {ctx} by {-room} tokens"
        )
    return room
