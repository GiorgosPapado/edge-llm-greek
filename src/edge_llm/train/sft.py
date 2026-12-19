"""SFT trainer core (phase A3b): answer-only loss masking, dataset loading, device check, early stopping, the loop.

Nothing here loads torch, peft or transformers at import time: the torch parts import lazily inside the functions that
need them, so `plan` and the pure unit tests run without weights, a GPU or even torch. The orchestration that loads a
real model and writes the run report is in `edge_llm.train.sft_run`.

Loss rule: the prompt (system + context + question + the assistant header) is masked to -100; only the answer tokens,
including the closing `<|im_end|>`, carry loss. A custom loop is used instead of `transformers.Trainer` (deviation from
the plan text) so the masking, the per-epoch validation, the early stop on val loss and the exact seeding are all
visible and unit-testable.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from edge_llm.rag.prompt import ADVICE_DISCLAIMER
from edge_llm.train import sft_data
from edge_llm.train.config import MAX_CONFIGS_PER_MODEL, TrainConfig, check_config_budget
from edge_llm.train.sft_build import percentiles

IM_END = "<|im_end|>"
MAX_SMOKE_STEPS = 50  # a --max-steps run above this is not a smoke run and is refused (no bypass)
_MARKER = re.compile(r"(\[\d+\])")
IGNORE = -100
MEMORISATION_LOSS = 0.05  # train loss below this is flagged in the run report
GRAD_CLIP = 1.0
WARMUP_FRACTION = 0.1
LORA_DROPOUT = 0.05
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")  # the estimator's 7
Encode = Callable[[str], list[int]]


class SftTrainError(RuntimeError):
    """The data, the device or a pre-condition of the SFT trainer is not what the protocol requires."""


# ---------------------------------------------------------------- planned configs (<= 3 per model)


def planned_configs(model_id: str, revision: str, **overrides: Any) -> list[TrainConfig]:
    """The at most MAX_CONFIGS_PER_MODEL configs per model, a corner-free subset of r in {8, 16} x lr in {1e-4, 2e-4}
    (alpha = 2r): the default first, then one step in r and one step in lr."""
    grid = ((16, 2e-4), (8, 2e-4), (16, 1e-4))
    configs = [
        TrainConfig(model_id=model_id, revision=revision, r=r, alpha=2 * r, lr=lr, **overrides) for r, lr in grid
    ]
    assert len(configs) <= MAX_CONFIGS_PER_MODEL
    check_config_budget(configs)
    return configs


def config_hash(cfg: TrainConfig) -> str:
    return hashlib.sha256(cfg.model_dump_json().encode("utf-8")).hexdigest()


def run_id(cfg: TrainConfig) -> str:
    return f"{cfg.model_id}-r{cfg.r}-lr{cfg.lr:g}-s{cfg.seed}-{config_hash(cfg)[:8]}"


def budget_key(c: TrainConfig | Mapping[str, Any]) -> tuple[str, int, int, float]:
    """The hyper-config identity for the budget: (model_id, r, alpha, lr). Seeds, epochs, max_seq, batch size, device
    and the like are NOT part of it: another seed is a replicate of the same config, not a new config."""
    get = c.get if isinstance(c, Mapping) else lambda k: getattr(c, k)
    return str(get("model_id")), int(get("r")), int(get("alpha")), float(get("lr"))


def check_history_budget(history: Sequence[Mapping[str, Any]], cfg: TrainConfig) -> None:
    """`history` = the budget entries (dicts with model_id, r, alpha, lr) of every earlier non-smoke run that started,
    crashed ones included. Refuse a config that would be the 4th distinct (model_id, r, alpha, lr) for its model (the
    dev set must not be tuned to death); a new seed of a known config is fine."""
    keys = {budget_key(h) for h in history} | {budget_key(cfg)}
    mine = sorted(k for k in keys if k[0] == cfg.model_id)
    if len(mine) > MAX_CONFIGS_PER_MODEL:
        raise SftTrainError(
            f"{len(mine)} hyper-configs (model_id, r, alpha, lr) for {cfg.model_id!r}; at most {MAX_CONFIGS_PER_MODEL} "
            f"are allowed (seeds are replicates). Known: {mine}"
        )


def check_smoke_steps(max_steps: int | None) -> None:
    """--max-steps marks a smoke run, which is excluded from the budget: it must be small (1..MAX_SMOKE_STEPS)."""
    if max_steps is not None and not 1 <= max_steps <= MAX_SMOKE_STEPS:
        raise SftTrainError(
            f"--max-steps {max_steps} is outside 1..{MAX_SMOKE_STEPS}: a smoke run is capped, and a longer run is a "
            "real run that counts against the config budget (drop --max-steps)"
        )


def check_clean_git(sha: str, allow_dirty: bool) -> dict[str, Any]:
    """A non-smoke run needs a clean, known git sha (the report must name the code that produced it)."""
    clean = sha != "unknown" and not sha.endswith("-dirty")
    if not clean and not allow_dirty:
        raise SftTrainError(
            f"git state is {sha!r}: commit the tree first, or pass --allow-dirty (recorded in the report)"
        )
    return {"git_sha": sha, "clean": clean, "dirty_override": (not clean) and allow_dirty}


def ensure_under(path: Path, root: Path) -> Path:
    """Resolve `path` and require it to be inside `root` (adapters and checkpoints go under runs/ only)."""
    resolved, base = path.resolve(), root.resolve()
    if resolved != base and base not in resolved.parents:
        raise SftTrainError(f"output directory {resolved} is outside {base}: adapters are written under runs/ only")
    return resolved


# ---------------------------------------------------------------- device


def check_device(requested: str, cuda_available: bool, n_cuda: int) -> str:
    """Validate an explicit device. CUDA requested but absent is an error (no silent CPU fallback for training)."""
    if requested == "cpu":
        return "cpu"
    if not cuda_available:
        raise SftTrainError(
            f"device {requested!r} requested but CUDA is not available to torch. Install the CUDA wheel "
            "(pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126), check nvidia-smi, "
            "or pass --device cpu explicitly (CPU training is only sensible for the tiny unit-test model)."
        )
    match = re.fullmatch(r"cuda(?::(\d+))?", requested)
    index = int(match.group(1)) if match and match.group(1) else 0
    if index >= n_cuda:
        raise SftTrainError(f"device {requested!r} requested but only {n_cuda} CUDA device(s) are visible")
    return f"cuda:{index}"


def resolve_device(requested: str) -> str:
    """check_device against the real torch (imports torch lazily)."""
    import torch

    return check_device(requested, torch.cuda.is_available(), torch.cuda.device_count())


# ---------------------------------------------------------------- dataset


@dataclass(frozen=True)
class DatasetInfo:
    path: str
    sha256: str
    manifest_path: str
    manifest_sha256_match: bool
    answers_sha256: str
    answers_sha256_match: bool
    answers_review_status: str  # recomputed at load from the answers file and its status document
    manifest_review_status: str  # what the (copied) manifest field says; informational only
    unreviewed: bool
    train: tuple[dict[str, Any], ...]
    val: tuple[dict[str, Any], ...]

    def summary(self) -> dict[str, Any]:
        return {
            "path": self.path, "sha256": self.sha256, "manifest": self.manifest_path,
            "manifest_sha256_match": self.manifest_sha256_match, "answers_sha256": self.answers_sha256,
            "answers_sha256_match": self.answers_sha256_match,
            "answers_review_status": self.answers_review_status,
            "manifest_review_status_copy": self.manifest_review_status, "unreviewed": self.unreviewed,
            "n_train": len(self.train), "n_val": len(self.val),
        }  # fmt: skip


def load_dataset(path: Path, rel: str | None = None, answers_path: Path | None = None) -> DatasetInfo:
    """Read the A2b JSONL (`prompt` is chat-template-ready, `completion` ends with <|im_end|>, `split` train/val) and
    its `<stem>.manifest.json`. The dataset sha256 must equal the manifest's. The answers file (default: the committed
    `sft_answers.v0.jsonl` next to the dataset) is re-hashed against the manifest's `answers_sha256` and the review
    status is recomputed from it and its status document; the manifest's copied status field is not trusted."""
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    manifest = path.with_name(path.name.removesuffix(".jsonl") + ".manifest.json")
    if not manifest.is_file():
        raise SftTrainError(f"dataset manifest missing: {manifest}")
    results = json.loads(manifest.read_text(encoding="utf-8"))["results"]
    if results.get("dataset_sha256") != sha:
        raise SftTrainError(
            f"{path.name} sha256 {sha[:12]} differs from its manifest {str(results.get('dataset_sha256'))[:12]}"
        )
    answers = answers_path or path.with_name(Path(sft_data.ANSWERS_FILE).name)
    if not answers.is_file():
        raise SftTrainError(f"answers file missing: {answers} (needed to verify the answers hash and review status)")
    answers_raw = answers.read_bytes()
    answers_sha = hashlib.sha256(answers_raw).hexdigest()
    if results.get("answers_sha256") != answers_sha:
        raise SftTrainError(
            f"{answers.name} sha256 {answers_sha[:12]} differs from the manifest answers_sha256 "
            f"{str(results.get('answers_sha256'))[:12]}: rebuild the dataset"
        )
    status_file = answers.with_name(answers.name.removesuffix(".jsonl") + ".review_status.json")
    status_doc = json.loads(status_file.read_text(encoding="utf-8")) if status_file.is_file() else None
    status = sft_data.review_status(answers_raw.decode("utf-8"), status_doc)
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    for need in ("id", "split", "prompt", "completion"):
        if any(need not in r for r in rows):
            raise SftTrainError(f"dataset rows without {need!r}")
    return DatasetInfo(
        path=rel or str(path), sha256=sha, manifest_path=manifest.name, manifest_sha256_match=True,
        answers_sha256=answers_sha, answers_sha256_match=True, answers_review_status=status,
        manifest_review_status=str(results.get("answers_review_status", "unreviewed")),
        unreviewed=status != "spot-checked",
        train=tuple(r for r in rows if r["split"] == "train"), val=tuple(r for r in rows if r["split"] == "val"),
    )  # fmt: skip


def answer_regions(encode: Encode, completion: str, kind: str = "answer") -> list[str]:
    """A region name per answer token: copied_text, marker ([n]), disclaimer, im_end for an answer; refusal_text and
    im_end for a refusal. Boundaries come from tokenising character prefixes, so with a merging tokenizer a token that
    straddles a boundary goes to the region where it ends (the final <|im_end|> is exact: it is one special token)."""
    n = len(encode(completion))
    has_end = completion.endswith(IM_END)
    body = completion.removesuffix(IM_END)
    segs: list[tuple[str, str]] = []
    if kind != "answer":
        segs.append(("refusal_text", body))
    else:
        cut = body.rfind(ADVICE_DISCLAIMER) if ADVICE_DISCLAIMER in body else len(body)
        for i, piece in enumerate(_MARKER.split(body[:cut])):
            segs.append(("marker" if i % 2 else "copied_text", piece))
        segs.append(("disclaimer", body[cut:]))
    regions: list[str] = []
    end_char, limit = 0, n - 1 if has_end else n
    for name, text in segs:
        end_char += len(text)
        if not text:
            continue
        bound = min(max(len(encode(completion[:end_char])), len(regions)), limit)
        regions += [name] * (bound - len(regions))
    tail = "im_end" if has_end else (regions[-1] if regions else "copied_text")
    return regions + [tail] * (n - len(regions))


def encode_example(encode: Encode, example: Mapping[str, Any], max_seq: int) -> dict[str, Any]:
    """Token ids and labels: prompt tokens are IGNORE, answer tokens are the labels. The prompt and the answer are
    tokenised separately (generation continues after a tokenised prompt too). Too long is an error, never a silent
    truncation of the prompt. Also carries `kind` and a per-token `regions` list ("" on the prompt) for the evaluation
    breakdowns."""
    prompt, answer = encode(example["prompt"]), encode(example["completion"])
    if not answer:
        raise SftTrainError(f"example {example.get('id')} has an empty answer")
    ids = prompt + answer
    if len(ids) > max_seq:
        raise SftTrainError(f"example {example.get('id')} has {len(ids)} tokens > max_seq {max_seq}")
    kind = str(example.get("kind", "answer"))
    return {
        "input_ids": ids, "labels": [IGNORE] * len(prompt) + answer, "kind": kind,
        "regions": [""] * len(prompt) + answer_regions(encode, example["completion"], kind),
    }  # fmt: skip


def token_parity(
    encode: Encode, examples: Sequence[Mapping[str, Any]], max_seq: int, im_end_id: int | None
) -> dict[str, Any]:  # fmt: skip
    """Real-tokenizer checks over ALL examples (no sampling): encode(prompt + completion) must equal encode(prompt) +
    encode(completion) (the trainer tokenises separately; a mismatch means the model is trained on a sequence the
    string-joined form would not produce), the last label must be the single-token <|im_end|>, and nothing exceeds
    max_seq. Returns counts and length percentiles; `ok` is False on any failure (see `check_token_parity`)."""
    mismatches, bad_end, too_long, lengths, prompts, answers = [], [], [], [], [], []
    end_ids = encode(IM_END)
    im_end_single = len(end_ids) == 1 and im_end_id is not None and end_ids[0] == im_end_id
    for e in examples:
        p, c = encode(e["prompt"]), encode(e["completion"])
        full = encode(e["prompt"] + e["completion"])
        if full != p + c:
            mismatches.append(e["id"])
        if not c or c[-1] != im_end_id:
            bad_end.append(e["id"])
        if len(p) + len(c) > max_seq:
            too_long.append(e["id"])
        lengths.append(len(p) + len(c))
        prompts.append(len(p))
        answers.append(len(c))
    return {
        "n_examples": len(examples), "max_seq": max_seq, "im_end_id": im_end_id, "im_end_single_token": im_end_single,
        "tokenisation_mismatches": len(mismatches), "mismatch_ids": mismatches[:10],
        "last_label_not_im_end": len(bad_end), "last_label_bad_ids": bad_end[:10],
        "over_max_seq": len(too_long), "over_max_seq_ids": too_long[:10],
        "token_percentiles": percentiles(lengths), "prompt_token_percentiles": percentiles(prompts),
        "answer_token_percentiles": percentiles(answers),
    }  # fmt: skip


def check_token_parity(stats: Mapping[str, Any], allow_mismatch: bool = False) -> dict[str, Any]:
    """Fail on any parity problem; a boundary-merge mismatch may be tolerated with the explicit flag (recorded), but a
    wrong end token or an over-length example never is."""
    problems = []
    if not stats["im_end_single_token"]:
        problems.append("<|im_end|> is not a single token equal to the tokenizer's id")
    if stats["last_label_not_im_end"]:
        problems.append(f"{stats['last_label_not_im_end']} examples do not end with <|im_end|>")
    if stats["over_max_seq"]:
        problems.append(f"{stats['over_max_seq']} examples exceed max_seq {stats['max_seq']}")
    mism = stats["tokenisation_mismatches"]
    if mism and not allow_mismatch:
        problems.append(
            f"{mism} examples where encode(prompt+completion) != encode(prompt)+encode(completion) "
            f"(ids {stats['mismatch_ids'][:3]}); --allow-token-mismatch tolerates this and records it"
        )
    if problems:
        raise SftTrainError("tokenizer parity failed: " + "; ".join(problems))
    return {**stats, "mismatch_tolerated": bool(mism and allow_mismatch), "ok": not mism}


def encode_all(encode: Encode, examples: Sequence[Mapping[str, Any]], max_seq: int) -> list[dict[str, Any]]:
    return [encode_example(encode, e, max_seq) for e in examples]


def collate(items: Sequence[Mapping[str, Any]], pad_id: int) -> dict[str, list[list[int]]]:
    """Right-pad a batch: input ids with pad_id, labels with IGNORE, attention mask 0 on the padding."""
    width = max(len(i["input_ids"]) for i in items)
    pad = lambda seq, v: list(seq) + [v] * (width - len(seq))  # noqa: E731
    return {
        "input_ids": [pad(i["input_ids"], pad_id) for i in items],
        "labels": [pad(i["labels"], IGNORE) for i in items],
        "attention_mask": [pad([1] * len(i["input_ids"]), 0) for i in items],
    }


# ---------------------------------------------------------------- early stopping, flags


@dataclass
class EarlyStopper:
    """Stop when val loss has not improved for `patience` consecutive epochs."""

    patience: int
    best: float = math.inf
    best_epoch: int = 0
    bad: int = 0

    def update(self, epoch: int, val_loss: float) -> tuple[bool, bool]:
        """Return (improved, stop)."""
        if val_loss < self.best:
            self.best, self.best_epoch, self.bad = val_loss, epoch, 0
            return True, False
        self.bad += 1
        return False, self.bad >= self.patience


def memorisation_epochs(train_losses: Sequence[float]) -> list[int]:
    """1-based epochs whose mean train loss is below MEMORISATION_LOSS."""
    return [i + 1 for i, v in enumerate(train_losses) if v < MEMORISATION_LOSS]


# ---------------------------------------------------------------- torch part (lazy)


def seed_everything(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def masked_loss(logits: Any, labels: Any) -> Any:
    """Mean cross-entropy over the positions whose (shifted) label is not IGNORE; logits are upcast to fp32."""
    import torch.nn.functional as F

    shift_logits = logits[:, :-1, :].float().reshape(-1, logits.shape[-1])
    shift_labels = labels[:, 1:].reshape(-1)
    return F.cross_entropy(shift_logits, shift_labels, ignore_index=IGNORE)


def lora_config(cfg: TrainConfig) -> Any:
    from peft import LoraConfig

    return LoraConfig(
        r=cfg.r, lora_alpha=cfg.alpha, lora_dropout=LORA_DROPOUT, target_modules=list(LORA_TARGETS),
        bias="none", task_type="CAUSAL_LM",
    )  # fmt: skip


def attach_lora(model: Any, cfg: TrainConfig) -> Any:
    from peft import get_peft_model

    return get_peft_model(model, lora_config(cfg))


def _tensors(batch: Mapping[str, list[list[int]]], device: str) -> dict[str, Any]:
    import torch

    return {k: torch.tensor(v, dtype=torch.long, device=device) for k, v in batch.items()}


def answer_positions(labels: Any) -> Any:
    """Sequence positions p (1-D tensor) whose next-token label labels[:, p + 1] is an answer token in at least one
    row of the batch. Only these positions need logits."""
    idx = (labels[:, 1:] != IGNORE).any(dim=0).nonzero(as_tuple=True)[0]
    if idx.numel() == 0:
        raise SftTrainError("a batch without any answer token")
    return idx


def answer_token_losses(model: Any, t: Mapping[str, Any]) -> tuple[Any, Any, Any]:
    """Per-token cross-entropy at the answer positions only: (losses (B, K), answer mask (B, K), positions (K,)).
    The lm_head runs on the K answer positions (`logits_to_keep`), so the full-length fp32 logits are never built;
    the masking semantics are identical to `masked_loss` on the full logits."""
    import torch.nn.functional as F

    idx = answer_positions(t["labels"])
    logits = model(input_ids=t["input_ids"], attention_mask=t["attention_mask"], logits_to_keep=idx).logits
    labels = t["labels"][:, idx + 1]
    flat = F.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index=IGNORE, reduction="none"
    )
    return flat.reshape(labels.shape), labels != IGNORE, idx


def _forward_loss(model: Any, batch: Mapping[str, list[list[int]]], device: str) -> Any:
    losses, mask, _ = answer_token_losses(model, _tensors(batch, device))
    return losses.sum() / mask.sum()


def _add(table: dict[str, list[float]], key: str, value: float) -> None:
    acc = table.setdefault(key, [0.0, 0])
    acc[0] += value
    acc[1] += 1


def _tally(table: Mapping[str, list[float]]) -> dict[str, dict[str, float]]:
    return {k: {"loss": v[0] / v[1], "n_tokens": int(v[1])} for k, v in sorted(table.items())}


def evaluate_detailed(
    model: Any, items: Sequence[Mapping[str, Any]], cfg: TrainConfig, device: str, pad_id: int
) -> dict[str, Any]:  # fmt: skip
    """Mean loss per answer token (token-weighted over all items) and the same split per example kind and per
    answer-token region (needs `kind` / `regions` on the items, as `encode_example` writes them)."""
    import torch

    model.eval()
    kinds: dict[str, list[float]] = {}
    regions: dict[str, list[float]] = {}
    total, count = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(items), cfg.batch_size):
            chunk = items[i : i + cfg.batch_size]
            losses, _mask, idx = answer_token_losses(model, _tensors(collate(chunk, pad_id), device))
            rows, positions = losses.cpu().tolist(), (idx + 1).cpu().tolist()
            for item, row in zip(chunk, rows, strict=True):
                for pos, value in zip(positions, row, strict=True):
                    if pos < len(item["labels"]) and item["labels"][pos] != IGNORE:
                        _add(kinds, str(item.get("kind", "answer")), value)
                        _add(regions, str(item["regions"][pos]) if "regions" in item else "unknown", value)
                        total, count = total + value, count + 1
    return {"loss": total / max(count, 1), "n_tokens": count, "per_kind": _tally(kinds), "per_region": _tally(regions)}


def evaluate(model: Any, items: Sequence[Mapping[str, Any]], cfg: TrainConfig, device: str, pad_id: int) -> float:
    """Mean val loss, weighted by answer tokens."""
    return float(evaluate_detailed(model, items, cfg, device, pad_id)["loss"])


def dtype_report(model: Any) -> dict[str, Any]:
    """Which dtypes the frozen base weights and the trainable (LoRA) parameters actually have. No torch.autocast is
    used anywhere in this trainer: the dtype of each parameter is the compute dtype of its matmuls."""
    params = list(model.parameters())
    return {
        "base_weights_dtype": sorted({str(p.dtype) for p in params if not p.requires_grad}),
        "trainable_adapter_dtype": sorted({str(p.dtype) for p in params if p.requires_grad}),
        "autocast": "none (no torch.autocast; each parameter computes in its own dtype)",
        "loss_dtype": "float32 (logits upcast before the cross-entropy)",
    }


def write_adapter_meta(adapter_dir: Path, meta: Mapping[str, Any]) -> Path:
    """`adapter_meta.json` next to the adapter: carries `unreviewed` so a downstream export cannot lose it."""
    adapter_dir.mkdir(parents=True, exist_ok=True)
    path = adapter_dir / "adapter_meta.json"
    path.write_text(json.dumps(dict(meta), indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    return path


@dataclass
class LoopResult:
    epochs: list[dict[str, Any]] = field(default_factory=list)
    step_losses: list[float] = field(default_factory=list)
    step0_val: dict[str, Any] | None = None  # the untuned model's validation loss (before the first update)
    best_epoch: int = 0
    best_val_loss: float = math.inf
    stopped_early: bool = False
    truncated_by_max_steps: bool = False
    optimizer_steps: int = 0
    memorisation_epochs: list[int] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "memorisation_flag": bool(self.memorisation_epochs)}


def _schedule(total_steps: int) -> Callable[[int], float]:
    warm = max(1, round(WARMUP_FRACTION * total_steps))

    def factor(step: int) -> float:
        if step < warm:
            return (step + 1) / warm
        return max(0.0, (total_steps - step) / max(total_steps - warm, 1))

    return factor


def _steps_per_epoch(n_items: int, cfg: TrainConfig) -> int:
    return math.ceil(math.ceil(n_items / cfg.batch_size) / cfg.grad_accum)


def group_sizes(n_batches: int, grad_accum: int) -> list[int]:
    """Size of every accumulation group of an epoch: grad_accum each, the last one possibly smaller."""
    full, rest = divmod(n_batches, grad_accum)
    return [grad_accum] * full + ([rest] if rest else [])


def _train_epoch(
    model: Any, opt: Any, sched: Any, order: list[list[Mapping[str, Any]]], cfg: TrainConfig,
    device: str, pad_id: int, steps_left: int, res: LoopResult,
) -> float:  # fmt: skip
    """One pass over the (shuffled) batches; returns the mean micro-batch train loss. Steps the optimiser after every
    accumulation group (the last one may be partial and is divided by its own size), at most `steps_left` times."""
    import torch

    model.train()
    losses: list[float] = []
    sizes = group_sizes(len(order), cfg.grad_accum)
    pos = 0
    for size in sizes:
        for batch in order[pos : pos + size]:
            loss = _forward_loss(model, collate(batch, pad_id), device)
            (loss / size).backward()
            losses.append(loss.item())
        pos += size
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], GRAD_CLIP)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        res.optimizer_steps += 1
        res.step_losses.append(sum(losses[-size:]) / size)
        steps_left -= 1
        if steps_left <= 0:
            break
    return sum(losses) / len(losses)


def train_loop(
    model: Any, train: Sequence[Mapping[str, Any]], val: Sequence[Mapping[str, Any]], cfg: TrainConfig,
    device: str, pad_id: int, save_best: Callable[[], None] | None = None, max_steps: int | None = None,
) -> LoopResult:  # fmt: skip
    """Train the (peft-wrapped) model: AdamW on the trainable params, warm-up + linear decay, grad clipping. The
    untuned (step 0) validation loss is recorded first, then the val loss after every epoch, each split per kind and
    per answer-token region. Early stop on the val loss (`save_best` is called whenever it improves). The val loss is
    an overfitting alarm only; it must not be used to choose among configs."""
    import torch

    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise SftTrainError("the model has no trainable parameters (LoRA not attached?)")
    per_epoch = _steps_per_epoch(len(train), cfg)
    total = min(per_epoch * cfg.epochs, max_steps or 10**9)
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _schedule(total))
    stopper, res = EarlyStopper(cfg.early_stop_patience), LoopResult()
    res.step0_val = evaluate_detailed(model, val, cfg, device, pad_id)
    for epoch in range(1, cfg.epochs + 1):
        t0 = time.monotonic()
        rng = random.Random(cfg.seed * 1000 + epoch)
        idx = list(range(len(train)))
        rng.shuffle(idx)
        order = [[train[j] for j in idx[i : i + cfg.batch_size]] for i in range(0, len(idx), cfg.batch_size)]
        train_loss = _train_epoch(model, opt, sched, order, cfg, device, pad_id, total - res.optimizer_steps, res)
        vres = evaluate_detailed(model, val, cfg, device, pad_id)
        improved, stop = stopper.update(epoch, vres["loss"])
        if improved and save_best is not None:
            save_best()
        res.epochs.append({
            "epoch": epoch, "train_loss": train_loss, "val_loss": vres["loss"], "improved": improved,
            "val_per_kind": vres["per_kind"], "val_per_region": vres["per_region"],
            "optimizer_steps_total": res.optimizer_steps, "seconds": round(time.monotonic() - t0, 2),
        })  # fmt: skip
        if res.optimizer_steps >= total:
            break
        if stop:
            res.stopped_early = epoch < cfg.epochs
            break
    res.truncated_by_max_steps = max_steps is not None and total < per_epoch * cfg.epochs
    res.best_epoch, res.best_val_loss = stopper.best_epoch, stopper.best
    res.memorisation_epochs = memorisation_epochs([e["train_loss"] for e in res.epochs])
    return res
