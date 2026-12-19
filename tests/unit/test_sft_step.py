"""A3b trainer tests: answer-only loss masking (char tokenizer, no weights), device check, dataset loading, early
stopping and a tiny random Qwen3 on CPU (importorskip torch/peft/transformers). Greek, English and Greeklish cases."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from edge_llm.rag.prompt import ADVICE_DISCLAIMER
from edge_llm.train import sft, sft_run
from edge_llm.train.config import TrainConfig
from edge_llm.train.memory import estimate

ROOT = Path(__file__).resolve().parents[2]
SHA = "a" * 40
VOCAB = 1002


def char_encode(text: str) -> list[int]:
    """Fake tokenizer: one token per character (ids 2..1001); 0 is padding."""
    return [ord(c) % 1000 + 2 for c in text]


CASES = {
    "el": ("<|im_start|>user\nΠότε κλαδεύω την ελιά;<|im_end|>\n<|im_start|>assistant\n", "Τον χειμώνα [1].<|im_end|>"),
    "en": (
        "<|im_start|>user\nWhen do I prune olive trees?<|im_end|>\n<|im_start|>assistant\n",
        "In winter [1].<|im_end|>",
    ),
    "greeklish": (
        "<|im_start|>user\nPote kladevo tin elia;<|im_end|>\n<|im_start|>assistant\n",
        "Ton cheimona [1].<|im_end|>",
    ),
}


def cfg(**kw: object) -> TrainConfig:
    base = {"model_id": "tiny", "revision": SHA, "device": "cpu", "r": 4, "alpha": 8, "lr": 5e-3, "epochs": 3,
            "max_seq": 256, "batch_size": 1, "grad_accum": 1, "seed": 0}  # fmt: skip
    return TrainConfig(**{**base, **kw})


# ------------------------------------------------------------------ masking (pure)


@pytest.mark.parametrize("script", sorted(CASES))
def test_prompt_masked_answer_kept(script: str) -> None:
    prompt, answer = CASES[script]
    enc = sft.encode_example(char_encode, {"id": script, "prompt": prompt, "completion": answer}, 256)
    n = len(prompt)
    assert enc["input_ids"] == char_encode(prompt + answer)
    assert enc["labels"][:n] == [sft.IGNORE] * n
    assert enc["labels"][n:] == char_encode(answer)
    assert enc["labels"][-1] == char_encode("<|im_end|>")[-1]  # the end-of-turn closes the answer


def test_too_long_and_empty_answer_are_errors() -> None:
    prompt, answer = CASES["el"]
    with pytest.raises(sft.SftTrainError, match="max_seq"):
        sft.encode_example(char_encode, {"id": "x", "prompt": prompt, "completion": answer}, 20)
    with pytest.raises(sft.SftTrainError, match="empty answer"):
        sft.encode_example(char_encode, {"id": "x", "prompt": prompt, "completion": ""}, 256)


def test_collate_pads_labels_with_ignore() -> None:
    items = [{"input_ids": [5, 6, 7], "labels": [-100, 6, 7]}, {"input_ids": [5, 6], "labels": [-100, 6]}]
    b = sft.collate(items, pad_id=0)
    assert b["input_ids"][1] == [5, 6, 0]
    assert b["labels"][1] == [-100, 6, -100]
    assert b["attention_mask"] == [[1, 1, 1], [1, 1, 0]]


# ------------------------------------------------------------------ device, paths, budget, flags


def test_device_cpu_is_explicit_and_cuda_absent_is_an_error() -> None:
    assert sft.check_device("cpu", False, 0) == "cpu"
    with pytest.raises(sft.SftTrainError, match="CUDA is not available.*--device cpu"):
        sft.check_device("cuda:0", False, 0)
    assert sft.check_device("cuda", True, 1) == "cuda:0"
    with pytest.raises(sft.SftTrainError, match="only 1 CUDA"):
        sft.check_device("cuda:3", True, 1)


def test_outputs_only_under_runs(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    assert sft.ensure_under(runs / "sft" / "a", runs)
    with pytest.raises(sft.SftTrainError, match="under runs/"):
        sft.ensure_under(tmp_path / "elsewhere", runs)
    with pytest.raises(sft.SftTrainError):
        sft.ensure_under(runs / ".." / "elsewhere", runs)


def test_planned_configs_within_budget_and_history_refuses_fourth() -> None:
    planned = sft.planned_configs("qwen3-1.7b", SHA)
    assert len(planned) == sft.MAX_CONFIGS_PER_MODEL
    assert {(c.r, c.lr) for c in planned} <= {(r, lr) for r in (8, 16) for lr in (1e-4, 2e-4)}
    history = [c.model_dump() for c in planned]
    sft.check_history_budget(history, planned[0])  # a repeat is not a new config
    with pytest.raises(sft.SftTrainError, match="at most 3"):
        sft.check_history_budget(history, cfg(model_id="qwen3-1.7b", r=8, lr=1e-4))
    sft.check_history_budget(history, cfg(model_id="qwen3-0.6b", r=8, lr=1e-4))  # another model has its own budget
    # the budget key is (model_id, r, alpha, lr): a new seed / epochs / max_seq is a replicate, a new alpha is not
    sft.check_history_budget(history, cfg(model_id="qwen3-1.7b", r=16, alpha=32, lr=2e-4, seed=7, epochs=2))
    with pytest.raises(sft.SftTrainError, match="at most 3"):
        sft.check_history_budget(history, cfg(model_id="qwen3-1.7b", r=16, alpha=64, lr=2e-4))


def test_early_stopper_and_memorisation_flag() -> None:
    s = sft.EarlyStopper(patience=2)
    assert s.update(1, 1.0) == (True, False)
    assert s.update(2, 1.1) == (False, False)
    assert s.update(3, 1.2) == (False, True)
    assert s.best_epoch == 1
    assert sft.memorisation_epochs([0.9, 0.049, 0.01]) == [2, 3]
    assert sft.memorisation_epochs([0.9, 0.05]) == []


def test_run_ids_differ_per_config() -> None:
    assert sft.run_id(cfg(r=8)) != sft.run_id(cfg(r=16))
    assert sft.run_id(cfg()) == sft.run_id(cfg())


# ------------------------------------------------------------------ dataset


def test_committed_dataset_loads_with_review_status() -> None:
    data = sft.load_dataset(ROOT / "data/train/synthetic_sft.v0.jsonl")
    assert data.manifest_sha256_match and len(data.sha256) == 64
    assert len(data.train) > 0 and len(data.val) > 0
    assert data.unreviewed == (data.answers_review_status != "spot-checked")
    assert all(r["completion"].endswith("<|im_end|>") for r in data.train)


def test_dataset_sha_mismatch_and_missing_manifest(tmp_path: Path) -> None:
    rows = [{"id": "a", "split": "train", "prompt": "p", "completion": "c"}]
    path = tmp_path / "d.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    with pytest.raises(sft.SftTrainError, match="manifest missing"):
        sft.load_dataset(path)
    (tmp_path / "d.manifest.json").write_text(json.dumps({"results": {"dataset_sha256": "0" * 64}}), encoding="utf-8")
    with pytest.raises(sft.SftTrainError, match="differs from its manifest"):
        sft.load_dataset(path)


def test_import_loads_no_torch() -> None:
    code = "import sys; import edge_llm.train.sft, edge_llm.train.sft_run; assert 'torch' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60, cwd=ROOT)


# ------------------------------------------------------------------ tiny Qwen3 on CPU


def tiny_conf():
    transformers = pytest.importorskip("transformers")
    return transformers.Qwen3Config(
        vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, head_dim=8, max_position_embeddings=512,
    )  # fmt: skip


def tiny_base(seed: int):
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    transformers = pytest.importorskip("transformers")
    sft.seed_everything(seed)
    return transformers.AutoModelForCausalLM.from_config(tiny_conf(), dtype=torch.float32)


def tiny_model(seed: int, c: TrainConfig):
    return sft.attach_lora(tiny_base(seed), c)


def tiny_data() -> list[dict[str, list[int]]]:
    return [
        sft.encode_example(char_encode, {"id": k, "prompt": p, "completion": a}, 256) for k, (p, a) in CASES.items()
    ]


def test_masked_loss_ignores_prompt_positions() -> None:
    torch = pytest.importorskip("torch")
    labels = torch.tensor([[-100, -100, 7, 8]])
    logits = torch.randn(1, 4, 10)
    base = sft.masked_loss(logits, labels)
    other = logits.clone()
    other[0, 0, 0] += 50.0  # position 0 predicts label 1, which is masked
    assert torch.isclose(sft.masked_loss(other, labels), base)
    other[0, 1, 0] += 50.0  # position 1 predicts label 2, an answer token
    assert not torch.isclose(sft.masked_loss(other, labels), base)


def test_loss_decreases_over_five_steps() -> None:
    c = cfg(epochs=3, lr=1e-2)
    model = tiny_model(0, c)
    res = sft.train_loop(model, tiny_data(), tiny_data(), c, "cpu", 0, max_steps=5)
    assert res.optimizer_steps == 5 and res.truncated_by_max_steps
    assert res.step_losses[-1] < res.step_losses[0]


def test_same_seed_same_loss_and_different_seed_differs() -> None:
    c = cfg(epochs=1)
    runs = []
    for seed in (0, 0, 1):
        model = tiny_model(seed, c)
        runs.append(sft.train_loop(model, tiny_data(), tiny_data(), cfg(epochs=1, seed=seed), "cpu", 0).step_losses)
    assert runs[0] == runs[1]
    assert runs[0] != runs[2]


def test_early_stop_on_val_loss_saves_only_improvements() -> None:
    c = cfg(epochs=3, lr=1.0, early_stop_patience=1)  # a huge lr makes val loss get worse after epoch 1
    model = tiny_model(0, c)
    saved: list[int] = []
    res = sft.train_loop(model, tiny_data(), tiny_data(), c, "cpu", 0, save_best=lambda: saved.append(1))
    assert len(res.epochs) <= 3
    if res.stopped_early:
        assert len(res.epochs) < 3
    assert len(saved) == sum(e["improved"] for e in res.epochs) >= 1


# ------------------------------------------------------------------ fake word-level-special tokenizer + datasets

SPECIAL = re.compile(r"(<\|[a-z_]+\|>)")
SPECIAL_IDS = {"<|im_start|>": 998, "<|im_end|>": 999}
REFUSAL = "Δεν βρήκα αυτή την πληροφορία στις πηγές που διαθέτω."


class FakeTok:
    """Chars are one token each, the chat specials are single tokens (like the real Qwen3 tokenizer)."""

    pad_token_id = 0

    def _merge(self, ids: list[int]) -> list[int]:
        return ids

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        for piece in SPECIAL.split(text):
            ids += [SPECIAL_IDS[piece]] if piece in SPECIAL_IDS else [ord(c) % 996 + 2 for c in piece]
        return self._merge(ids)

    def convert_tokens_to_ids(self, token: str) -> int:
        return SPECIAL_IDS[token]


class MergeTok(FakeTok):
    """A tokenizer that merges the characters 'x' + 'y' into one token: a prompt ending in x and an answer starting
    with y then tokenise differently apart than joined."""

    def _merge(self, ids: list[int]) -> list[int]:
        x, y, out = ord("x") % 996 + 2, ord("y") % 996 + 2, []
        for i in ids:
            if out and out[-1] == x and i == y:
                out[-1] = 997
            else:
                out.append(i)
        return out


def example_rows(merge_row: bool = False) -> list[dict[str, Any]]:
    answer_dis = "Ψεκάστε με δοσολογία [2]. " + ADVICE_DISCLAIMER + sft.IM_END
    rows = [
        {"id": f"a-{k}", "split": "train", "kind": "answer", "base_qid": f"q-{k}", "prompt": p, "completion": a}
        for k, (p, a) in CASES.items()
    ]
    rows += [
        {"id": "a-dis", "split": "train", "kind": "answer", "base_qid": "q-dis", "completion": answer_dis,
         "prompt": CASES["el"][0]},
        {"id": "r-1", "split": "train", "kind": "refusal_ooc", "base_qid": "q-r1", "prompt": CASES["greeklish"][0],
         "completion": REFUSAL + sft.IM_END},
        {"id": "v-el", "split": "val", "kind": "answer", "base_qid": "q-v1", "prompt": CASES["el"][0],
         "completion": CASES["el"][1]},
        {"id": "v-en", "split": "val", "kind": "answer", "base_qid": "q-v2", "prompt": CASES["en"][0],
         "completion": CASES["en"][1]},
        {"id": "v-r", "split": "val", "kind": "refusal_distractor", "base_qid": "q-v1", "prompt": CASES["el"][0],
         "completion": REFUSAL + sft.IM_END},
    ]  # fmt: skip
    if merge_row:
        rows.append({"id": "m-1", "split": "train", "kind": "answer", "base_qid": "q-m", "prompt": "Ask x",
                     "completion": "yes [1]." + sft.IM_END})  # fmt: skip
    return rows


def write_dataset(tmp: Path, rows: list[dict[str, Any]] | None = None, status: str | None = None) -> Path:
    """A tiny dataset + manifest + answers file (+ optional review status document). The manifest COPIES a
    'spot-checked' status that the loader must not trust."""
    rows = example_rows() if rows is None else rows
    path = tmp / "synthetic_sft.v0.jsonl"
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    path.write_text(text, encoding="utf-8", newline="\n")
    answers = tmp / "sft_answers.v0.jsonl"
    answers.write_text('{"qid": "x", "answer": "Ναι"}\n', encoding="utf-8", newline="\n")
    sha = lambda b: hashlib.sha256(b).hexdigest()  # noqa: E731
    manifest = {"results": {"dataset_sha256": sha(path.read_bytes()), "answers_sha256": sha(answers.read_bytes()),
                            "answers_review_status": "spot-checked"}}  # fmt: skip
    (tmp / "synthetic_sft.v0.manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    if status:
        doc = {"answers_sha256": sha(answers.read_bytes()), "status": status}
        (tmp / "sft_answers.v0.review_status.json").write_text(json.dumps(doc), encoding="utf-8")
    return path


def fake_items(split: str = "train") -> list[dict[str, Any]]:
    return sft.encode_all(FakeTok().encode, [r for r in example_rows() if r["split"] == split], 512)


# ------------------------------------------------------------------ 1. tokenizer parity and regions


@pytest.mark.parametrize("script", sorted(CASES))
def test_answer_regions_per_script(script: str) -> None:
    prompt, answer = CASES[script]
    completion = answer.removesuffix(sft.IM_END) + " " + ADVICE_DISCLAIMER + sft.IM_END
    tok = FakeTok()
    enc = sft.encode_example(tok.encode, {"id": script, "prompt": prompt, "completion": completion}, 1024)
    n_prompt = len(tok.encode(prompt))
    assert len(enc["regions"]) == len(enc["input_ids"]) and set(enc["regions"][:n_prompt]) == {""}
    ans = enc["regions"][n_prompt:]
    assert ans[0] == "copied_text" and ans[-1] == "im_end" and ans.count("im_end") == 1
    assert ans.count("marker") == len("[1]")
    assert ans.count("disclaimer") == len(tok.encode(ADVICE_DISCLAIMER))
    refusal = sft.encode_example(tok.encode, {"id": "r", "prompt": prompt, "completion": REFUSAL + sft.IM_END,
                                              "kind": "refusal_ooc"}, 1024)  # fmt: skip
    assert set(refusal["regions"][n_prompt:]) == {"refusal_text", "im_end"} and refusal["kind"] == "refusal_ooc"


def test_token_parity_passes_and_records_percentiles() -> None:
    rows = example_rows()
    stats = sft.token_parity(FakeTok().encode, rows, 512, 999)
    assert stats["n_examples"] == len(rows) and stats["tokenisation_mismatches"] == 0
    assert stats["last_label_not_im_end"] == 0 and stats["over_max_seq"] == 0 and stats["im_end_single_token"]
    assert stats["token_percentiles"]["min"] <= stats["token_percentiles"]["p50"] <= stats["token_percentiles"]["max"]
    out = sft.check_token_parity(stats)
    assert out["ok"] and not out["mismatch_tolerated"]


def test_token_parity_mismatch_fails_unless_tolerated() -> None:
    rows = example_rows(merge_row=True)
    stats = sft.token_parity(MergeTok().encode, rows, 512, 999)
    assert stats["tokenisation_mismatches"] == 1 and stats["mismatch_ids"] == ["m-1"]
    with pytest.raises(sft.SftTrainError, match="1 examples where encode"):
        sft.check_token_parity(stats)
    tolerated = sft.check_token_parity(stats, allow_mismatch=True)
    assert tolerated["mismatch_tolerated"] and not tolerated["ok"]


def test_token_parity_im_end_and_length_are_never_tolerated() -> None:
    rows = example_rows()
    stats = sft.token_parity(char_encode, rows, 512, 999)  # <|im_end|> is ten char tokens here
    assert not stats["im_end_single_token"] and stats["last_label_not_im_end"] == len(rows)
    with pytest.raises(sft.SftTrainError, match="single token"):
        sft.check_token_parity(stats, allow_mismatch=True)
    short = sft.token_parity(FakeTok().encode, rows, 20, 999)
    assert short["over_max_seq"] == len(rows)
    with pytest.raises(sft.SftTrainError, match="exceed max_seq"):
        sft.check_token_parity(short, allow_mismatch=True)


# ------------------------------------------------------------------ 2. sliced loss, VRAM bookkeeping


def test_sliced_loss_equals_full_logits_loss_and_skips_prompt_logits() -> None:
    torch = pytest.importorskip("torch")
    model = tiny_model(0, cfg())
    model.eval()
    items = fake_items("train")
    batch = sft.collate([*items[:3], items[4]], 0)  # padded, mixed kinds
    t = sft._tensors(batch, "cpu")
    with torch.no_grad():
        full = sft.masked_loss(model(input_ids=t["input_ids"], attention_mask=t["attention_mask"]).logits, t["labels"])
        sliced = sft._forward_loss(model, batch, "cpu")
        idx = sft.answer_positions(t["labels"])
        kept = model(input_ids=t["input_ids"], attention_mask=t["attention_mask"], logits_to_keep=idx).logits
    assert torch.allclose(full, sliced, atol=1e-6)
    assert kept.shape[1] == idx.numel() < t["input_ids"].shape[1] - 1  # the prompt positions never reach the lm_head


def test_check_free_vram_refuses_unless_overridden_and_records() -> None:
    ok = sft_run.check_free_vram(9.0, 6.0, 1.0)
    assert ok["sufficient"] and not ok["low_vram_override"] and ok["required_gb"] == 7.0
    with pytest.raises(sft.SftTrainError, match="below the estimate.*--allow-low-vram"):
        sft_run.check_free_vram(4.2, 6.0, 1.0)
    forced = sft_run.check_free_vram(4.2, 6.0, 1.0, allow=True)
    assert forced["low_vram_override"] and not forced["sufficient"]


def test_vram_block_flags_oversubscription_and_cpu() -> None:
    mc = tiny_conf().to_dict()
    cap, obs = estimate(mc, "lora_bf16", 4, 256), estimate(mc, "lora_bf16", 4, 100)
    before = {"free_gb": 4.0, "total_gb": 12.0, "peak_allocated_gb": 0.0, "peak_reserved_gb": 0.0}
    end = {"free_gb": 0.5, "total_gb": 12.0, "peak_allocated_gb": 6.0, "peak_reserved_gb": 11.0}
    block = sft_run.vram_block(cap, obs, before, end)
    assert block["vram_oversubscribed"] is False and block["free_before_model_load_gb"] == 4.0
    assert block["total_device_gb"] == 12.0 and block["peak_reserved_gb"] == 11.0 and block["free_at_end_gb"] == 0.5
    over = sft_run.vram_block(cap, obs, before, {**end, "peak_reserved_gb": 12.4})
    assert over["vram_oversubscribed"] is True
    assert sft_run.vram_block(cap, obs, None, None)["vram_oversubscribed"] is False


# ------------------------------------------------------------------ 3. step-0 and per-kind / per-region validation


def test_step0_val_per_kind_and_region_and_epoch_breakdown() -> None:
    c = cfg(epochs=2, lr=1e-2)
    model = tiny_model(0, c)
    train, val = fake_items("train"), fake_items("val")
    before = sft.evaluate_detailed(model, val, c, "cpu", 0)
    res = sft.train_loop(model, train, val, c, "cpu", 0)
    assert res.step0_val is not None and res.step0_val["loss"] == pytest.approx(before["loss"])
    assert set(res.step0_val["per_kind"]) == {"answer", "refusal_distractor"}
    assert {"copied_text", "marker", "im_end", "refusal_text"} <= set(res.step0_val["per_region"])
    total = sum(v["n_tokens"] for v in res.step0_val["per_kind"].values())
    assert total == res.step0_val["n_tokens"] == sum(v["n_tokens"] for v in res.step0_val["per_region"].values())
    weighted = sum(v["loss"] * v["n_tokens"] for v in res.step0_val["per_kind"].values()) / total
    assert weighted == pytest.approx(res.step0_val["loss"])
    assert all(e["val_per_kind"] and e["val_per_region"] for e in res.epochs)
    assert res.epochs[0]["val_per_kind"].keys() == res.step0_val["per_kind"].keys()


# ------------------------------------------------------------------ 5. accumulation groups, dtype


def test_group_sizes_and_partial_group_is_divided_by_its_own_size(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    assert sft.group_sizes(5, 2) == [2, 2, 1] and sft.group_sizes(4, 2) == [2, 2] and sft.group_sizes(1, 16) == [1]
    monkeypatch.setattr(sft, "GRAD_CLIP", 1e9)  # no clipping: compare raw gradients
    c = cfg(grad_accum=4)
    model = tiny_model(0, c)
    items = fake_items("train")[:1]  # one batch = one partial group of size 1 although grad_accum is 4
    captured: list[dict[str, Any]] = []

    class Opt:
        def step(self) -> None:
            captured.append({n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None})

        def zero_grad(self, set_to_none: bool = True) -> None:
            pass

    class Sched:
        def step(self) -> None:
            pass

    res = sft.LoopResult()
    torch.manual_seed(3)
    sft._train_epoch(model, Opt(), Sched(), [items], c, "cpu", 0, 10, res)
    model.zero_grad(set_to_none=True)
    torch.manual_seed(3)
    sft._forward_loss(model, sft.collate(items, 0), "cpu").backward()  # divisor 1
    assert res.optimizer_steps == 1 and captured
    reference = {n: p.grad for n, p in model.named_parameters() if p.grad is not None}
    assert any(g.abs().sum() > 0 for g in reference.values())
    for name, grad in captured[0].items():
        assert torch.allclose(grad, reference[name], atol=1e-7)


def test_dtype_report_names_base_and_adapter_dtypes() -> None:
    rep = sft.dtype_report(tiny_model(0, cfg()))
    assert rep["base_weights_dtype"] == ["torch.float32"] and rep["trainable_adapter_dtype"] == ["torch.float32"]
    assert "no torch.autocast" in rep["autocast"]


# ------------------------------------------------------------------ 4. guards: dataset hash, review status, smoke, git


def test_smoke_cap_and_clean_git_guard() -> None:
    sft.check_smoke_steps(None)
    sft.check_smoke_steps(1)
    sft.check_smoke_steps(sft.MAX_SMOKE_STEPS)
    for bad in (0, -3, sft.MAX_SMOKE_STEPS + 1, 10**6):
        with pytest.raises(sft.SftTrainError, match="smoke run is capped"):
            sft.check_smoke_steps(bad)
    assert sft.check_clean_git("abc1234", False) == {"git_sha": "abc1234", "clean": True, "dirty_override": False}
    for sha in ("abc1234-dirty", "unknown"):
        with pytest.raises(sft.SftTrainError, match="--allow-dirty"):
            sft.check_clean_git(sha, False)
    assert sft.check_clean_git("abc1234-dirty", True)["dirty_override"] is True


def test_load_dataset_rehashes_answers_and_recomputes_review_status(tmp_path: Path) -> None:
    path = write_dataset(tmp_path)
    data = sft.load_dataset(path)
    assert data.answers_sha256_match and len(data.answers_sha256) == 64
    assert data.manifest_review_status == "spot-checked"  # the copied field says so ...
    assert data.answers_review_status == "unreviewed" and data.unreviewed  # ... the recomputed status does not
    assert data.summary()["answers_sha256_match"] is True
    # a status document written for exactly these answer bytes is honoured
    reviewed = sft.load_dataset(write_dataset(tmp_path, status="spot-checked"))
    assert reviewed.answers_review_status == "spot-checked" and not reviewed.unreviewed
    # answers changed after the manifest was written: the hash no longer matches and the load fails
    (tmp_path / "sft_answers.v0.jsonl").write_text('{"qid": "x", "answer": "changed"}\n', encoding="utf-8")
    with pytest.raises(sft.SftTrainError, match="answers_sha256"):
        sft.load_dataset(path)
    (tmp_path / "sft_answers.v0.jsonl").unlink()
    with pytest.raises(sft.SftTrainError, match="answers file missing"):
        sft.load_dataset(path)


# ------------------------------------------------------------------ run_training end to end (tiny model, CPU)


def run_kwargs(monkeypatch: pytest.MonkeyPatch, tok: FakeTok | None = None, sha: str = "abc1234") -> dict[str, Any]:
    monkeypatch.setattr(sft_run, "git_sha", lambda: sha)
    return {"tokenizer_loader": lambda c, s: tok or FakeTok(), "model_loader": lambda c, s, d: tiny_base(0)}


def go(tmp: Path, c: TrainConfig, data: Path, **kw: Any) -> dict[str, Any]:
    runs = tmp / "runs"
    return sft_run.run_training(c, data, runs / "sft", "dummy-source", tiny_conf().to_dict(), runs_root=runs, **kw)


def test_run_training_smoke_report_adapter_meta_and_no_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("peft")
    kw = run_kwargs(monkeypatch)
    c = cfg(epochs=1, grad_accum=2)
    go(tmp_path, c, write_dataset(tmp_path), max_steps=2, **kw)
    run_dir = tmp_path / "runs" / "sft" / sft.run_id(c)
    report = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    r = report["results"]
    assert r["smoke"] and r["unreviewed"] is True and r["dataset"]["answers_review_status"] == "unreviewed"
    assert r["tokenization"]["tokenisation_mismatches"] == 0 and r["tokenization"]["last_label_not_im_end"] == 0
    assert r["tokenization"]["token_percentiles"]["max"] >= r["tokenization"]["token_percentiles"]["min"] > 0
    assert r["run_counts"]["val"]["n_distinct_base_qid"] == 2 and r["run_counts"]["train"]["n_examples"] == 5
    assert r["dtype"]["trainable_adapter_dtype"] == ["torch.float32"] and r["vram"]["vram_oversubscribed"] is False
    assert r["loop"]["step0_val"]["per_kind"] and r["git"]["dirty_override"] is False
    text = " ".join(report["caveats"])
    assert "OVERFITTING ALARM ONLY" in text and "must NOT be used to choose" in text and "non-deterministic" in text
    assert "C4c dev harness" in text and "2 distinct validation base questions" in text
    meta = json.loads((run_dir / "adapter" / "adapter_meta.json").read_text(encoding="utf-8"))
    assert meta["unreviewed"] is True and meta["answers_review_status"] == "unreviewed" and "best_epoch" in meta
    assert not sft_run.budget_path("tiny", tmp_path / "runs").exists()  # a smoke run is not counted


def test_smoke_over_cap_is_refused_in_run_training(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    kw = run_kwargs(monkeypatch)
    with pytest.raises(sft.SftTrainError, match="smoke run is capped"):
        go(tmp_path, cfg(epochs=1), write_dataset(tmp_path), max_steps=sft.MAX_SMOKE_STEPS + 1, **kw)


def test_non_smoke_needs_clean_git_and_is_budgeted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("peft")
    data = write_dataset(tmp_path)
    c = cfg(epochs=1, grad_accum=2)
    dirty = run_kwargs(monkeypatch, sha="abc1234-dirty")
    with pytest.raises(sft.SftTrainError, match="--allow-dirty"):
        go(tmp_path, c, data, **dirty)
    assert not sft_run.budget_path("tiny", tmp_path / "runs").exists()  # refused before it started: not counted
    res = go(tmp_path, c, data, allow_dirty=True, **dirty)
    assert res["git"]["dirty_override"] is True and res["overrides"]["allow_dirty"] is True
    entries = sft_run.budget_history(sft_run.budget_path("tiny", tmp_path / "runs"))
    assert [(e["status"], e["seed"], e["git_sha"]) for e in entries] == [("finished", 0, "abc1234-dirty")]


def test_budget_counts_crashed_runs_and_ignores_seeds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data = write_dataset(tmp_path)
    kw = run_kwargs(monkeypatch)

    def boom(c: TrainConfig, s: str, d: str) -> Any:
        raise RuntimeError("simulated crash at model load")

    crashing = {**kw, "model_loader": boom}
    for lr in (1e-4, 2e-4, 3e-4):
        with pytest.raises(RuntimeError, match="simulated crash"):
            go(tmp_path, cfg(lr=lr, epochs=1), data, **crashing)
    path = sft_run.budget_path("tiny", tmp_path / "runs")
    assert [e["status"] for e in sft_run.budget_history(path)] == ["crashed"] * 3
    with pytest.raises(sft.SftTrainError, match="at most 3"):  # a 4th config: refused, the crashes counted
        go(tmp_path, cfg(lr=4e-4, epochs=1), data, **crashing)
    with pytest.raises(RuntimeError, match="simulated crash"):  # another seed of a known config is a replicate
        go(tmp_path, cfg(lr=1e-4, epochs=1, seed=5), data, **crashing)
    assert len(sft_run.budget_history(path)) == 4
    runs = tmp_path / "runs"  # the history file does not depend on --out
    with pytest.raises(sft.SftTrainError, match="at most 3"):
        sft_run.run_training(
            cfg(lr=9e-4), data, runs / "elsewhere", "d", tiny_conf().to_dict(), runs_root=runs, **crashing
        )


def test_run_refuses_tokenizer_mismatch_before_starting_unless_tolerated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("peft")
    data = write_dataset(tmp_path, example_rows(merge_row=True))
    kw = run_kwargs(monkeypatch, tok=MergeTok())
    c = cfg(epochs=1, grad_accum=2)
    with pytest.raises(sft.SftTrainError, match="tokenizer parity failed"):
        go(tmp_path, c, data, **kw)
    assert not sft_run.budget_path("tiny", tmp_path / "runs").exists()
    res = go(tmp_path, c, data, max_steps=1, allow_token_mismatch=True, **kw)
    assert res["tokenization"]["tokenisation_mismatches"] == 1 and res["overrides"]["allow_token_mismatch"] is True
