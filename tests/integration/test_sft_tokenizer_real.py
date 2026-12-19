"""Opt-in (marker `model`): the pinned Qwen3 tokenizers (runs/models/qwen3-0.6b and qwen3-1.7b) against every example of
the SFT dataset. Tokenizer files only (no weights, no GPU, no network). Skips with the reason when a snapshot or
`transformers` is missing. For each tokenizer, over ALL train and val examples:
  encode(prompt + completion) == encode(prompt) + encode(completion)   (0 mismatches)
  the last label is the id of <|im_end|>, which is a single token
  no example exceeds max_seq (2048)
Run: pytest -m model tests/integration/test_sft_tokenizer_real.py
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from edge_llm.train import sft

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/train/synthetic_sft.v0.jsonl"
MAX_SEQ = 2048
pytestmark = pytest.mark.model


@pytest.mark.parametrize("model_id", ["qwen3-0.6b", "qwen3-1.7b"])
def test_real_tokenizer_parity_over_all_examples(model_id: str) -> None:
    model_dir = ROOT / "runs/models" / model_id
    if not (model_dir / "tokenizer.json").exists():
        pytest.skip(f"tokenizer snapshot missing: {model_dir}")
    if importlib.util.find_spec("transformers") is None:
        pytest.skip("python package missing: transformers")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(model_dir))  # a local directory: the revision is the snapshot on disk
    data = sft.load_dataset(DATA)
    rows = [*data.train, *data.val]
    encode = lambda text: tok.encode(text, add_special_tokens=False)  # noqa: E731
    stats = sft.token_parity(encode, rows, MAX_SEQ, tok.convert_tokens_to_ids(sft.IM_END))
    assert stats["n_examples"] == len(rows) > 0
    assert stats["im_end_single_token"], "<|im_end|> must encode to the single special token"
    assert stats["last_label_not_im_end"] == 0, stats["last_label_bad_ids"]
    assert stats["over_max_seq"] == 0, stats["over_max_seq_ids"]
    assert stats["tokenisation_mismatches"] == 0, f"{stats['tokenisation_mismatches']}: {stats['mismatch_ids']}"
    assert sft.check_token_parity(stats)["ok"]
