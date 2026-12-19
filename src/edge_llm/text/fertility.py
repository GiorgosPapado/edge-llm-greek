"""Tokenizer fertility: tokens per Greek word, Greek/English ratio on parallel text, effective words in a context."""
from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from typing import Any

_WORD = re.compile(r"\w+", re.UNICODE)
Tokenizer = Callable[[str], Sequence[Any]]  # text -> token sequence (no special tokens)


def count_words(text: str) -> int:
    """Whitespace/punctuation-delimited word count (\\w+)."""
    return len(_WORD.findall(text))


def tokens_per_word(tokenize: Tokenizer, texts: Sequence[str]) -> float:
    """Total tokens / total words over `texts` (corpus-level, not a mean of ratios)."""
    words = sum(count_words(t) for t in texts)
    if words == 0:
        raise ValueError("no words in texts")
    return sum(len(tokenize(t)) for t in texts) / words


def fertility_report(tokenize: Tokenizer, pairs: Sequence[dict[str, str]], ctx: int | None = None) -> dict[str, float]:
    """Greek fertility, English fertility, Greek/English token ratio on parallel pairs, effective Greek words in ctx."""
    el = tokens_per_word(tokenize, [p["el"] for p in pairs])
    en = tokens_per_word(tokenize, [p["en"] for p in pairs])
    el_tok = sum(len(tokenize(p["el"])) for p in pairs)
    en_tok = sum(len(tokenize(p["en"])) for p in pairs)
    out = {"el_tokens_per_word": el, "en_tokens_per_word": en, "el_over_en_token_ratio": el_tok / en_tok,
           "n_pairs": len(pairs)}  # fmt: skip
    if ctx is not None:
        out["ctx"] = ctx
        out["effective_el_words_in_ctx"] = ctx / el
    return out


def load_hf_tokenizer(repo: str, revision: str) -> Tokenizer:
    """Load a HF tokenizer pinned to `revision` (a commit sha; 'main'/empty is rejected). Needs network + `hf` extra."""
    if not revision or revision in ("main", "master", "HEAD") or revision.upper().startswith("PLACEHOLDER"):
        raise ValueError("pin an explicit revision (commit sha), not a branch name")
    from transformers import AutoTokenizer  # lazy: optional dependency

    tok = AutoTokenizer.from_pretrained(repo, revision=revision)
    return lambda text: tok.encode(text, add_special_tokens=False)
