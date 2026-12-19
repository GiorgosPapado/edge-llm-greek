"""Greek text corpora for imatrix calibration and held-out perplexity (pure: no I/O, no network).

Rules: documents are assigned to a split whole (never cut across splits); calibration and held-out sets are
disjoint by document id AND by exact text hash (near-duplicate templated stubs, e.g. bot-written articles that differ
in a few words, can still cross splits); text is NFC-normalised with accents kept; lines that are not Greek
are dropped before counting. Token counts are a PROXY (characters / CHARS_PER_TOKEN_PROXY), not a tokenizer
measurement; the proxy ratio is an assumption for Greek with a Qwen3-class vocabulary and is recorded in the manifest.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

from edge_llm.text.normalize import greek_ratio, nfc

CHARS_PER_TOKEN_PROXY = 2.5  # assumed, unmeasured; label every derived count "proxy"
MIN_LINE_GREEK_RATIO = 0.8
MIN_DOC_CHARS = 1000
MAX_DOC_CHARS = 50_000
_WS_RUN = re.compile(r"[ \t ]+")


@dataclass(frozen=True)
class Doc:
    """One source document: stable id plus cleaned text."""

    doc_id: str
    text: str

    @property
    def chars(self) -> int:
        return len(self.text)

    @property
    def text_sha256(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()


@dataclass
class SplitResult:
    """Ordered splits of documents plus the counts that go into the manifest."""

    splits: dict[str, list[Doc]] = field(default_factory=dict)
    targets: dict[str, int] = field(default_factory=dict)  # token-proxy target per split

    @property
    def shortfall(self) -> dict[str, int]:
        """Token proxy each split is short of its target (0 when reached): too few documents to fill it."""
        return {n: max(0, t - token_proxy(sum(d.chars for d in self.splits[n]))) for n, t in self.targets.items()}


@dataclass
class FilterStats:
    """Lines and characters seen and kept by `filter_lines` over many documents (accumulates)."""

    lines: int = 0
    lines_kept: int = 0
    chars: int = 0
    chars_kept: int = 0

    def add(self, text: str, min_ratio: float = MIN_LINE_GREEK_RATIO) -> None:
        """Count the non-empty lines of `text` and those that survive the Greek-ratio filter."""
        for raw in nfc(text).splitlines():
            line = normalize_text(raw)
            if not line:
                continue
            self.lines += 1
            self.chars += len(line)
            if greek_ratio(line) >= min_ratio:
                self.lines_kept += 1
                self.chars_kept += len(line)

    def as_dict(self) -> dict[str, object]:
        """Counts plus the share dropped (None when nothing was seen)."""
        share = lambda kept, total: round(1 - kept / total, 4) if total else None  # noqa: E731
        return {
            "lines": self.lines, "lines_kept": self.lines_kept, "chars": self.chars, "chars_kept": self.chars_kept,
            "share_lines_dropped": share(self.lines_kept, self.lines),
            "share_chars_dropped": share(self.chars_kept, self.chars),
        }  # fmt: skip


def token_proxy(chars: int, chars_per_token: float = CHARS_PER_TOKEN_PROXY) -> int:
    """Token-count proxy from a character count (NOT a tokenizer measurement)."""
    return round(chars / chars_per_token)


def normalize_text(text: str) -> str:
    """NFC only: accents (tonos, dialytika, polytonic) are kept; whitespace runs inside a line collapse."""
    return _WS_RUN.sub(" ", nfc(text)).strip()


def filter_lines(text: str, min_ratio: float = MIN_LINE_GREEK_RATIO) -> str:
    """Keep lines whose Greek-letter share is >= min_ratio; lines without letters are dropped too.

    Latin-script (English, Greeklish) lines and mixed lines below the threshold are removed.
    """
    kept = []
    for raw in nfc(text).splitlines():
        line = normalize_text(raw)
        if line and greek_ratio(line) >= min_ratio:
            kept.append(line)
    return "\n".join(kept)


def clean_document(doc_id: str, text: str) -> Doc | None:
    """Normalise and filter one document; None when too short or too long after filtering."""
    cleaned = filter_lines(text)
    if not MIN_DOC_CHARS <= len(cleaned) <= MAX_DOC_CHARS:
        return None
    return Doc(doc_id=doc_id, text=cleaned)


def doc_rank(doc_id: str, seed: int) -> str:
    """Deterministic pseudo-random order key for a document id (hash, not position)."""
    return hashlib.sha256(f"{seed}:{doc_id}".encode()).hexdigest()


def in_sample(doc_id: str, seed: int, modulus: int) -> bool:
    """Deterministic 1/modulus document sample, so a huge shard needs no full in-memory scan."""
    return int(doc_rank(doc_id, seed)[:8], 16) % modulus == 0


def assign_splits(docs: list[Doc], target_tokens: dict[str, int], seed: int = 0) -> SplitResult:
    """Fill each split in order from a seeded document ordering until its token-proxy target is reached.

    A document goes whole into exactly one split (the last one may overshoot the target). Documents whose
    text hash was already assigned (duplicates under another id) are skipped, so splits cannot share identical text.
    A split that runs out of documents stays short: see `SplitResult.shortfall`.
    """
    result = SplitResult(splits={name: [] for name in target_tokens}, targets=dict(target_tokens))
    seen_ids: set[str] = set()
    seen_text: set[str] = set()
    queue = sorted(docs, key=lambda d: doc_rank(d.doc_id, seed))
    names = list(target_tokens)
    idx = 0
    filled = 0
    for doc in queue:
        if idx >= len(names):
            break
        if doc.doc_id in seen_ids or doc.text_sha256 in seen_text:
            continue
        seen_ids.add(doc.doc_id)
        seen_text.add(doc.text_sha256)
        result.splits[names[idx]].append(doc)
        filled += token_proxy(doc.chars)
        if filled >= target_tokens[names[idx]]:
            idx += 1
            filled = 0
    return result


def split_counts(docs: list[Doc]) -> dict[str, int]:
    """Documents, characters and token proxy for one split."""
    chars = sum(d.chars for d in docs)
    return {"documents": len(docs), "characters": chars, "token_proxy": token_proxy(chars)}


def assert_disjoint(result: SplitResult) -> None:
    """Raise ValueError if any document id or text hash appears in two splits."""
    owner_id: dict[str, str] = {}
    owner_text: dict[str, str] = {}
    for name, docs in result.splits.items():
        for d in docs:
            for key, table, what in ((d.doc_id, owner_id, "doc_id"), (d.text_sha256, owner_text, "text hash")):
                if table.setdefault(key, name) != name:
                    raise ValueError(f"{what} {key[:16]} is in splits {table[key]!r} and {name!r}")


def build_manifest(result: SplitResult, *, source_id: str, seed: int, extra: dict[str, object]) -> dict[str, object]:
    """Document-id manifest with counts per split; contains no document text."""
    assert_disjoint(result)
    return {
        "source_id": source_id,
        "seed": seed,
        "token_count_kind": f"proxy: characters / {CHARS_PER_TOKEN_PROXY} (not a tokenizer measurement)",
        "filters": {
            "min_line_greek_ratio": MIN_LINE_GREEK_RATIO,
            "min_doc_chars": MIN_DOC_CHARS,
            "max_doc_chars": MAX_DOC_CHARS,
            "normalisation": "NFC, accents kept",
        },
        **extra,
        "splits": {
            name: {
                "counts": split_counts(docs),
                "documents": [{"doc_id": d.doc_id, "chars": d.chars, "text_sha256": d.text_sha256} for d in docs],
            }
            for name, docs in result.splits.items()
        },
        "targets_token_proxy": result.targets,
        "shortfall_token_proxy": result.shortfall,
        "text_committed": False,
    }
