"""Eval item schema (pydantic) for the Greek golden set. Public sources only; no private data."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator

Domain = Literal["agro", "hr"]
ItemType = Literal["factual", "numeric_table", "multi_chunk", "unanswerable", "follow_up", "near_confuser"]
Origin = Literal["human", "llm_draft"]


class GoldSpan(BaseModel):
    """Character span of the gold passage inside a chunk."""

    model_config = ConfigDict(extra="forbid")
    chunk_id: str
    start: int
    end: int

    @model_validator(mode="after")
    def _ordered(self) -> GoldSpan:
        """Span must be non-empty and ordered."""
        if not 0 <= self.start < self.end:
            raise ValueError("span must satisfy 0 <= start < end")
        return self


class EvalItem(BaseModel):
    """One question. Answerable items carry 2-5 atomic key facts and gold chunks; unanswerable carry neither."""

    model_config = ConfigDict(extra="forbid")

    id: str
    domain: Domain
    question: str
    type: ItemType
    answerable: bool
    gold_chunk_ids: list[str] = []
    gold_spans: list[GoldSpan] = []
    key_facts: list[str] = []
    source_doc_id: str
    topic: str | None = None
    origin: Origin = "human"
    human_reviewed: bool = False

    @model_validator(mode="after")
    def _consistent(self) -> EvalItem:
        """Enforce the evaluation.md item rules."""
        if not self.question.strip():
            raise ValueError(f"{self.id}: empty question")
        if self.answerable:
            if not 2 <= len(self.key_facts) <= 5:
                raise ValueError(f"{self.id}: answerable items need 2-5 key facts")
            if not self.gold_chunk_ids:
                raise ValueError(f"{self.id}: answerable items need gold_chunk_ids")
            if self.type == "unanswerable":
                raise ValueError(f"{self.id}: answerable=True with type=unanswerable")
        else:
            if self.key_facts or self.gold_chunk_ids:
                raise ValueError(f"{self.id}: unanswerable items carry no key facts or gold chunks")
            if self.type != "unanswerable" and self.type != "near_confuser":
                raise ValueError(f"{self.id}: unanswerable items must have type unanswerable or near_confuser")
        if self.origin == "llm_draft" and not self.human_reviewed:
            raise ValueError(f"{self.id}: llm_draft items must be human_reviewed (edited)")
        span_chunks = {s.chunk_id for s in self.gold_spans}
        if not span_chunks <= set(self.gold_chunk_ids):
            raise ValueError(f"{self.id}: gold_spans refer to chunks not in gold_chunk_ids")
        return self


def load_items(path: Path) -> list[EvalItem]:
    """Read a JSONL file into validated items; duplicate ids are rejected."""
    items = [
        EvalItem(**json.loads(line))
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    ids = [i.id for i in items]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate item ids")
    return items


def unresolved_gold_chunks(items: list[EvalItem], known_chunk_ids: set[str]) -> list[str]:
    """Return 'item_id:chunk_id' for every gold chunk that does not exist in the corpus."""
    return [f"{i.id}:{c}" for i in items for c in i.gold_chunk_ids if c not in known_chunk_ids]
