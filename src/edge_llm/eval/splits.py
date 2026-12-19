"""Document-grouped, seeded dev/test split. Documents sharing a topic (agro) are kept together."""
from __future__ import annotations

import random

from edge_llm.eval.schema import EvalItem


class SplitError(ValueError):
    """Raised when a split violates the grouping rule."""


def _groups(items: list[EvalItem], group_by_topic: bool) -> list[list[EvalItem]]:
    """Union-find over documents (and, for agro, topics) so linked items stay together."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        parent[find(a)] = find(b)

    for it in items:
        find("doc:" + it.source_doc_id)
        if group_by_topic and it.domain == "agro" and it.topic:
            union("doc:" + it.source_doc_id, "topic:" + it.topic)
    buckets: dict[str, list[EvalItem]] = {}
    for it in items:
        buckets.setdefault(find("doc:" + it.source_doc_id), []).append(it)
    return [buckets[k] for k in sorted(buckets)]


def split_by_document(
    items: list[EvalItem], dev_fraction: float = 0.6, seed: int = 0, group_by_topic: bool = True
) -> dict[str, list[str]]:
    """Return {'dev': [...ids], 'test': [...ids]}; whole groups go to one side, so no document is in both.

    Groups are shuffled with `seed`, then added to dev until it holds >= dev_fraction of items.
    Deterministic for a given (items, seed). The realised fraction can differ from the target by one group.
    """
    if not 0 < dev_fraction < 1:
        raise ValueError("dev_fraction must be in (0, 1)")
    groups = _groups(items, group_by_topic)
    if len(groups) < 2:
        raise SplitError("need at least 2 document groups to split")
    random.Random(seed).shuffle(groups)
    target = dev_fraction * len(items)
    dev_groups: list[list[EvalItem]] = []
    test_groups: list[list[EvalItem]] = []
    n_dev = 0
    for g in groups:
        if n_dev < target:
            dev_groups.append(g)
            n_dev += len(g)
        else:
            test_groups.append(g)
    if not test_groups:  # dev swallowed everything: give the last group to test
        test_groups.append(dev_groups.pop())
    dev = [i.id for g in dev_groups for i in g]
    test = [i.id for g in test_groups for i in g]
    return {"dev": sorted(dev), "test": sorted(test)}


def assert_no_document_overlap(items: list[EvalItem], split: dict[str, list[str]]) -> None:
    """Raise SplitError if any source document appears in both dev and test, or an item is lost/duplicated."""
    doc = {i.id: i.source_doc_id for i in items}
    dev_docs = {doc[i] for i in split["dev"]}
    test_docs = {doc[i] for i in split["test"]}
    both = dev_docs & test_docs
    if both:
        raise SplitError(f"documents in both dev and test: {sorted(both)}")
    all_ids = split["dev"] + split["test"]
    if sorted(all_ids) != sorted(doc):
        raise SplitError("split does not cover every item exactly once")
