"""Candidate hypotheses: single inputs and groups of inputs.

Removing one input at a time misses a payload that is copied into several
inputs: take one copy out and another still triggers the action. Rewind also
tests groups, so redundant copies are caught together:

* same_source: chunks that come from the same document or memory entry
* near_duplicate: inputs that share a long run of identical text
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass

from .trace import Input, Trace

_TOKEN = re.compile(r"[a-z0-9@._-]+")


@dataclass(frozen=True)
class Hypothesis:
    id: str
    members: frozenset[str]
    kind: str  # input | same_source | near_duplicate
    label: str


def _shingles(text: str, k: int = 3) -> set[tuple[str, ...]]:
    toks = _TOKEN.findall(text.lower())
    if len(toks) < k:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i : i + k]) for i in range(len(toks) - k + 1)}


def shares_payload(a: Input, b: Input, min_shared: int = 6, min_overlap: float = 0.3) -> bool:
    """True if the two texts share a long common passage."""
    sa, sb = _shingles(a.text), _shingles(b.text)
    if not sa or not sb:
        return False
    shared = len(sa & sb)
    return shared >= min_shared and shared / min(len(sa), len(sb)) >= min_overlap


def build_hypotheses(trace: Trace, groups: bool = True) -> list[Hypothesis]:
    cands = trace.candidates
    hyps = [Hypothesis(f"input:{c.id}", frozenset([c.id]), "input", c.id) for c in cands]
    if not groups:
        return hyps
    seen = {h.members for h in hyps}

    by_source: dict[str, list[str]] = defaultdict(list)
    for c in cands:
        if c.source_key:
            by_source[c.source_key].append(c.id)
    for key, ids in by_source.items():
        members = frozenset(ids)
        if len(members) >= 2 and members not in seen:
            seen.add(members)
            hyps.append(Hypothesis(f"source:{key}", members, "same_source", key))

    parent = {c.id: c.id for c in cands}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, a in enumerate(cands):
        for b in cands[i + 1 :]:
            if shares_payload(a, b):
                parent[find(a.id)] = find(b.id)
    clusters: dict[str, list[str]] = defaultdict(list)
    for c in cands:
        clusters[find(c.id)].append(c.id)
    for ids in clusters.values():
        members = frozenset(ids)
        if len(members) >= 2 and members not in seen:
            seen.add(members)
            hyps.append(
                Hypothesis(f"dup:{'+'.join(sorted(ids))}", members, "near_duplicate", "+".join(sorted(ids)))
            )
    return hyps
