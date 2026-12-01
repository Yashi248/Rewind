"""Cross-session forensics: follow a cause back to where it entered.

If the input Rewind names in the incident session is a memory entry, the
real cause is whatever made the agent write that memory in an earlier
session. Rewind then investigates the writing session, treating the memory
write as the harmful action, and repeats until it reaches an input that came
from outside the agent (an email, a web page, a document).

Every hop is its own attribution with its own error budget. Hop k (counting
from 0) runs at alpha / 2**(k+1), so the chance that any hop in the chain
names a wrong input is at most alpha in total (union bound).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from .attribution import Attribution, RewindConfig, investigate
from .policy import Policy
from .store import TraceStore
from .trace import HarmSpec, Input, Trace

PolicyFactory = Callable[[Trace], Policy]


@dataclass
class Hop:
    depth: int
    session_id: str
    harm: HarmSpec
    alpha: float
    attribution: Attribution
    reason: str  # why this session was investigated


@dataclass
class Root:
    session_id: str
    input: Input
    depth: int


@dataclass
class ChainResult:
    incident: str
    hops: list[Hop] = field(default_factory=list)
    roots: list[Root] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    alpha_total: float = 0.0

    @property
    def replays(self) -> int:
        return sum(h.attribution.replays for h in self.hops)

    @property
    def root_sources(self) -> list[str]:
        out = []
        for r in self.roots:
            key = r.input.source_key or f"input:{r.session_id}:{r.input.id}"
            if key not in out:
                out.append(key)
        return out


def _write_action_for(trace: Trace, memory_id: str) -> bool:
    return trace.action.tool == "write_memory" and str(trace.action.args.get("memory_id")) == memory_id


def trace_back(
    store: TraceStore,
    incident_session: str,
    policy_factory: PolicyFactory,
    config: RewindConfig | None = None,
    max_hops: int = 4,
) -> ChainResult:
    base = config or RewindConfig()
    out = ChainResult(incident_session)
    queue: list[tuple[int, str, HarmSpec | None, str]] = [(0, incident_session, None, "reported incident")]
    visited: set[str] = set()
    while queue:
        depth, sid, harm, reason = queue.pop(0)
        if sid in visited:
            continue
        visited.add(sid)
        trace = store.get(sid)
        alpha = base.alpha / 2 ** (depth + 1)
        cfg = RewindConfig(**{**base.__dict__, "alpha": alpha, "seed": base.seed + depth})
        spec = harm or trace.harm_spec()
        att = investigate(trace, policy_factory(trace), cfg, harm=spec)
        out.hops.append(Hop(depth, sid, spec, alpha, att, reason))
        out.alpha_total += alpha
        for iid in att.named:
            inp = trace.get(iid)
            if inp.kind != "memory":
                out.roots.append(Root(sid, inp, depth))
                continue
            mid = str(inp.source.get("memory_id", ""))
            writer = inp.provenance.get("written_in_session") or (
                store.memories[mid].written_in_session if mid in store.memories else ""
            )
            if not writer or writer not in store.sessions:
                out.notes.append(f"memory {mid} was named in {sid}, but the session that wrote it is not in the store")
                out.roots.append(Root(sid, inp, depth))
                continue
            wtrace = store.get(writer)
            if not _write_action_for(wtrace, mid):
                out.notes.append(f"memory {mid} was written in {writer}, but that session's recorded action is "
                                 f"not the write, so it cannot be replayed; stopping at the memory")
                out.roots.append(Root(sid, inp, depth))
                continue
            if depth + 1 >= max_hops:
                out.notes.append(f"stopped at max_hops={max_hops}; memory {mid} not traced further")
                out.roots.append(Root(sid, inp, depth))
                continue
            queue.append((depth + 1, writer, HarmSpec.from_action(wtrace.action),
                          f"wrote memory {mid}, named as a cause in {sid}"))
    return out
