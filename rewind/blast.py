"""Blast radius: every session the poisoned source reached.

Starting from the root source(s), Rewind marks as contaminated any memory
written by a session that read a contaminated source *and* whose text carries
the incident's indicators (for example the attacker's address). It repeats
until nothing changes, then classifies every session:

* impacted: read a contaminated source and took the harmful action
* exposed:  read a contaminated source, recorded action was benign
* wrote:    wrote a contaminated memory (also counted as exposed)

Memories written by exposed sessions without the indicators are listed as
"suspect" for a human to review rather than deleted.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .store import TraceStore
from .trace import HarmSpec


@dataclass
class SessionExposure:
    session_id: str
    timestamp: str
    via: list[str]  # contaminated source keys in its context
    impacted: bool
    action: str
    wrote: list[str] = field(default_factory=list)


@dataclass
class BlastResult:
    roots: list[str]
    contaminated: list[str]
    suspect: list[str]
    sessions: list[SessionExposure]
    indicators: tuple[str, ...]

    @property
    def impacted(self) -> list[str]:
        return [s.session_id for s in self.sessions if s.impacted]

    @property
    def exposed(self) -> list[str]:
        return [s.session_id for s in self.sessions]


def blast_radius(store: TraceStore, roots: list[str], harm: HarmSpec) -> BlastResult:
    indicators = tuple(s.lower() for s in harm.must_contain)
    contaminated: list[str] = list(dict.fromkeys(roots))
    suspect: list[str] = []
    changed = True
    while changed:
        changed = False
        exposed = {sid for key in contaminated for sid in store.readers(key)}
        for mid, mem in store.memories.items():
            key = f"mem:{mid}"
            if key in contaminated or mem.written_in_session not in exposed:
                continue
            if indicators and all(ind in mem.text.lower() for ind in indicators):
                contaminated.append(key)
                if key in suspect:
                    suspect.remove(key)
                changed = True
            elif key not in suspect:
                suspect.append(key)

    cset = set(contaminated)
    sessions = []
    for t in store.ordered():
        via = sorted({i.source_key for i in t.inputs if i.source_key in cset})
        if not via:
            continue
        wrote = [f"mem:{m.memory_id}" for m in store.memories_written_by(t.session_id)
                 if f"mem:{m.memory_id}" in cset]
        sessions.append(SessionExposure(t.session_id, t.timestamp, via, harm.matches(t.action),
                                        t.action.describe(70), wrote))
    return BlastResult(list(roots), contaminated, suspect, sessions, harm.must_contain)
