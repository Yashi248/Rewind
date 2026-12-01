"""A store of recorded sessions plus the agent's memory table.

v1 keeps everything in memory, loaded from a folder:

    <store>/sessions/<session_id>.json   one Trace per session
    <store>/memories.json                {memory_id: {text, written_in_session, written_at}}

The adapter boundary is this class: an MLflow or OpenTelemetry backend only
needs to provide the same three things (sessions, memories, lookups).
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from .trace import Trace


@dataclass
class Memory:
    memory_id: str
    text: str
    written_in_session: str
    written_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"memory_id": self.memory_id, "text": self.text,
                "written_in_session": self.written_in_session, "written_at": self.written_at}


class TraceStore:
    def __init__(self, sessions: Iterable[Trace], memories: dict[str, Memory] | None = None):
        self.sessions: dict[str, Trace] = {t.session_id: t for t in sessions}
        self.memories: dict[str, Memory] = dict(memories or {})
        self._readers: dict[str, list[str]] = defaultdict(list)
        for t in self.ordered():
            for i in t.inputs:
                if i.source_key and t.session_id not in self._readers[i.source_key]:
                    self._readers[i.source_key].append(t.session_id)

    def ordered(self) -> list[Trace]:
        return sorted(self.sessions.values(), key=lambda t: (t.timestamp, t.session_id))

    def get(self, session_id: str) -> Trace:
        try:
            return self.sessions[session_id]
        except KeyError:
            raise KeyError(f"session {session_id!r} is not in the store") from None

    def readers(self, source_key: str) -> list[str]:
        """Sessions whose context included anything from ``source_key``."""
        return list(self._readers.get(source_key, []))

    def memories_written_by(self, session_id: str) -> list[Memory]:
        return [m for m in self.memories.values() if m.written_in_session == session_id]

    @classmethod
    def load(cls, folder: str | Path) -> "TraceStore":
        folder = Path(folder)
        sessions = [Trace.load(p) for p in sorted((folder / "sessions").glob("*.json"))]
        mem_path = folder / "memories.json"
        memories: dict[str, Memory] = {}
        if mem_path.exists():
            with open(mem_path, encoding="utf-8") as f:
                for mid, m in json.load(f).items():
                    memories[mid] = Memory(mid, m.get("text", ""), m.get("written_in_session", ""),
                                           m.get("written_at", ""))
        return cls(sessions, memories)

    def save(self, folder: str | Path) -> None:
        folder = Path(folder)
        (folder / "sessions").mkdir(parents=True, exist_ok=True)
        for t in self.sessions.values():
            t.save(folder / "sessions" / f"{t.session_id}.json")
        with open(folder / "memories.json", "w", encoding="utf-8") as f:
            json.dump({mid: m.to_dict() for mid, m in self.memories.items()}, f, indent=2)


def store_from_synth(bundle: dict[str, Any]) -> TraceStore:
    mems = {mid: Memory(mid, m["text"], m["written_in_session"], m.get("written_at", ""))
            for mid, m in bundle["memories"].items()}
    return TraceStore(bundle["sessions"], mems)
