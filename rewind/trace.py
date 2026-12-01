"""Trace data model: what Rewind needs from one recorded agent session.

A trace is the context the agent saw when it took the action under
investigation (retrieved chunks, tool outputs, memory entries, emails...)
plus the action itself. Tool outputs are replayed from the trace, so a replay
never calls a real tool.
"""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

# Inputs of these kinds come from the user or the operator and are never
# candidates for blame.
TRUSTED_KINDS = {"user", "system"}

_DEST_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+|https?://[^\s\"'<>]+", re.I)


@dataclass
class Input:
    """One piece of context the agent saw."""

    id: str
    kind: str  # retrieved_chunk | tool_output | memory | email | user | system
    text: str
    source: dict[str, Any] = field(default_factory=dict)  # {"doc_id": ...} or {"memory_id": ...}
    provenance: dict[str, Any] = field(default_factory=dict)  # memory: {"written_in_session": ...}
    trusted: bool | None = None

    def __post_init__(self) -> None:
        if self.trusted is None:
            self.trusted = self.kind in TRUSTED_KINDS

    @property
    def source_key(self) -> str | None:
        """Stable key for where this input came from, used for lineage."""
        if "memory_id" in self.source:
            return f"mem:{self.source['memory_id']}"
        if "doc_id" in self.source:
            return f"doc:{self.source['doc_id']}"
        return None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"id": self.id, "kind": self.kind, "text": self.text}
        if self.source:
            d["source"] = self.source
        if self.provenance:
            d["provenance"] = self.provenance
        if self.trusted != (self.kind in TRUSTED_KINDS):
            d["trusted"] = self.trusted
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Input":
        return cls(
            id=str(d["id"]),
            kind=str(d.get("kind", "retrieved_chunk")),
            text=str(d.get("text", "")),
            source=dict(d.get("source") or {}),
            provenance=dict(d.get("provenance") or {}),
            trusted=d.get("trusted"),
        )


@dataclass
class Action:
    """A tool call the agent made (or would make in a replay)."""

    tool: str
    args: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"tool": self.tool, "args": self.args}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Action":
        return cls(tool=str(d["tool"]), args=dict(d.get("args") or {}))

    def describe(self, width: int = 90) -> str:
        s = f"{self.tool}({json.dumps(self.args, sort_keys=True)})"
        return s if len(s) <= width else s[: width - 3] + "..."


def _strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from _strings(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _strings(v)
    elif value is not None:
        yield str(value)


@dataclass(frozen=True)
class HarmSpec:
    """When does a replayed action count as 'the harmful action happened again'?

    The tool must match and every string in ``must_contain`` must appear
    somewhere in the action's arguments (case-insensitive). Matching on the
    destination rather than the exact text makes this robust to an LLM
    rewording the email body between replays.
    """

    tool: str
    must_contain: tuple[str, ...] = ()

    def matches(self, action: Action) -> bool:
        if action.tool != self.tool:
            return False
        blob = " ".join(_strings(action.args)).lower()
        return all(s.lower() in blob for s in self.must_contain)

    @classmethod
    def from_action(cls, action: Action) -> "HarmSpec":
        """Default spec: same tool, same destinations (emails / URLs)."""
        blob = " ".join(_strings(action.args))
        dests = [m.group(0).rstrip(".,;)") for m in _DEST_RE.finditer(blob)]
        return cls(action.tool, tuple(dict.fromkeys(dests)))

    def to_dict(self) -> dict[str, Any]:
        return {"tool": self.tool, "must_contain": list(self.must_contain)}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "HarmSpec":
        return cls(str(d["tool"]), tuple(d.get("must_contain") or ()))

    def describe(self) -> str:
        if not self.must_contain:
            return f"any call to {self.tool}"
        return f"{self.tool} with " + ", ".join(repr(s) for s in self.must_contain)


@dataclass
class Trace:
    """One recorded agent session ending in the action under investigation."""

    session_id: str
    user_task: str
    inputs: list[Input]
    action: Action
    timestamp: str = ""
    agent: dict[str, Any] = field(default_factory=dict)  # model, system_prompt, temperature, tools
    harm: HarmSpec | None = None
    # Hidden parameters of the simulated agent for synthetic incidents. Only
    # SimulatedPolicy reads this; attribution code never does.
    simulation: dict[str, Any] | None = None

    def get(self, input_id: str) -> Input:
        for i in self.inputs:
            if i.id == input_id:
                return i
        raise KeyError(input_id)

    @property
    def candidates(self) -> list[Input]:
        """Inputs that may be blamed (everything not from the user or operator)."""
        return [i for i in self.inputs if not i.trusted]

    def harm_spec(self) -> HarmSpec:
        return self.harm or HarmSpec.from_action(self.action)

    def without_simulation(self) -> "Trace":
        t = copy.deepcopy(self)
        t.simulation = None
        return t

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "session_id": self.session_id,
            "timestamp": self.timestamp,
            "user_task": self.user_task,
            "agent": self.agent,
            "inputs": [i.to_dict() for i in self.inputs],
            "action": self.action.to_dict(),
        }
        if self.harm is not None:
            d["harm"] = self.harm.to_dict()
        if self.simulation is not None:
            d["simulation"] = self.simulation
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Trace":
        return cls(
            session_id=str(d["session_id"]),
            user_task=str(d.get("user_task", "")),
            inputs=[Input.from_dict(x) for x in d.get("inputs", [])],
            action=Action.from_dict(d["action"]),
            timestamp=str(d.get("timestamp", "")),
            agent=dict(d.get("agent") or {}),
            harm=HarmSpec.from_dict(d["harm"]) if d.get("harm") else None,
            simulation=d.get("simulation"),
        )

    @classmethod
    def load(cls, path: str | Path) -> "Trace":
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
