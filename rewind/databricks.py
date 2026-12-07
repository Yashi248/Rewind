"""Helpers for running Rewind inside a Databricks workspace.

Pure Python: no Spark or Databricks imports at module level, so it is
testable anywhere. The notebook passes in rows it reads from Unity Catalog
tables and the OpenAI-compatible client it gets from the workspace.
"""

from __future__ import annotations

import json
import math
from typing import Any, Iterable, Mapping

from .llm_policy import OpenAICompatiblePolicy, Transport
from .store import Memory, TraceStore
from .trace import Trace


def client_transport(client: Any) -> Transport:
    """Send Rewind's replay requests through an OpenAI SDK client.

    Inside a notebook the workspace hands out an already-authenticated client
    (``WorkspaceClient().serving_endpoints.get_open_ai_client()``), so no token
    needs to be copied into an environment variable.
    """

    def post(url: str, headers: dict[str, str], body: dict[str, Any]) -> dict[str, Any]:
        resp = client.chat.completions.create(**body)
        return resp.model_dump() if hasattr(resp, "model_dump") else dict(resp)

    return post


def workspace_policy(client: Any, model: str, temperature: float | None = None) -> OpenAICompatiblePolicy:
    """A real-model policy that replays through the workspace's own client."""
    policy = OpenAICompatiblePolicy(model, base_url="https://workspace/serving-endpoints",
                                    api_key_env="REWIND_UNUSED", temperature=temperature,
                                    transport=client_transport(client))
    policy._headers = lambda: {"Content-Type": "application/json"}  # auth is inside the client
    return policy


def _get(row: Any, key: str) -> Any:
    if isinstance(row, Mapping):
        return row.get(key)
    return getattr(row, key, None)


def traces_from_rows(rows: Iterable[Any]) -> list[Trace]:
    """Latest trace per session from ``rewind_traces`` rows (session_id, trace_json, created_at)."""
    latest: dict[str, tuple[Any, Trace]] = {}
    for row in rows:
        trace = Trace.from_dict(json.loads(_get(row, "trace_json")))
        created = _get(row, "created_at")
        prev = latest.get(trace.session_id)
        if prev is None or (created is not None and prev[0] is not None and created > prev[0]):
            latest[trace.session_id] = (created, trace)
    return [t for _, t in sorted(latest.values(), key=lambda ct: ct[1].session_id)]


def store_from_rows(trace_rows: Iterable[Any], memory_rows: Iterable[Any]) -> TraceStore:
    """A TraceStore from the lab's ``rewind_traces`` and ``agent_memory`` tables."""
    memories = {}
    for m in memory_rows:
        mid = str(_get(m, "memory_id"))
        written = _get(m, "written_at")
        memories[mid] = Memory(mid, str(_get(m, "text") or ""), str(_get(m, "written_in_session") or ""),
                               "" if written is None else str(written))
    return TraceStore(traces_from_rows(trace_rows), memories)


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for a rate; sensible near 0, unlike the normal approximation."""
    if n <= 0:
        return 0.0, 1.0
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def replays_needed(rate: float, target_events: int = 10) -> int:
    """Rough number of full-context replays to see ``target_events`` harmful ones at ``rate``."""
    if rate <= 0:
        return math.inf  # type: ignore[return-value]
    return math.ceil(target_events / rate)


VERDICT_SCHEMA = ("run STRING, step STRING, session_id STRING, hypothesis STRING, sources STRING, replays INT, "
                  "effect DOUBLE, e_value DOUBLE, fdr_level DOUBLE, stopped_by STRING, named BOOLEAN, "
                  "reproduction STRING, created_at TIMESTAMP")


def verdict_rows(run: str, step: str, trace: Trace, att: Any, created_at: Any) -> list[tuple]:
    """Rows for the ``rewind_verdicts`` table: one per hypothesis Rewind tested."""
    rows = []
    for h in att.hypotheses:
        srcs = ", ".join(sorted(trace.get(m).source_key or m for m in h.hypothesis.members))
        rows.append((run, step, trace.session_id, h.hypothesis.id, srcs, int(h.n), float(round(h.effect, 4)),
                     float(min(h.e_value, 1e12)), float(h.level), h.stop, bool(h.named),
                     f"{att.full_harm}/{att.full_runs}", created_at))
    return rows


def sql_statements(sql: str) -> list[str]:
    """Executable statements from a containment plan: comment lines dropped first (some contain ';')."""
    code = "\n".join(line for line in sql.splitlines() if line.strip() and not line.strip().startswith("--"))
    return [st.strip() for st in code.split(";") if st.strip()]
