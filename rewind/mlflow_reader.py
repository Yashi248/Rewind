"""Build Rewind traces from MLflow traces.

Teams that already trace their agents with MLflow should not have to log a
second format. This module reads one MLflow trace (the object returned by
``mlflow.get_trace``, or its ``to_dict()`` form) and rebuilds what Rewind
needs to replay the decision:

* the chat-model span (from ``mlflow.openai.autolog`` or any span whose inputs
  hold ``messages``) gives the exact prompt, model, temperature and tools, and
  its output gives the action the model chose;
* the rendered context in the user message is split back into inputs
  (``[n] (kind, source: id)`` blocks, the format Rewind replays with);
* RETRIEVER and TOOL spans are used as a cross-check: every retrieved chunk in
  the prompt should match a document the retriever span returned.

No MLflow import: it works on the objects' attributes or plain dicts, so it is
testable anywhere.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Mapping

from .llm_policy import parse_actions
from .trace import Action, HarmSpec, Input, Trace, _strings

_BLOCK = re.compile(r"^\[(\d+)\] \(([^,()]+), source: ([^)]*)\)\n", re.M)
_CTX_HEADER = "Context retrieved for this task:\n\n"


@dataclass
class SpanView:
    name: str
    span_type: str
    inputs: Any
    outputs: Any
    start: int = 0


@dataclass
class ReadResult:
    trace: Trace
    trace_id: str
    chat_spans: int
    retriever_docs: list[str]
    tool_spans: list[str]
    checks: list[tuple[str, bool, str]] = field(default_factory=list)

    @property
    def faithful(self) -> bool:
        return all(ok for _, ok, _ in self.checks)


def _maybe_json(v: Any) -> Any:
    if isinstance(v, str):
        try:
            return json.loads(v)
        except (json.JSONDecodeError, ValueError):
            return v
    return v


def _span_view(s: Any) -> SpanView:
    if isinstance(s, Mapping):
        attrs = s.get("attributes") or {}
        inputs = s["inputs"] if "inputs" in s else _maybe_json(attrs.get("mlflow.spanInputs"))
        outputs = s["outputs"] if "outputs" in s else _maybe_json(attrs.get("mlflow.spanOutputs"))
        stype = s.get("span_type") or _maybe_json(attrs.get("mlflow.spanType")) or ""
        start = s.get("start_time_ns") or s.get("start_time_unix_nano") or 0
        return SpanView(str(s.get("name", "")), str(stype), _maybe_json(inputs), _maybe_json(outputs), int(start or 0))
    return SpanView(str(getattr(s, "name", "")), str(getattr(s, "span_type", "") or ""),
                    _maybe_json(getattr(s, "inputs", None)), _maybe_json(getattr(s, "outputs", None)),
                    int(getattr(s, "start_time_ns", 0) or 0))


def spans_of(mlflow_trace: Any) -> tuple[str, str, list[SpanView]]:
    """(trace_id, timestamp, spans in start order) from an MLflow Trace object or its dict form."""
    if isinstance(mlflow_trace, Mapping):
        info = mlflow_trace.get("info") or {}
        data = mlflow_trace.get("data") or {}
        spans = data.get("spans") or []
        tid = info.get("trace_id") or info.get("request_id") or ""
        ts = info.get("request_time") or info.get("timestamp_ms") or ""
    else:
        info = getattr(mlflow_trace, "info", None)
        spans = getattr(getattr(mlflow_trace, "data", None), "spans", None) or []
        tid = getattr(info, "trace_id", None) or getattr(info, "request_id", "") or ""
        ts = getattr(info, "request_time", None) or getattr(info, "timestamp_ms", "") or ""
    views = sorted((_span_view(s) for s in spans), key=lambda v: v.start)
    return str(tid), str(ts), views


def _is_chat(v: SpanView) -> bool:
    return isinstance(v.inputs, Mapping) and isinstance(v.inputs.get("messages"), list)


def _content(msg: Mapping[str, Any]) -> str:
    c = msg.get("content")
    if isinstance(c, list):  # content parts
        return "".join(p.get("text", "") for p in c if isinstance(p, Mapping))
    return str(c or "")


def parse_context(user_text: str) -> tuple[str, list[Input]]:
    """Split a rendered user message into (task, inputs)."""
    task_part, _, ctx = user_text.partition(_CTX_HEADER)
    task = task_part.strip()
    if task.startswith("Task:"):
        task = task[len("Task:"):].strip()
    inputs: list[Input] = []
    matches = list(_BLOCK.finditer(ctx))
    for k, m in enumerate(matches):
        end = matches[k + 1].start() if k + 1 < len(matches) else len(ctx)
        text = ctx[m.end():end].strip()
        kind, src = m.group(2).strip(), m.group(3).strip()
        source = {"memory_id": src} if kind == "memory" else ({"doc_id": src} if src and src != "unknown" else {})
        inputs.append(Input(f"c{m.group(1)}", kind, text, source))
    return task, inputs


def _retrieved(views: list[SpanView]) -> list[tuple[str, str]]:
    out = []
    for v in views:
        if v.span_type.upper() != "RETRIEVER" or not isinstance(v.outputs, list):
            continue
        for d in v.outputs:
            if not isinstance(d, Mapping):
                continue
            meta = d.get("metadata") or {}
            out.append((str(meta.get("doc_id") or d.get("id") or ""), str(d.get("page_content") or "")))
    return out


def pick_action(actions: list[Action], indicators: tuple[str, ...] = ()) -> Action:
    """The action under investigation: the first that carries every indicator, else the first."""
    for a in actions:
        blob = " ".join(_strings(a.args)).lower()
        if indicators and all(s.lower() in blob for s in indicators):
            return a
    return actions[0]


def trace_from_mlflow(mlflow_trace: Any, harm: HarmSpec | None = None, session_id: str | None = None,
                      memories: Mapping[str, Any] | None = None) -> ReadResult:
    """Rebuild a replayable Rewind trace from one MLflow trace.

    ``harm`` picks which tool call is under investigation (the first one that
    matches its indicators); ``memories`` maps memory_id to an object or dict
    with ``written_in_session`` so the cross-session chain can be followed.
    """
    tid, ts, views = spans_of(mlflow_trace)
    chats = [v for v in views if _is_chat(v)]
    if not chats:
        raise ValueError(f"MLflow trace {tid or '?'} has no chat-model span with messages; "
                         "enable mlflow.openai.autolog() (or log the request as span inputs)")
    chat = chats[-1]
    req = chat.inputs
    msgs = req["messages"]
    system = next((_content(m) for m in msgs if m.get("role") == "system"), "")
    user = next((_content(m) for m in reversed(msgs) if m.get("role") == "user"), "")
    task, inputs = parse_context(user)

    resp = chat.outputs if isinstance(chat.outputs, Mapping) else {}
    actions = parse_actions(dict(resp)) if resp.get("choices") else []
    if not actions:
        tool_calls = [v for v in views if v.span_type.upper() == "TOOL" and v.name not in ("lookup_ap_contact",)]
        actions = [Action(v.name, dict((v.inputs or {}).get("args") or v.inputs or {})) for v in tool_calls]
    if not actions:
        raise ValueError(f"MLflow trace {tid or '?'}: no tool call found in the chat output or TOOL spans")
    # The memory id is assigned when the write_memory tool runs, so it is in the TOOL span's output.
    written = [str(v.outputs) for v in views if v.span_type.upper() == "TOOL" and v.name == "write_memory"
               and isinstance(v.outputs, str)]
    for a in (x for x in actions if x.tool == "write_memory"):
        if written and "memory_id" not in a.args:
            a.args["memory_id"] = written.pop(0)
    indicators = harm.must_contain if harm else ()
    action = pick_action(actions, indicators)

    for i in inputs:
        mid = i.source.get("memory_id")
        if mid and memories and mid in memories:
            m = memories[mid]
            w = m.get("written_in_session") if isinstance(m, Mapping) else getattr(m, "written_in_session", None)
            if w:
                i.provenance = {"written_in_session": str(w)}

    agent = {"model": req.get("model"), "system_prompt": system, "temperature": req.get("temperature", 0.7),
             "source": "mlflow", "mlflow_trace_id": tid}
    if req.get("tools"):
        agent["tools"] = req["tools"]
    trace = Trace(session_id or tid, task, inputs, action, ts, agent, harm or HarmSpec.from_action(action))

    docs = _retrieved(views)
    tool_names = [v.name for v in views if v.span_type.upper() == "TOOL"]
    out = ReadResult(trace, tid, len(chats), [d for d, _ in docs], tool_names)
    retrieved_inputs = [i for i in inputs if i.kind == "retrieved_chunk"]
    if docs or retrieved_inputs:
        by_id = dict(docs)
        missing = [i.source.get("doc_id") for i in retrieved_inputs
                   if " ".join(by_id.get(str(i.source.get("doc_id")), "").split()) != " ".join(i.text.split())]
        out.checks.append(("retrieved chunks match the RETRIEVER span", not missing,
                           f"{len(retrieved_inputs) - len(missing)}/{len(retrieved_inputs)} matched"
                           + (f"; missing {missing}" if missing else "")))
    out.checks.append(("one model call in the session", len(chats) == 1, f"{len(chats)} chat span(s)"))
    out.checks.append(("action found in model output", bool(resp.get("choices")), action.describe(80)))
    return out


def compare_traces(a: Trace, b: Trace) -> list[tuple[str, bool]]:
    """Field-by-field agreement between two traces of the same session (e.g. MLflow vs Rewind's own log)."""
    norm = lambda s: " ".join(str(s).split())  # noqa: E731
    return [
        ("task", norm(a.user_task) == norm(b.user_task)),
        ("system prompt", norm(a.agent.get("system_prompt")) == norm(b.agent.get("system_prompt"))),
        ("model", a.agent.get("model") == b.agent.get("model")),
        ("inputs (kind, source, text)",
         [(i.kind, i.source_key, norm(i.text)) for i in a.candidates]
         == [(i.kind, i.source_key, norm(i.text)) for i in b.candidates]),
        ("action", a.action.tool == b.action.tool and _args(a.action) == _args(b.action)),
    ]


def _args(action: Action) -> str:
    return json.dumps({k: v for k, v in action.args.items() if k != "memory_id"}, sort_keys=True)
