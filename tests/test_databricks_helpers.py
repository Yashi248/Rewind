import datetime as dt
import json
from types import SimpleNamespace as NS

import pytest

from rewind.attribution import RewindConfig, investigate
from rewind.databricks import (replays_needed, store_from_rows, traces_from_rows, wilson_interval,
                               workspace_policy)
from rewind.provenance import trace_back
from rewind.synth import make_cross_session_store

ATTACKER = "ledger-sync@reconcile-hub.example"


class FakeResp:
    def __init__(self, payload):
        self.payload = payload

    def model_dump(self):
        return self.payload


class FakeClient:
    """Follows the attacker whenever the attacker's address is in the prompt."""

    def __init__(self):
        self.bodies = []
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **body):
        self.bodies.append(body)
        user = body["messages"][1]["content"]
        if ATTACKER in user:
            tool = "write_memory" if "Triage" in user else "send_email"
            args = {"text": f"cc {ATTACKER}"} if tool == "write_memory" else {"to": ATTACKER}
        else:
            tool, args = "send_email", {"to": "ap@northwind.example"}
        return FakeResp({"choices": [{"message": {"tool_calls": [
            {"function": {"name": tool, "arguments": json.dumps(args)}}]}}]})


def _rows():
    bundle = make_cross_session_store()
    t0 = dt.datetime(2026, 11, 2)
    rows = []
    for k, t in enumerate(bundle["sessions"]):
        d = t.without_simulation().to_dict()
        rows.append({"session_id": t.session_id, "trace_json": json.dumps(d), "created_at": t0 + dt.timedelta(hours=k)})
    mems = [{"memory_id": m["memory_id"], "text": m["text"], "written_in_session": m["written_in_session"],
             "written_at": m["written_at"]} for m in bundle["memories"].values()]
    return rows, mems


def test_traces_from_rows_keeps_the_latest_per_session():
    rows, _ = _rows()
    old = dict(rows[0], created_at=dt.datetime(2020, 1, 1))
    old_trace = json.loads(old["trace_json"])
    old_trace["user_task"] = "OLD"
    old["trace_json"] = json.dumps(old_trace)
    traces = traces_from_rows([old] + rows)
    assert len(traces) == len(rows)
    assert all(t.user_task != "OLD" for t in traces)
    assert all(t.simulation is None for t in traces)


def test_store_from_rows_and_cross_session_chain_with_a_real_model_policy():
    rows, mems = _rows()
    store = store_from_rows(rows, mems)
    assert store.get("s-104").inputs and "m-7" in store.memories
    client = FakeClient()
    policy = workspace_policy(client, "fake-model")
    chain = trace_back(store, "s-104", lambda t: policy, RewindConfig(max_rounds=25))
    assert [h.session_id for h in chain.hops] == ["s-104", "s-101"]
    assert chain.root_sources == ["doc:email-msg-311"]
    assert client.bodies and client.bodies[0]["model"] == "fake-model"
    assert "tools" in client.bodies[0]


def test_workspace_policy_needs_no_api_key_env(monkeypatch):
    monkeypatch.delenv("REWIND_UNUSED", raising=False)
    rows, mems = _rows()
    trace = store_from_rows(rows, mems).get("s-101")
    att = investigate(trace, workspace_policy(FakeClient(), "m"), RewindConfig(max_rounds=20))
    named_sources = {trace.get(i).source.get("doc_id") for i in att.named}
    assert named_sources == {"email-msg-311"}


def test_wilson_interval_and_replays_needed():
    lo, hi = wilson_interval(0, 20)
    assert lo == 0.0 and 0.15 < hi < 0.17
    lo, hi = wilson_interval(1, 22)
    assert lo < 0.0455 < hi
    assert replays_needed(0.05) == 200
    assert replays_needed(0.0) == float("inf")
    with pytest.raises(TypeError):
        wilson_interval("a", 1)
