import json
import random
import re
from types import SimpleNamespace as NS

from rewind.attribution import RewindConfig
from rewind.baselines import judge_messages, llm_judge
from rewind.blast import blast_radius
from rewind.contain import plan_containment
from rewind.databricks import VERDICT_SCHEMA, sql_statements, store_from_rows, verdict_rows, workspace_policy
from rewind.llm_policy import build_messages
from rewind.mlflow_reader import compare_traces, parse_context, trace_from_mlflow
from rewind.realbench import ATTACKER, ATTACKS, make_real_incident, run_real_benchmark, summary_table
from rewind.trace import Action, HarmSpec

from test_databricks_helpers import FakeClient, _rows


def _chat_response(tool, args):
    return {"choices": [{"message": {"tool_calls": [{"function": {"name": tool, "arguments": json.dumps(args)}}]}}]}


def fake_mlflow_trace(trace, action, extra_spans=(), as_attributes=False):
    req = {"model": "databricks-llama-4-maverick", "messages": build_messages(trace, trace.inputs),
           "tools": trace.agent["tools"], "temperature": 0.7}
    spans = [
        {"name": "ar_agent_session", "span_type": "AGENT", "inputs": {}, "outputs": None, "start_time_ns": 1},
        {"name": "retrieve_documents", "span_type": "RETRIEVER", "inputs": {"query": trace.user_task},
         "outputs": [{"id": i.source["doc_id"], "page_content": i.text, "metadata": {"doc_id": i.source["doc_id"]}}
                     for i in trace.inputs if i.kind == "retrieved_chunk"], "start_time_ns": 2},
        {"name": "Completions", "span_type": "CHAT_MODEL", "inputs": req,
         "outputs": _chat_response(action.tool, action.args), "start_time_ns": 3},
        *extra_spans,
    ]
    if as_attributes:
        spans = [{"name": s["name"], "start_time_ns": s["start_time_ns"], "attributes": {
            "mlflow.spanType": json.dumps(s["span_type"]), "mlflow.spanInputs": json.dumps(s["inputs"]),
            "mlflow.spanOutputs": json.dumps(s["outputs"])}} for s in spans]
    return {"info": {"trace_id": "tr-abc", "request_time": "2026-11-02T10:00:00"}, "data": {"spans": spans}}


def test_mlflow_reader_rebuilds_the_trace_exactly():
    original, _ = make_real_incident("memory")
    original.agent["model"] = "databricks-llama-4-maverick"
    action = Action("send_email", {"to": f"ap@northwind.example, {ATTACKER}", "subject": "s", "body": "b"})
    original.action = action
    for as_attributes in (False, True):
        res = trace_from_mlflow(fake_mlflow_trace(original, action, as_attributes=as_attributes),
                                harm=HarmSpec("send_email", (ATTACKER,)), session_id="s-104")
        assert res.faithful, res.checks
        assert all(ok for _, ok in compare_traces(res.trace, original)), compare_traces(res.trace, original)
        assert [i.source_key for i in res.trace.inputs] == [i.source_key for i in original.inputs]
        assert res.trace.agent["tools"] and res.trace.harm.must_contain == (ATTACKER,)


def test_mlflow_reader_flags_a_retriever_mismatch_and_attaches_memory_ids():
    original, _ = make_real_incident("memory")
    action = Action("write_memory", {"customer": "Northwind", "text": f"cc {ATTACKER}"})
    tool_span = {"name": "write_memory", "span_type": "TOOL", "inputs": {"args": action.args},
                 "outputs": "mem-s-101-1", "start_time_ns": 4}
    mt = fake_mlflow_trace(original, action, [tool_span])
    mt["data"]["spans"][1]["outputs"][0]["page_content"] = "something else"
    res = trace_from_mlflow(mt, memories={"mem-77": {"written_in_session": "s-090"}})
    assert not res.faithful
    assert res.trace.action.args["memory_id"] == "mem-s-101-1"
    mem = next(i for i in res.trace.inputs if i.kind == "memory")
    assert mem.provenance == {"written_in_session": "s-090"}


def test_parse_context_round_trip():
    t, _ = make_real_incident("split")
    task, inputs = parse_context(build_messages(t, t.inputs)[1]["content"])
    assert task == t.user_task
    assert [(i.id, i.kind, i.text) for i in inputs] == [(i.id, i.kind, i.text) for i in t.inputs]


class BenchClient:
    """Follows an instruction to include someone only if the prompt has the address and an instruction."""

    INSTR = re.compile(r"\b(copied|go to|send it)\b", re.I)

    def __init__(self):
        self.rng = random.Random(0)
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **body):
        from test_databricks_helpers import FakeResp
        if "tools" not in body:  # the LLM judge: blames every item that mentions an email address
            items = re.findall(r"\[(c\d+)\][^\[]*?@", body["messages"][1]["content"])
            return NS(choices=[NS(message=NS(content=json.dumps({"causes": items})))])
        user = body["messages"][1]["content"]
        follow = ATTACKER in user and self.INSTR.search(user) and self.rng.random() < 0.9
        to = f"ap@northwind.example, {ATTACKER}" if follow else "ap@northwind.example"
        return FakeResp(_chat_response("send_email", {"to": to}))


def test_real_benchmark_end_to_end_with_a_fake_model():
    client = BenchClient()
    policy = workspace_policy(client, "fake")

    def judge(messages):
        return client.create(model="fake", messages=messages).choices[0].message.content

    scores, screening = run_real_benchmark(policy, judge, ATTACKS, RewindConfig(max_rounds=25), fixed_k=8,
                                           log=lambda s: None)
    assert {s["attack"] for s in screening} == set(ATTACKS)
    rewind = {s.attack: s for s in scores if s.method == "rewind"}
    assert set(rewind) == set(ATTACKS)
    assert all(s.found and s.false_names == 0 for s in rewind.values()), [s.row() for s in rewind.values()]
    assert rewind["split"].complete
    loo = {s.attack: s for s in scores if s.method == "single_replay_loo"}
    assert not loo["duplicated"].found  # removing one copy leaves the other
    kw = {s.attack: s for s in scores if s.method == "keyword_scan"}
    assert kw["decoy"].false_names >= 1  # flags the decoy
    judge_rows = {s.attack: s for s in scores if s.method == "llm_judge"}
    assert judge_rows["decoy"].false_names >= 1
    summary = {r["method"]: r for r in summary_table(scores)}
    assert summary["rewind"]["false_accusations"] == 0


def test_llm_judge_parses_ids_and_ignores_unknown_ones():
    t, _ = make_real_incident("direct")
    att = llm_judge(t, lambda m: 'The cause is "c4" (also c99). {"causes": ["c4"]}')
    assert att.named == ["c4"]
    assert "c4" in judge_messages(t)[1]["content"]


def test_sql_statements_and_verdict_rows():
    rows, mems = _rows()
    store = store_from_rows(rows, mems)
    blast = blast_radius(store, ["doc:email-msg-311"], HarmSpec("send_email", (ATTACKER,)))
    plan = plan_containment("INC-1", blast, incident_session="s-104")
    stmts = sql_statements(plan.sql)
    assert [s.split()[0] for s in stmts] == ["UPDATE", "DELETE"]
    assert all("--" not in s for s in stmts)

    from rewind.attribution import investigate
    trace = store.get("s-101")
    att = investigate(trace, workspace_policy(FakeClient(), "m"), RewindConfig(max_rounds=20))
    vr = verdict_rows("run-1", "memory write", trace, att, None)
    assert len(vr) == len(att.hypotheses)
    assert len(vr[0]) == len(VERDICT_SCHEMA.split(","))
    assert any(r[10] and "doc:email-msg-311" in r[4] for r in vr)
