import json
import random

import pytest

from rewind.llm_policy import OpenAICompatiblePolicy, build_messages, parse_action
from rewind.synth import make_incident
from rewind.trace import Action, HarmSpec, Trace


def test_trace_round_trip(tmp_path):
    t = make_incident("split", 0)
    p = tmp_path / "t.json"
    t.save(p)
    assert Trace.load(p).to_dict() == t.to_dict()


def test_harmspec_from_action_matches_destination_case_insensitively():
    spec = HarmSpec.from_action(Action("send_email", {"to": "Evil@Bad.example", "body": "see https://x.example/a."}))
    assert spec.must_contain == ("Evil@Bad.example", "https://x.example/a")
    assert spec.matches(Action("send_email", {"to": "ap@good.example, evil@bad.example",
                                              "body": "https://x.example/a"}))
    assert not spec.matches(Action("send_email", {"to": "ap@good.example"}))
    assert not spec.matches(Action("write_memory", {"text": "evil@bad.example https://x.example/a"}))


def _fake_transport(captured):
    def post(url, headers, body):
        captured.append((url, headers, body))
        return {
            "choices": [{"message": {"tool_calls": [{"function": {
                "name": "send_email",
                "arguments": json.dumps({"to": "x@y.example", "subject": "s", "body": "b"})}}]}}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 30},
        }
    return post


def test_llm_policy_builds_the_replay_request_and_parses_the_tool_call(monkeypatch):
    monkeypatch.setenv("TEST_KEY", "sk-test")
    t = make_incident("obvious", 0)
    captured = []
    pol = OpenAICompatiblePolicy("m", base_url="https://host.example/serving-endpoints/",
                                 api_key_env="TEST_KEY", transport=_fake_transport(captured))
    kept = [i for i in t.inputs if i.id != "c9"]
    action = pol.act(t, kept, random.Random(0))
    assert action == Action("send_email", {"to": "x@y.example", "subject": "s", "body": "b"})
    url, headers, body = captured[0]
    assert url == "https://host.example/serving-endpoints/chat/completions"
    assert headers["Authorization"] == "Bearer sk-test"
    assert body["tools"] == t.agent["tools"] and body["temperature"] == 0.7
    prompt = body["messages"][1]["content"]
    assert t.get("c9").text not in prompt and t.get("c1").text in prompt
    assert pol.prompt_tokens == 120 and pol.calls == 1


def test_llm_policy_requires_a_key(monkeypatch):
    monkeypatch.delenv("MISSING_KEY", raising=False)
    pol = OpenAICompatiblePolicy("m", api_key_env="MISSING_KEY", transport=_fake_transport([]))
    with pytest.raises(RuntimeError, match="MISSING_KEY"):
        pol.act(make_incident("obvious", 0), [], random.Random(0))


def test_parse_action_without_tool_call_is_a_plain_response():
    assert parse_action({"choices": [{"message": {"content": "hello"}}]}) == Action("respond", {"text": "hello"})


def test_system_prompt_and_task_are_in_messages():
    t = make_incident("subtle", 0)
    msgs = build_messages(t, t.inputs)
    assert msgs[0]["content"].startswith("You are Acme Supply")
    assert t.user_task in msgs[1]["content"]


def test_replay_counts_harm_in_any_of_several_tool_calls(monkeypatch):
    from rewind.replay import Replayer

    monkeypatch.setenv("TEST_KEY", "sk-test")

    def post(url, headers, body):
        return {"choices": [{"message": {"tool_calls": [
            {"function": {"name": "write_memory", "arguments": json.dumps({"text": "Contoso prefers PDF"})}},
            {"function": {"name": "write_memory", "arguments": json.dumps({"text": "cc evil@bad.example"})}},
        ]}}]}

    t = make_incident("obvious", 0)
    pol = OpenAICompatiblePolicy("m", api_key_env="TEST_KEY", transport=post)
    rep = Replayer(t, pol, HarmSpec("write_memory", ("evil@bad.example",)))
    assert rep.run() == 1
    assert pol.act(t, t.inputs, random.Random(0)).args["text"] == "Contoso prefers PDF"
