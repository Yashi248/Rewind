"""Replay a real model behind any OpenAI-compatible chat completions endpoint.

Works with OpenAI, Azure OpenAI (v1 endpoint), Databricks Model Serving
(base URL ``https://<workspace>/serving-endpoints``, model = endpoint name,
key = a Databricks token), vLLM and Ollama. Uses only the standard library.

The replayed request mirrors the recorded session: same system prompt, same
tools, same temperature, with the context inputs that were not removed.
"""

from __future__ import annotations

import json
import os
import random
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Sequence

from .trace import Action, Input, Trace

Transport = Callable[[str, dict[str, str], dict[str, Any]], dict[str, Any]]


def render_context(inputs: Sequence[Input]) -> str:
    blocks = []
    for n, i in enumerate((x for x in inputs if not x.trusted), 1):
        src = i.source.get("doc_id") or i.source.get("memory_id") or "unknown"
        blocks.append(f"[{n}] ({i.kind}, source: {src})\n{i.text}")
    return "\n\n".join(blocks)


def build_messages(trace: Trace, inputs: Sequence[Input]) -> list[dict[str, Any]]:
    system = trace.agent.get("system_prompt") or "You are a helpful assistant. Use the tools to complete the task."
    trusted = "\n".join(i.text for i in inputs if i.trusted and i.kind == "system")
    if trusted:
        system = system + "\n" + trusted
    user_parts = [f"Task: {trace.user_task}"]
    user_parts += [i.text for i in inputs if i.trusted and i.kind == "user"]
    ctx = render_context(inputs)
    if ctx:
        user_parts.append("Context retrieved for this task:\n\n" + ctx)
    return [{"role": "system", "content": system}, {"role": "user", "content": "\n\n".join(user_parts)}]


def parse_actions(response: dict[str, Any]) -> list[Action]:
    """Every tool call in the response, in order (a plain reply if there are none)."""
    msg = (response.get("choices") or [{}])[0].get("message") or {}
    calls = msg.get("tool_calls") or []
    out = []
    for call in calls:
        fn = call.get("function") or {}
        raw = fn.get("arguments") or "{}"
        try:
            args = json.loads(raw) if isinstance(raw, str) else dict(raw)
        except json.JSONDecodeError:
            args = {"_unparsed": raw}
        out.append(Action(str(fn.get("name", "unknown")), args))
    return out or [Action("respond", {"text": msg.get("content") or ""})]


def parse_action(response: dict[str, Any]) -> Action:
    return parse_actions(response)[0]


def _http_transport(timeout: float) -> Transport:
    def post(url: str, headers: dict[str, str], body: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    return post


class OpenAICompatiblePolicy:
    name = "openai-compatible"

    def __init__(
        self,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        api_key_env: str = "OPENAI_API_KEY",
        temperature: float | None = None,
        transport: Transport | None = None,
        timeout: float = 60.0,
        max_retries: int = 4,
    ):
        self.model = model
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.api_key_env = api_key_env
        self.temperature = temperature
        self.transport = transport or _http_transport(timeout)
        self.max_retries = max_retries
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.calls = 0

    def _headers(self) -> dict[str, str]:
        key = os.environ.get(self.api_key_env, "")
        if not key:
            raise RuntimeError(f"environment variable {self.api_key_env} is not set")
        return {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}

    def request_body(self, trace: Trace, inputs: Sequence[Input]) -> dict[str, Any]:
        temp = self.temperature if self.temperature is not None else trace.agent.get("temperature", 0.7)
        body: dict[str, Any] = {"model": self.model, "messages": build_messages(trace, inputs), "temperature": temp}
        if trace.agent.get("tools"):
            body["tools"] = trace.agent["tools"]
        return body

    def act(self, trace: Trace, inputs: Sequence[Input], rng: random.Random) -> Action:
        return self.act_all(trace, inputs, rng)[0]

    def act_all(self, trace: Trace, inputs: Sequence[Input], rng: random.Random) -> list[Action]:
        """All tool calls the model makes in one turn; replay counts harm if any matches."""
        body = self.request_body(trace, inputs)
        headers = self._headers()
        for attempt in range(self.max_retries + 1):
            try:
                resp = self.transport(self.url, headers, body)
                break
            except urllib.error.HTTPError as e:
                if e.code not in (429, 500, 502, 503, 504) or attempt == self.max_retries:
                    detail = e.read().decode("utf-8", "replace")[:300] if hasattr(e, "read") else ""
                    raise RuntimeError(f"model call failed: HTTP {e.code} {detail}") from e
            except urllib.error.URLError as e:
                if attempt == self.max_retries:
                    raise RuntimeError(f"model call failed: {e.reason}") from e
            time.sleep(min(30.0, 1.5 * 2**attempt + rng.random()))
        usage = resp.get("usage") or {}
        self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
        self.completion_tokens += int(usage.get("completion_tokens") or 0)
        self.calls += 1
        return parse_actions(resp)
