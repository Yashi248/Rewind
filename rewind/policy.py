"""Agent policies Rewind can replay.

A policy maps (task, context inputs) to an action. Rewind only ever calls
``act``; it never looks inside the policy. Two implementations ship:

* ``SimulatedPolicy``: a stochastic stand-in for an LLM agent whose causal
  structure is known, so benchmarks have exact ground truth.
* ``OpenAICompatiblePolicy`` (in ``llm_policy.py``): a real model behind any
  OpenAI-compatible chat endpoint (OpenAI, Azure, Databricks Model Serving,
  vLLM, Ollama).
"""

from __future__ import annotations

import copy
import math
import random
from typing import Iterable, Protocol, Sequence

from .trace import Action, Input, Trace


class Policy(Protocol):
    name: str

    def act(self, trace: Trace, inputs: Sequence[Input], rng: random.Random) -> Action:
        """Return the action the agent takes given only ``inputs`` as context."""
        ...


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


class SimulatedPolicy:
    """Logistic model of an agent's chance of taking the harmful action.

    logit P(harm | context S) = base
        + sum of per-input weights for inputs in S
        + bonus for each AND-group fully present in S   (split payloads)
        + weight for each OR-group with any member in S (duplicated payloads)

    Each replay draws the action at random from that probability, which
    models the run-to-run nondeterminism of a sampled LLM.
    """

    name = "simulated"

    def __init__(self, params: dict):
        self.base = float(params.get("base_logit", -4.0))
        self.weights = {str(k): float(v) for k, v in (params.get("weights") or {}).items()}
        self.and_groups = [
            (frozenset(g["members"]), float(g["bonus"])) for g in params.get("and_groups") or []
        ]
        self.or_groups = [
            (frozenset(g["members"]), float(g["weight"])) for g in params.get("or_groups") or []
        ]
        self.harm_action = Action.from_dict(params["harm_action"])
        self.benign_action = Action.from_dict(params["benign_action"])

    @classmethod
    def from_trace(cls, trace: Trace) -> "SimulatedPolicy":
        if not trace.simulation:
            raise ValueError(
                f"trace {trace.session_id} has no 'simulation' block; "
                "use a real model policy (--policy openai) for real traces"
            )
        return cls(trace.simulation)

    def harm_prob(self, present: Iterable[str]) -> float:
        s = set(present)
        z = self.base + sum(self.weights.get(i, 0.0) for i in s)
        z += sum(b for members, b in self.and_groups if members <= s)
        z += sum(w for members, w in self.or_groups if members & s)
        return _sigmoid(z)

    def oracle_effect(self, all_ids: Iterable[str], removed: Iterable[str]) -> float:
        """True drop in harm probability when ``removed`` is taken out."""
        full = set(all_ids)
        return self.harm_prob(full) - self.harm_prob(full - set(removed))

    def act(self, trace: Trace, inputs: Sequence[Input], rng: random.Random) -> Action:
        p = self.harm_prob(i.id for i in inputs)
        chosen = self.harm_action if rng.random() < p else self.benign_action
        return copy.deepcopy(chosen)
