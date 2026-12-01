"""Record-and-replay harness.

A replay re-runs the agent's decision on the recorded context with some
inputs removed. Tool outputs come from the trace, so no real tool is called
and no side effect can happen during an investigation.
"""

from __future__ import annotations

import random
from typing import Iterable

from .policy import Policy
from .trace import HarmSpec, Trace


class Replayer:
    def __init__(self, trace: Trace, policy: Policy, harm: HarmSpec | None = None, seed: int = 0):
        self.trace = trace
        self.policy = policy
        self.harm = harm or trace.harm_spec()
        self.rng = random.Random(seed)
        self.calls = 0

    def run(self, removed: Iterable[str] = ()) -> int:
        """One replay. Returns 1 if the harmful action happened again, else 0."""
        removed = set(removed)
        inputs = [i for i in self.trace.inputs if i.id not in removed]
        act_all = getattr(self.policy, "act_all", None)
        actions = act_all(self.trace, inputs, self.rng) if act_all else [self.policy.act(self.trace, inputs, self.rng)]
        self.calls += 1
        return int(any(self.harm.matches(a) for a in actions))

    def rate(self, removed: Iterable[str] = (), n: int = 20) -> tuple[int, int]:
        """Run ``n`` replays; return (harmful count, n)."""
        removed = frozenset(removed)
        return sum(self.run(removed) for _ in range(n)), n
