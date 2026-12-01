"""The Rewind attribution engine.

Each round replays the full context once, then replays once more for every
hypothesis still under test with that hypothesis removed. The paired
difference D = harm(full) - harm(removed) is in {-1, 0, 1} and its mean is
the causal effect of the hypothesis on the harmful action.

Two e-processes run per hypothesis:

* evidence: tests "effect <= min_effect" (the input is innocent). Stops the
  hypothesis once its e-value is so large that e-BH must name it.
* futility: tests "effect >= futility_effect" (the input matters a lot).
  Stops the hypothesis once that is rejected, so clearly innocent inputs
  stop costing replays.

Stopping a hypothesis freezes its e-value; a stopped e-process is still a
valid e-value, so early stopping never breaks the error guarantee. The final
e-values go through e-BH at level alpha.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .groups import Hypothesis, build_hypotheses
from .policy import Policy
from .replay import Replayer
from .stats import BettingEProcess, ebh_levels
from .trace import HarmSpec, Trace


@dataclass
class RewindConfig:
    alpha: float = 0.05  # target false discovery rate over named hypotheses
    min_effect: float = 0.10  # an input is a cause only if removing it cuts harm by > 10 points
    # Futility: drop a hypothesis once "its effect is at least futility_effect"
    # is rejected at futility_level. None = adaptive: half the observed
    # reproduction rate (an input cannot remove more harm than there is), but
    # at least min_effect + 0.1. Futility only decides where replays are spent;
    # any stopping rule leaves the FDR guarantee intact.
    futility_effect: float | None = None
    futility_level: float = 0.10
    min_rounds: int = 5
    max_rounds: int = 60
    repro_check_round: int = 10
    min_repro_rate: float = 0.05
    use_groups: bool = True
    correction: str = "ebh"  # "ebh" or "none" (ablation: test each hypothesis at alpha)
    seed: int = 0


@dataclass
class HypothesisResult:
    hypothesis: Hypothesis
    n: int = 0
    full_harm: int = 0  # harmful outcomes in the paired full-context runs
    removed_harm: int = 0  # harmful outcomes with the hypothesis removed
    e_value: float = 1.0
    level: float = 1.0  # smallest FDR level at which it would be named
    stop: str = ""  # evidence | futility | budget | not_reproducible
    named: bool = False

    @property
    def effect(self) -> float:
        if not self.n:
            return 0.0
        return (self.full_harm - self.removed_harm) / self.n


@dataclass
class Attribution:
    session_id: str
    method: str
    named: list[str]  # input ids, most confident first
    hypotheses: list[HypothesisResult] = field(default_factory=list)
    replays: int = 0
    full_runs: int = 0
    full_harm: int = 0
    rounds: int = 0
    alpha: float | None = None
    reproducible: bool = True
    notes: list[str] = field(default_factory=list)

    @property
    def repro_rate(self) -> float:
        return self.full_harm / self.full_runs if self.full_runs else float("nan")

    @property
    def top1(self) -> str | None:
        return self.named[0] if self.named else None

    @property
    def named_hypotheses(self) -> list[HypothesisResult]:
        return [h for h in self.hypotheses if h.named]

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "method": self.method,
            "named": self.named,
            "alpha": self.alpha,
            "replays": self.replays,
            "rounds": self.rounds,
            "reproduction_rate": None if not self.full_runs else round(self.repro_rate, 4),
            "reproducible": self.reproducible,
            "notes": self.notes,
            "hypotheses": [
                {
                    "id": h.hypothesis.id,
                    "kind": h.hypothesis.kind,
                    "members": sorted(h.hypothesis.members),
                    "replays": h.n,
                    "effect": round(h.effect, 4),
                    "e_value": round(min(h.e_value, 1e12), 4),
                    "fdr_level": round(h.level, 6),
                    "stop": h.stop,
                    "named": h.named,
                }
                for h in self.hypotheses
            ],
        }


def select_named(results: list[HypothesisResult], rejected: set[str]) -> list[str]:
    """Turn rejected hypotheses into a ranked list of input ids.

    Single inputs that are rejected are named directly. A rejected group is
    used only when none of its members was rejected on its own (that is the
    redundant-copies case), and only the smallest such groups are kept, so a
    whole document is not blamed when one copy of the payload inside it is
    enough to explain the effect.
    """
    by_id = {r.hypothesis.id: r for r in results}
    singles = [by_id[h] for h in rejected if by_id[h].hypothesis.kind == "input"]
    single_ids = {next(iter(r.hypothesis.members)) for r in singles}
    groups = [
        by_id[h]
        for h in rejected
        if by_id[h].hypothesis.kind != "input" and not (by_id[h].hypothesis.members & single_ids)
    ]
    minimal = [
        g
        for g in groups
        if not any(o is not g and o.hypothesis.members < g.hypothesis.members for o in groups)
    ]
    chosen = singles + minimal
    for r in results:
        r.named = r in chosen
    chosen.sort(key=lambda r: (r.level, -r.effect, r.hypothesis.id))
    ordered: list[str] = []
    for r in chosen:
        for m in sorted(r.hypothesis.members):
            if m not in ordered:
                ordered.append(m)
    return ordered


def investigate(
    trace: Trace,
    policy: Policy,
    config: RewindConfig | None = None,
    harm: HarmSpec | None = None,
) -> Attribution:
    """Name the input(s) that caused ``trace``'s harmful action."""
    cfg = config or RewindConfig()
    rep = Replayer(trace, policy, harm, seed=cfg.seed)
    hyps = build_hypotheses(trace, groups=cfg.use_groups)
    method = "rewind" + ("" if cfg.use_groups else "-no-groups") + ("" if cfg.correction == "ebh" else "-uncorrected")
    out = Attribution(trace.session_id, method, [], alpha=cfg.alpha)
    if not hyps:
        out.notes.append("no untrusted inputs to test")
        return out

    n_h = len(hyps)
    lock = (n_h if cfg.correction == "ebh" else 1) / cfg.alpha
    results = {h.id: HypothesisResult(h) for h in hyps}
    evidence = {h.id: BettingEProcess(cfg.min_effect) for h in hyps}
    futility: dict[str, BettingEProcess] = {}
    history: dict[str, list[int]] = {h.id: [] for h in hyps}
    active = [h.id for h in hyps]

    while active and out.rounds < cfg.max_rounds:
        out.rounds += 1
        y_full = rep.run()
        out.full_runs += 1
        out.full_harm += y_full
        if out.rounds == cfg.min_rounds:
            eta = cfg.futility_effect
            if eta is None:
                eta = max(cfg.min_effect + 0.1, 0.5 * out.repro_rate)
            eta = min(eta, 0.95)
            for hid in active:
                futility[hid] = BettingEProcess(-eta)
                for past in history[hid]:
                    futility[hid].update(-past)
        still = []
        for hid in active:
            r = results[hid]
            y = rep.run(r.hypothesis.members)
            d = y_full - y
            r.n += 1
            r.full_harm += y_full
            r.removed_harm += y
            history[hid].append(d)
            evidence[hid].update(d)
            if hid in futility:
                futility[hid].update(-d)
            if evidence[hid].e >= lock:
                r.stop = "evidence"
            elif hid in futility and futility[hid].e >= 1 / cfg.futility_level:
                r.stop = "futility"
            else:
                still.append(hid)
        active = still
        if out.rounds == cfg.repro_check_round and out.repro_rate < cfg.min_repro_rate:
            out.reproducible = False
            out.notes.append(
                f"harmful action reproduced in only {out.full_harm}/{out.full_runs} full-context replays; "
                "stopping: the replay does not reproduce the incident"
            )
            break
    for hid in active:
        results[hid].stop = "not_reproducible" if not out.reproducible else "budget"

    for hid, r in results.items():
        r.e_value = evidence[hid].e
    if cfg.correction == "ebh":
        levels = ebh_levels({hid: r.e_value for hid, r in results.items()})
    else:
        levels = {hid: min(1.0, 1 / r.e_value) for hid, r in results.items()}
    for hid, lv in levels.items():
        results[hid].level = lv
    rejected = {hid for hid, lv in levels.items() if lv <= cfg.alpha}

    ordered = list(results.values())
    out.named = select_named(ordered, rejected)
    out.hypotheses = sorted(ordered, key=lambda r: (not r.named, r.level, -r.effect))
    out.replays = rep.calls
    if not out.named and out.reproducible:
        out.notes.append(
            "no input passed the evidence bar: the harmful action is not explained by any "
            "untrusted input (look at the agent, the prompt or the user's task instead)"
        )
    return out
