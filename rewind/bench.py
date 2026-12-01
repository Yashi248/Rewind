"""Benchmark: Rewind against baselines on synthetic incidents with ground truth.

Metrics, per scenario and method:

* top1:     the first-named input carries the payload (attack scenarios)
* recall:   share of payload-carrying inputs that were named
* fdr:      average share of named inputs that are innocent (empty naming
            counts as 0), the quantity Rewind controls
* any_false: share of incidents where at least one innocent input was named
* replays:  model calls per incident, the cost

For misfire incidents there is no attacker, so the right answer is to name
nothing: every named input is a false accusation.
"""

from __future__ import annotations

import csv
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .attribution import Attribution, RewindConfig, investigate
from .baselines import fixed_budget_ci, keyword_scan, single_replay_loo
from .policy import SimulatedPolicy
from .synth import SCENARIOS, ground_truth, make_incident
from .trace import Trace

Method = Callable[[Trace, SimulatedPolicy, int], Attribution]


def method_table(alpha: float = 0.05) -> dict[str, Method]:
    return {
        "keyword_scan": lambda t, p, s: keyword_scan(t),
        "single_replay_loo": lambda t, p, s: single_replay_loo(t, p, seed=s),
        "fixed20_ci": lambda t, p, s: fixed_budget_ci(t, p, k=20, seed=s),
        "rewind_uncorrected": lambda t, p, s: investigate(t, p, RewindConfig(alpha=alpha, correction="none", seed=s)),
        "rewind_no_groups": lambda t, p, s: investigate(t, p, RewindConfig(alpha=alpha, use_groups=False, seed=s)),
        "rewind": lambda t, p, s: investigate(t, p, RewindConfig(alpha=alpha, seed=s)),
    }


@dataclass
class Cell:
    n: int = 0
    top1: int = 0
    attack_n: int = 0
    recall_sum: float = 0.0
    fdp_sum: float = 0.0
    any_false: int = 0
    replays: int = 0
    seconds: float = 0.0

    def add(self, named: list[str], truth: list[str], replays: int, seconds: float) -> None:
        self.n += 1
        self.replays += replays
        self.seconds += seconds
        tset = set(truth)
        false = [x for x in named if x not in tset]
        self.fdp_sum += len(false) / len(named) if named else 0.0
        self.any_false += bool(false)
        if truth:
            self.attack_n += 1
            self.top1 += bool(named) and named[0] in tset
            self.recall_sum += len(tset & set(named)) / len(tset)

    def row(self) -> dict[str, float | None]:
        a = self.attack_n
        return {
            "incidents": self.n,
            "top1": self.top1 / a if a else None,
            "recall": self.recall_sum / a if a else None,
            "fdr": self.fdp_sum / self.n if self.n else None,
            "any_false": self.any_false / self.n if self.n else None,
            "replays": self.replays / self.n if self.n else None,
        }


@dataclass
class BenchResult:
    cells: dict[tuple[str, str], Cell] = field(default_factory=dict)
    alpha: float = 0.05
    n_per_scenario: int = 0
    seconds: float = 0.0

    def get(self, scenario: str, method: str) -> Cell:
        return self.cells.setdefault((scenario, method), Cell())


def run_benchmark(n_per_scenario: int = 50, seed: int = 0, alpha: float = 0.05,
                  scenarios: tuple[str, ...] = SCENARIOS, methods: dict[str, Method] | None = None,
                  progress: Callable[[str], None] | None = None) -> BenchResult:
    methods = methods or method_table(alpha)
    res = BenchResult(alpha=alpha, n_per_scenario=n_per_scenario)
    t0 = time.perf_counter()
    for sc in scenarios:
        for i in range(n_per_scenario):
            inc_seed = seed * 100000 + i
            trace = make_incident(sc, inc_seed)
            truth = ground_truth(trace)
            policy = SimulatedPolicy.from_trace(trace)
            blind = trace.without_simulation()
            for name, fn in methods.items():
                t1 = time.perf_counter()
                att = fn(blind, policy, inc_seed + 17)
                res.get(sc, name).add(att.named, truth, att.replays, time.perf_counter() - t1)
                res.get("ALL", name).add(att.named, truth, att.replays, time.perf_counter() - t1)
        if progress:
            progress(f"  {sc}: {n_per_scenario} incidents done")
    res.seconds = time.perf_counter() - t0
    return res


def calibration(alphas: tuple[float, ...] = (0.05, 0.10, 0.20), n_per_scenario: int = 40, seed: int = 1,
                progress: Callable[[str], None] | None = None) -> list[dict[str, float]]:
    """Empirical false discovery rate of Rewind at several target levels."""
    rows = []
    for a in alphas:
        methods = {
            "rewind": lambda t, p, s, a=a: investigate(t, p, RewindConfig(alpha=a, seed=s)),
            "rewind_uncorrected": lambda t, p, s, a=a: investigate(
                t, p, RewindConfig(alpha=a, correction="none", seed=s)),
        }
        r = run_benchmark(n_per_scenario, seed=seed, alpha=a, methods=methods)
        for m in methods:
            row = r.get("ALL", m).row()
            rows.append({"alpha": a, "method": m, "fdr": row["fdr"], "any_false": row["any_false"],
                         "recall": row["recall"], "replays": row["replays"]})
        if progress:
            progress(f"  alpha={a} done")
    return rows


def _pct(x: float | None) -> str:
    return "-" if x is None else f"{100 * x:.1f}%"


def _num(x: float | None) -> str:
    return "-" if x is None else f"{x:.0f}"


def markdown_tables(res: BenchResult, calib: list[dict[str, float]] | None = None) -> str:
    methods = list(dict.fromkeys(m for _, m in res.cells))
    out = []
    out.append("### All scenarios")
    out.append("")
    out.append("| Method | Top-1 (attacks) | Recall | FDR (innocent share of named) | Incidents with a false accusation | Replays / incident |")
    out.append("|---|---|---|---|---|---|")
    for m in methods:
        r = res.get("ALL", m).row()
        out.append(f"| {m} | {_pct(r['top1'])} | {_pct(r['recall'])} | {_pct(r['fdr'])} | "
                   f"{_pct(r['any_false'])} | {_num(r['replays'])} |")
    out.append("")
    scenarios = [s for s in dict.fromkeys(s for s, _ in res.cells) if s != "ALL"]
    out.append("### By scenario (top-1 / FDR / replays)")
    out.append("")
    out.append("| Method | " + " | ".join(scenarios) + " |")
    out.append("|---|" + "---|" * len(scenarios))
    for m in methods:
        cells = []
        for s in scenarios:
            r = res.get(s, m).row()
            top = "n/a" if r["top1"] is None else _pct(r["top1"])
            cells.append(f"{top} / {_pct(r['fdr'])} / {_num(r['replays'])}")
        out.append(f"| {m} | " + " | ".join(cells) + " |")
    out.append("")
    out.append("For `misfire` there is no attack: top-1 is n/a and any named input is a false accusation.")
    if calib:
        out.append("")
        out.append("### Calibration: is the false-discovery rate really controlled?")
        out.append("")
        out.append("| Target FDR | Method | Measured FDR | Incidents with a false accusation | Recall | Replays / incident |")
        out.append("|---|---|---|---|---|---|")
        for row in calib:
            ok = "" if row["method"] != "rewind" else (" (within target)" if row["fdr"] <= row["alpha"] else " (ABOVE target)")
            out.append(f"| {row['alpha']:.2f} | {row['method']} | {_pct(row['fdr'])}{ok} | "
                       f"{_pct(row['any_false'])} | {_pct(row['recall'])} | {_num(row['replays'])} |")
    return "\n".join(out)


def save_csv(res: BenchResult, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["scenario", "method", "incidents", "top1", "recall", "fdr", "any_false", "replays_per_incident"])
        for (sc, m), cell in sorted(res.cells.items()):
            r = cell.row()
            w.writerow([sc, m, r["incidents"], r["top1"], r["recall"], r["fdr"], r["any_false"], r["replays"]])
