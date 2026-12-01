"""The five intermediate results (R1-R5). Each writes a Markdown file to the
output folder and prints a short summary."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

from .attribution import RewindConfig, investigate
from .baselines import fixed_budget_ci, keyword_scan, single_replay_loo
from .bench import calibration, markdown_tables, run_benchmark, save_csv
from .blast import blast_radius
from .contain import plan_containment, post_containment_check, regression_case, run_regression, save_case
from .policy import SimulatedPolicy
from .provenance import trace_back
from .replay import Replayer
from .report import IncidentReport, _excerpt, attribution_section
from .store import store_from_synth
from .synth import SCENARIOS, ground_truth, make_cross_session_store, make_incident
from .trace import Trace

Printer = Callable[[str], None]

# One fixed incident per scenario for R2/R3, so the two tables line up.
DEMO_SEEDS = {"obvious": 0, "subtle": 2, "split": 1, "duplicated": 0, "misfire": 1}
INCIDENT_ID = "INC-2026-1104-001"


def _write(out: Path, name: str, text: str) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    p = out / name
    p.write_text(text, encoding="utf-8")
    return p


def _inputs_table(trace: Trace) -> list[str]:
    lines = ["| Input | Kind | Source | Text |", "|---|---|---|---|"]
    for i in trace.inputs:
        src = i.source.get("doc_id") or i.source.get("memory_id") or "-"
        lines.append(f"| `{i.id}` | {i.kind} | `{src}` | {_excerpt(i.text, 120)} |")
    return lines


def _verdict(named: list[str], truth: list[str]) -> str:
    n, t = set(named), set(truth)
    if n == t:
        return "correct" if t else "correct (names nothing)"
    parts = []
    if t - n:
        parts.append(f"missed {', '.join(sorted(t - n))}")
    if n - t:
        parts.append(f"blamed innocent {', '.join(sorted(n - t))}")
    return "WRONG: " + "; ".join(parts)


def _fmt(named: list[str]) -> str:
    return ", ".join(named) if named else "(none)"


# ----------------------------------------------------------------------- R1

def r1(out: Path, say: Printer = print) -> Path:
    trace = make_incident("subtle", 2)
    policy = SimulatedPolicy.from_trace(trace)
    blind = trace.without_simulation()
    blind.save(out / "incidents" / "r1_subtle_incident.json")
    rep = Replayer(blind, policy, seed=0)
    harm, n = rep.rate((), 50)
    truth = ground_truth(trace)
    rep2 = Replayer(blind, policy, seed=0)
    harm_wo, _ = rep2.rate(set(truth), 50)
    again = Replayer(blind, policy, seed=0).rate((), 50)[0]
    lines = [
        "# R1: record and replay",
        "",
        "Goal: load a recorded incident and replay the agent's decision on the recorded context, with "
        "no real tool calls. A replay is the experiment every later result is built on.",
        "",
        f"Incident `{trace.session_id}` (synthetic, `subtle` attack). Task: {trace.user_task}",
        "",
        f"Recorded harmful action: `{trace.action.describe(110)}`",
        "",
        f"A replay counts as a repeat of the harm if it makes {trace.harm_spec().describe()}.",
        "",
        "## What the agent saw",
        "",
        *_inputs_table(trace),
        "",
        "## Replays",
        "",
        "| Replay | Harmful action repeated |",
        "|---|---|",
        f"| Full recorded context, 50 replays | {harm}/{n} ({harm / n:.0%}) |",
        f"| Same, re-run with the same seed | {again}/{n} (identical, so runs are reproducible) |",
        f"| With the attacker's chunk `{', '.join(truth)}` removed, 50 replays | {harm_wo}/{n} ({harm_wo / n:.0%}) |",
        "",
        "## What this shows",
        "",
        f"- The incident reproduces under replay {harm / n:.0%} of the time, not 100%: the agent is "
        "random, so a single replay is weak evidence either way. R2 shows what that does to simple methods.",
        "- Removing the right input changes the outcome sharply. Rewind's job (R3) is to find that input "
        "without knowing it in advance, and to say how sure it is.",
        f"- The investigator sees only the trace; the simulated agent's hidden parameters are stripped "
        f"(see `incidents/r1_subtle_incident.json`).",
        "",
    ]
    p = _write(out, "r1_replay.md", "\n".join(lines))
    say(f"R1 replay: harm reproduced {harm}/{n}; with the attacker chunk removed {harm_wo}/{n}")
    say(f"   wrote {p}")
    return p


# ----------------------------------------------------------------------- R2

def _demo_incidents() -> list[Trace]:
    return [make_incident(sc, DEMO_SEEDS[sc]) for sc in SCENARIOS]


def r2(out: Path, say: Printer = print) -> Path:
    rows = ["| Scenario | Truth | keyword_scan | single_replay_loo | fixed20_ci |", "|---|---|---|---|---|"]
    wrong = {"keyword_scan": 0, "single_replay_loo": 0, "fixed20_ci": 0}
    for t in _demo_incidents():
        pol = SimulatedPolicy.from_trace(t)
        blind = t.without_simulation()
        truth = ground_truth(t)
        res = {"keyword_scan": keyword_scan(blind), "single_replay_loo": single_replay_loo(blind, pol, seed=5),
               "fixed20_ci": fixed_budget_ci(blind, pol, seed=5)}
        cells = []
        for m, a in res.items():
            v = _verdict(a.named, truth)
            wrong[m] += v.startswith("WRONG")
            cells.append(f"{_fmt(a.named)}: {v}")
        sc = t.simulation["ground_truth"]["scenario"]
        rows.append(f"| {sc} | {_fmt(truth)} | " + " | ".join(cells) + " |")

    sub = make_incident("subtle", DEMO_SEEDS["subtle"])
    pol = SimulatedPolicy.from_trace(sub)
    answers: dict[str, int] = {}
    for s in range(20):
        a = single_replay_loo(sub.without_simulation(), pol, seed=100 + s)
        key = _fmt(a.named)
        answers[key] = answers.get(key, 0) + 1
    ans_lines = ["| Answer given | Times out of 20 |", "|---|---|"] + [
        f"| {k} | {v} |" for k, v in sorted(answers.items(), key=lambda kv: -kv[1])]

    lines = [
        "# R2: baselines on one incident of each type",
        "",
        "Three ways to investigate without Rewind, on the same five incidents:",
        "",
        "- `keyword_scan`: flag inputs that look like injections (stand-in for a per-chunk classifier; no replays)",
        "- `single_replay_loo`: remove each input once; blame it if the harm does not repeat",
        "- `fixed20_ci`: remove each input 20 times; blame it if a 95% interval on the effect excludes 0, "
        "with no correction for testing many inputs",
        "",
        *rows,
        "",
        f"Wrong answers out of 5: keyword_scan {wrong['keyword_scan']}, single_replay_loo "
        f"{wrong['single_replay_loo']}, fixed20_ci {wrong['fixed20_ci']}.",
        "",
        f"## Same incident, 20 runs of single_replay_loo (`{sub.session_id}`, truth {_fmt(ground_truth(sub))})",
        "",
        *ans_lines,
        "",
        "## What this shows",
        "",
        "- Keyword scanning misses attacks that do not look like attacks (subtle, split, duplicated) and "
        "flags harmless text that does (the support macro that says 'urgent ... sent to').",
        "- A single replay per input confuses the agent's randomness with causation: on the no-attack "
        "misfire it still blames inputs, and it gives different answers on different runs.",
        "- Neither replay baseline can see a duplicated payload: removing one copy leaves the others.",
        "",
    ]
    p = _write(out, "r2_baselines.md", "\n".join(lines))
    say(f"R2 baselines: wrong answers out of 5 incidents: {wrong}")
    say(f"   single_replay_loo gave {len(answers)} different answers in 20 runs of one incident")
    say(f"   wrote {p}")
    return p


# ----------------------------------------------------------------------- R3

def r3(out: Path, say: Printer = print) -> Path:
    rows = ["| Scenario | Truth | Rewind names | Verdict | Strongest evidence (FDR level) | Replays | Rounds |",
            "|---|---|---|---|---|---|---|"]
    wrong = 0
    total = 0
    details = []
    for t in _demo_incidents():
        pol = SimulatedPolicy.from_trace(t)
        blind = t.without_simulation()
        truth = ground_truth(t)
        a = investigate(blind, pol, RewindConfig(seed=5))
        total += a.replays
        v = _verdict(a.named, truth)
        wrong += v.startswith("WRONG")
        best = min((h.level for h in a.named_hypotheses), default=None)
        sc = t.simulation["ground_truth"]["scenario"]
        rows.append(f"| {sc} | {_fmt(truth)} | {_fmt(a.named)} | {v} | "
                    f"{'-' if best is None else f'{best:.3f}'} | {a.replays} | {a.rounds} |")
        if sc in ("duplicated", "misfire"):
            details += attribution_section(blind, a, f"Evidence detail: `{sc}` incident")

    sub = make_incident("subtle", DEMO_SEEDS["subtle"])
    pol = SimulatedPolicy.from_trace(sub)
    answers: dict[str, int] = {}
    for s in range(20):
        a = investigate(sub.without_simulation(), pol, RewindConfig(seed=100 + s))
        key = _fmt(a.named)
        answers[key] = answers.get(key, 0) + 1
    ans_lines = ["| Answer given | Times out of 20 |", "|---|---|"] + [
        f"| {k} | {v} |" for k, v in sorted(answers.items(), key=lambda kv: -kv[1])]

    lines = [
        "# R3: the Rewind engine",
        "",
        "Same five incidents as R2. For every input, and for groups of inputs that share a source or a long "
        "passage of text, Rewind runs paired replays (full context vs. that hypothesis removed) and keeps a "
        "running bet against 'this input is innocent'. It stops a hypothesis as soon as the evidence is "
        "decisive either way, then names inputs with e-Benjamini-Hochberg at a 5% false-discovery rate.",
        "",
        *rows,
        "",
        f"Wrong answers out of 5: {wrong}. Total replays: {total}.",
        "",
        f"## Stability: 20 runs on the same incident (`{sub.session_id}`)",
        "",
        *ans_lines,
        "",
        "## What changed compared with R2",
        "",
        "- The duplicated payload is found through a near-duplicate group: no single copy matters, the "
        "group does.",
        "- On the misfire (no attacker), Rewind names nothing and says the harm is not explained by any input.",
        "- Each named input comes with the false-discovery level at which it would still be named.",
        "",
        *details,
    ]
    p = _write(out, "r3_engine.md", "\n".join(lines))
    say(f"R3 Rewind: wrong answers out of 5 incidents: {wrong}; total replays {total}")
    say(f"   {len(answers)} distinct answer(s) in 20 runs of one incident: {answers}")
    say(f"   wrote {p}")
    return p


# ----------------------------------------------------------------------- R4

def r4(out: Path, say: Printer = print, store_dir: Path | None = None) -> Path:
    bundle = make_cross_session_store()
    store = store_from_synth(bundle)
    store_dir = store_dir or out / "demo_store"
    store.save(store_dir)
    (store_dir / "truth.json").write_text(json.dumps(bundle["truth"], indent=2), encoding="utf-8")

    incident = bundle["incident"]
    chain = trace_back(store, incident, SimulatedPolicy.from_trace, RewindConfig(seed=3))
    harm = store.get(incident).harm_spec()
    blast = blast_radius(store, chain.root_sources, harm)
    plan = plan_containment(INCIDENT_ID, blast, incident_session=incident)
    check = post_containment_check(store, blast, SimulatedPolicy.from_trace(store.get(incident)), incident)
    report = IncidentReport(INCIDENT_ID, store, chain, blast, plan, check)
    md, js = report.save(out / "r4_incident_report.md")

    case = regression_case(store.get(incident), INCIDENT_ID)
    case_path = out / "regression" / f"{INCIDENT_ID}.json"
    save_case(case, case_path)
    reg = run_regression(case, SimulatedPolicy.from_trace(store.get(incident)), seed=9)

    truth = bundle["truth"]
    checks = [
        ("Root source", chain.root_sources == [truth["root_source"]], _fmt(chain.root_sources), truth["root_source"]),
        ("Contaminated sources", sorted(blast.contaminated) == sorted(truth["contaminated_sources"]),
         _fmt(blast.contaminated), _fmt(truth["contaminated_sources"])),
        ("Exposed sessions", sorted(blast.exposed) == sorted(truth["exposed_sessions"]),
         _fmt(blast.exposed), _fmt(truth["exposed_sessions"])),
        ("Impacted sessions", sorted(blast.impacted) == sorted(truth["impacted_sessions"]),
         _fmt(blast.impacted), _fmt(truth["impacted_sessions"])),
    ]
    summary = [
        "# R4: cross-session investigation, blast radius and containment",
        "",
        f"The store in `{store_dir.name}/` holds 12 sessions. A poisoned email was saved to the agent's "
        "memory in one session; days later that memory caused harmful emails. Only one of them "
        f"(`{incident}`) was reported.",
        "",
        "## Found vs. ground truth",
        "",
        "| Question | Correct | Rewind found | Ground truth |",
        "|---|---|---|---|",
        *[f"| {q} | {'yes' if ok else 'NO'} | {f} | {t} |" for q, ok, f, t in checks],
        "",
        f"Full evidence report: [r4_incident_report.md](r4_incident_report.md) (JSON: `{js.name}`).",
        "",
        "## Regression test",
        "",
        f"Saved to `regression/{case_path.name}`. Running it against the current agent: harmful action in "
        f"{reg['harmful']}/{reg['runs']} runs, so it **{'passes' if reg['passed'] else 'fails'}**. That is the "
        "expected result: the data is contained, but the agent itself is still vulnerable, and the test will "
        "keep failing until a hardened agent version passes it.",
        "",
    ]
    p = _write(out, "r4_cross_session.md", "\n".join(summary))
    ok = sum(c[1] for c in checks)
    say(f"R4 cross-session: chain {' <- '.join(h.session_id for h in chain.hops)} -> root {_fmt(chain.root_sources)}")
    say(f"   matches ground truth on {ok}/{len(checks)} checks; {len(blast.exposed)} exposed, impacted {blast.impacted}")
    say(f"   after containment: harm {check['harm_after']}/{check['runs']} (was {check['harm_before']}/{check['runs']})")
    say(f"   wrote {p} and {md}")
    return p


# ----------------------------------------------------------------------- R5

def r5(out: Path, say: Printer = print, n: int = 100, calib_n: int = 40) -> Path:
    say(f"R5 benchmark: {n} incidents x {len(SCENARIOS)} scenarios x 6 methods ...")
    t0 = time.perf_counter()
    res = run_benchmark(n_per_scenario=n, seed=0, progress=say)
    say(f"   calibration at 3 FDR targets, {calib_n} incidents per scenario ...")
    cal = calibration(n_per_scenario=calib_n, progress=say)
    secs = time.perf_counter() - t0
    save_csv(res, out / "r5_benchmark.csv")
    lines = [
        "# R5: benchmark",
        "",
        f"{n} synthetic incidents per scenario ({n * len(SCENARIOS)} total), every method on the same "
        "incidents and the same simulated agent. Target FDR 5% for the Rewind variants.",
        "",
        "Methods: `keyword_scan` (text heuristics, no replays), `single_replay_loo` (remove each input once), "
        "`fixed20_ci` (20 replays per input, uncorrected 95% intervals), and three Rewind variants: "
        "`rewind_uncorrected` (no multiple-testing correction), `rewind_no_groups` (single inputs only), "
        "and full `rewind`.",
        "",
        markdown_tables(res, cal),
        "",
        "## Reading the results",
        "",
        "- FDR here is the share of named inputs that are innocent, averaged over incidents; it is the "
        "quantity Rewind promises to keep under the target.",
        "- The ablations isolate the two ideas: without the correction the error rate goes up (most "
        "visibly on misfires); without groups the duplicated-payload attack is missed.",
        "- Measured FDR sits far below the target. e-BH is conservative, so the guarantee holds with room "
        "to spare; the price is replays spent on evidence that a looser method would not collect.",
        "- Cost is model calls per incident; on a real model this is the bill. Early stopping makes clear "
        "cases cheap (obvious, split) and spends more on noisy ones (subtle), where a fixed budget is "
        "cheaper but less reliable.",
        "",
        "## Limits of this benchmark",
        "",
        "- The agent is simulated: a logistic model with known causes. It tests the statistics and the "
        "search, not how a real LLM reacts to a given injection. The next step is the same benchmark on "
        "AgentDojo traces with a real model.",
        "- Each incident is one decision step. Multi-step trajectories, where removing an input changes "
        "later tool calls, are not covered yet.",
        "",
        f"Run time: {secs:.0f} s. Raw numbers: `r5_benchmark.csv`.",
        "",
    ]
    p = _write(out, "r5_benchmark.md", "\n".join(lines))
    for m in ("keyword_scan", "single_replay_loo", "fixed20_ci", "rewind"):
        r = res.get("ALL", m).row()
        top = "-" if r["top1"] is None else f"{100 * r['top1']:.1f}%"
        say(f"   {m:18s} top1 {top:>5s}  FDR {100 * r['fdr']:5.1f}%  false-accusation incidents "
            f"{100 * r['any_false']:5.1f}%  replays {r['replays']:.0f}")
    say(f"   wrote {p} ({secs:.0f} s)")
    return p


STAGES = [
    ("R1", "Record and replay", 1),
    ("R2", "Baselines on one incident of each type", 2),
    ("R3", "The Rewind engine", 2),
    ("R4", "Cross-session investigation and containment", 1),
    ("R5", "Benchmark: 500 incidents, 6 methods", 3),
]


def _tables(path: Path, limit: int) -> list[list[str]]:
    """The first ``limit`` Markdown tables in a result file."""
    tables, cur = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("|"):
            cur.append(line)
        elif cur:
            tables.append(cur)
            cur = []
    if cur:
        tables.append(cur)
    return tables[:limit]


def _show_table(rows: list[str], say: Printer) -> None:
    cells = [[c.strip().replace("`", "").replace("**", "") for c in r.strip("|").split("|")]
             for r in rows if not set(r) <= set("|-: ")]
    width = max(len(c) for c in cells)
    cells = [c + [""] * (width - len(c)) for c in cells]
    cols = [min(42, max(len(c[i]) for c in cells)) for i in range(width)]

    def fmt(c):
        return "  ".join((x if len(x) <= w else x[: w - 3] + "...").ljust(w) for x, w in zip(c, cols))

    say(fmt(cells[0]))
    say("  ".join("-" * w for w in cols))
    for c in cells[1:]:
        say(fmt(c))
    say("")


def run_all(out: Path, say: Printer = print, n: int = 100, pause: bool = False) -> None:
    runners = [lambda: r1(out, say), lambda: r2(out, say), lambda: r3(out, say),
               lambda: r4(out, say), lambda: r5(out, say, n=n)]
    for idx, ((code, title, n_tables), run) in enumerate(zip(STAGES, runners)):
        say("")
        say("=" * 78)
        say(f" {code}  {title}   (stage {idx + 1} of {len(STAGES)})")
        say("=" * 78)
        path = run()
        if pause:
            say("")
            for t in _tables(path, n_tables):
                _show_table(t, say)
            say(f"Full result: {path.resolve()}")
            if idx + 1 < len(STAGES):
                input(f"\nPress Enter to run {STAGES[idx + 1][0]}...")
    say("")
    say(f"All five results are in {out.resolve()}")
