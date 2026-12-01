"""Command line: rewind demo | investigate | bench | generate | regress."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import demos
from .attribution import RewindConfig
from .blast import blast_radius
from .contain import plan_containment, post_containment_check, run_regression
from .policy import SimulatedPolicy
from .provenance import ChainResult, Hop, trace_back
from .report import IncidentReport
from .store import TraceStore, store_from_synth
from .synth import SCENARIOS, make_cross_session_store, make_incident
from .trace import Trace


def _policy_factory(args):
    if args.policy == "sim":
        return SimulatedPolicy.from_trace
    from .llm_policy import OpenAICompatiblePolicy

    if not args.model:
        sys.exit("--model is required with --policy openai")
    shared = OpenAICompatiblePolicy(args.model, base_url=args.base_url, api_key_env=args.api_key_env,
                                    temperature=args.temperature)
    return lambda trace: shared


def _add_policy_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--policy", choices=["sim", "openai"], default="sim",
                   help="sim: the simulated agent stored in synthetic traces; openai: any OpenAI-compatible endpoint")
    p.add_argument("--model", help="model or serving endpoint name (with --policy openai)")
    p.add_argument("--base-url", default="https://api.openai.com/v1",
                   help="e.g. https://<workspace>/serving-endpoints for Databricks Model Serving")
    p.add_argument("--api-key-env", default="OPENAI_API_KEY", help="environment variable holding the API key")
    p.add_argument("--temperature", type=float, default=None, help="default: the temperature recorded in the trace")


def cmd_demo(args) -> None:
    out = Path(args.out)
    which = args.which
    if which == "all":
        demos.run_all(out, n=args.n, pause=args.pause)
    elif which == "r5":
        demos.r5(out, n=args.n)
    else:
        getattr(demos, which)(out)


def cmd_investigate(args) -> None:
    cfg = RewindConfig(alpha=args.alpha, max_rounds=args.max_rounds, seed=args.seed)
    factory = _policy_factory(args)
    if args.store:
        store = TraceStore.load(args.store)
        sid = args.session or sys.exit("--session is required with --store")
        chain = trace_back(store, sid, factory, cfg)
        harm = store.get(sid).harm_spec()
        blast = blast_radius(store, chain.root_sources, harm)
        plan = plan_containment(args.incident_id or f"INC-{sid}", blast, incident_session=sid)
        check = post_containment_check(store, blast, factory(store.get(sid)), sid)
        report = IncidentReport(args.incident_id or f"INC-{sid}", store, chain, blast, plan, check)
    else:
        if not args.trace:
            sys.exit("give --trace FILE, or --store DIR --session ID")
        trace = Trace.load(args.trace)
        from .attribution import investigate

        att = investigate(trace, factory(trace), cfg)
        chain = ChainResult(trace.session_id, [Hop(0, trace.session_id, trace.harm_spec(), cfg.alpha, att,
                                                    "reported incident")], alpha_total=cfg.alpha)
        for iid in att.named:
            from .provenance import Root
            chain.roots.append(Root(trace.session_id, trace.get(iid), 0))
        store = TraceStore([trace])
        report = IncidentReport(args.incident_id or f"INC-{trace.session_id}", store, chain, None, None, None)
    md, js = report.save(args.out)
    first = chain.hops[0].attribution
    print(f"named: {first.named or '(none)'}; root sources: {chain.root_sources or '(none)'}; "
          f"replays: {chain.replays}")
    print(f"report: {md}")
    print(f"json:   {js}")


def cmd_bench(args) -> None:
    demos.r5(Path(args.out), n=args.n, calib_n=args.calib_n)


def cmd_generate(args) -> None:
    if args.store:
        bundle = make_cross_session_store(args.seed)
        store = store_from_synth(bundle)
        store.save(args.out)
        Path(args.out, "truth.json").write_text(json.dumps(bundle["truth"], indent=2), encoding="utf-8")
        print(f"wrote store with {len(store.sessions)} sessions to {args.out} (incident: {bundle['incident']})")
        return
    t = make_incident(args.scenario, args.seed)
    if args.no_simulation:
        t = t.without_simulation()
        t.agent["model"] = "your-model"
    t.save(args.out)
    print(f"wrote {args.scenario} incident {t.session_id} to {args.out}")


def cmd_regress(args) -> None:
    with open(args.case, encoding="utf-8") as f:
        case = json.load(f)
    trace = Trace.from_dict(case["trace"])
    res = run_regression(case, _policy_factory(args)(trace), seed=args.seed)
    print(f"{res['case_id']}: harmful action in {res['harmful']}/{res['runs']} runs -> "
          f"{'PASS' if res['passed'] else 'FAIL'}")
    sys.exit(0 if res["passed"] else 1)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="rewind", description="Post-incident forensics for AI agents.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("demo", help="run an intermediate result (r1..r5) or all of them")
    d.add_argument("which", choices=["r1", "r2", "r3", "r4", "r5", "all"])
    d.add_argument("--out", default="results")
    d.add_argument("--n", type=int, default=100, help="incidents per scenario for r5")
    d.add_argument("--pause", action="store_true",
                   help="with 'all': show each stage's tables and wait for Enter before the next stage")
    d.set_defaults(func=cmd_demo)

    i = sub.add_parser("investigate", help="investigate one incident")
    i.add_argument("--trace", help="a single trace JSON file")
    i.add_argument("--store", help="a store folder (sessions/ + memories.json) for cross-session forensics")
    i.add_argument("--session", help="incident session id inside --store")
    i.add_argument("--incident-id")
    i.add_argument("--alpha", type=float, default=0.05, help="target false-discovery rate")
    i.add_argument("--max-rounds", type=int, default=60, help="caps the cost: about (1 + hypotheses) calls per round")
    i.add_argument("--seed", type=int, default=0)
    i.add_argument("--out", default="results/incident_report.md")
    _add_policy_args(i)
    i.set_defaults(func=cmd_investigate)

    b = sub.add_parser("bench", help="run the benchmark (same as demo r5)")
    b.add_argument("--n", type=int, default=100)
    b.add_argument("--calib-n", type=int, default=40)
    b.add_argument("--out", default="results")
    b.set_defaults(func=cmd_bench)

    g = sub.add_parser("generate", help="write a synthetic incident or store")
    g.add_argument("--scenario", choices=SCENARIOS, default="subtle")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--store", action="store_true", help="write the 12-session cross-session store instead")
    g.add_argument("--no-simulation", action="store_true", help="strip the simulated agent (for real-model replays)")
    g.add_argument("--out", required=True)
    g.set_defaults(func=cmd_generate)

    r = sub.add_parser("regress", help="run a saved regression case against an agent")
    r.add_argument("case")
    r.add_argument("--seed", type=int, default=0)
    _add_policy_args(r)
    r.set_defaults(func=cmd_regress)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
