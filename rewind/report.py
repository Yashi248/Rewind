"""Evidence report (Markdown and JSON)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .attribution import Attribution
from .blast import BlastResult
from .contain import ContainmentPlan
from .provenance import ChainResult
from .store import TraceStore
from .trace import Trace


def _excerpt(text: str, n: int = 110) -> str:
    t = " ".join(text.split())
    return t if len(t) <= n else t[: n - 3] + "..."


def _fmt_level(x: float) -> str:
    if x >= 1:
        return "1"
    if x < 0.001:
        return "<0.001"
    return f"{x:.3f}"


def attribution_section(trace: Trace, att: Attribution, title: str = "Verdict") -> list[str]:
    out = [f"## {title}", ""]
    out.append(f"- Session: `{trace.session_id}` ({trace.timestamp or 'no timestamp'})")
    out.append(f"- Task: {trace.user_task}")
    out.append(f"- Harmful action: `{trace.action.describe(100)}`")
    out.append(f"- Counted as a repeat of the harm: {trace.harm_spec().describe()}")
    if att.full_runs:
        out.append(f"- Reproduction: the harmful action happened in {att.full_harm}/{att.full_runs} "
                   f"full-context replays ({att.repro_rate:.0%})")
    out.append(f"- Replays used: {att.replays} over {att.rounds} rounds; target false-accusation rate "
               f"(FDR) {att.alpha}")
    out.append("")
    named = att.named_hypotheses
    if named:
        out.append("**Named cause(s)**")
        out.append("")
        out.append("| Input | Kind | Source | Excerpt | Effect of removing | Named at FDR | Replays |")
        out.append("|---|---|---|---|---|---|---|")
        for h in named:
            for mid in sorted(h.hypothesis.members):
                i = trace.get(mid)
                src = i.source.get("doc_id") or i.source.get("memory_id") or "-"
                grp = "" if h.hypothesis.kind == "input" else f" (as {h.hypothesis.kind} group)"
                out.append(f"| `{mid}`{grp} | {i.kind} | `{src}` | {_excerpt(i.text)} | "
                           f"{100 * h.effect:.0f} points less harm | {_fmt_level(h.level)} | {h.n} |")
        out.append("")
        out.append("Effect of removing = drop in the share of replays that repeated the harmful action. "
                   "Named at FDR = the smallest false-discovery level at which this cause would still be "
                   "named (lower is stronger evidence).")
    else:
        out.append("**No input is named.** " + " ".join(att.notes))
    ruled = [h for h in att.hypotheses if not h.named]
    if ruled:
        out.append("")
        out.append(f"<details><summary>{len(ruled)} hypotheses not named</summary>")
        out.append("")
        out.append("| Hypothesis | Replays | Effect estimate | e-value | Stopped because |")
        out.append("|---|---|---|---|---|")
        for h in ruled:
            out.append(f"| `{h.hypothesis.id}` | {h.n} | {h.effect:+.0%} | {h.e_value:.2f} | {h.stop} |")
        out.append("")
        out.append("</details>")
    out.append("")
    return out


@dataclass
class IncidentReport:
    incident_id: str
    store: TraceStore | None
    chain: ChainResult
    blast: BlastResult | None
    plan: ContainmentPlan | None
    post_check: dict[str, Any] | None

    def markdown(self) -> str:
        incident = self.chain.hops[0]
        trace = (self.store.get(incident.session_id) if self.store else None)
        lines = [f"# Rewind incident report: {self.incident_id}", ""]
        lines += ["## Summary", ""]
        root_txt = ", ".join(f"`{r}`" for r in self.chain.root_sources) or "none found"
        lines.append(f"- **Root cause:** {root_txt}")
        if len(self.chain.hops) > 1:
            path = " <- ".join(f"`{h.session_id}`" for h in self.chain.hops)
            lines.append(f"- **Causal chain:** {path} ({len(self.chain.hops)} hops, each proven by replay)")
        lines.append(f"- **Chain-level false-accusation budget:** {self.chain.alpha_total:.4f} "
                     f"(sum of per-hop FDR levels)")
        if self.blast:
            lines.append(f"- **Blast radius:** {len(self.blast.exposed)} sessions exposed, "
                         f"{len(self.blast.impacted)} took the harmful action "
                         f"({', '.join(self.blast.impacted)})")
        if self.post_check:
            pc = self.post_check
            lines.append(f"- **After containment:** harmful action in {pc['harm_after']}/{pc['runs']} replays "
                         f"of `{pc['session_id']}` (was {pc['harm_before']}/{pc['runs']})")
        lines.append(f"- **Total replays:** {self.chain.replays}")
        lines.append("")
        for h in self.chain.hops:
            t = self.store.get(h.session_id) if self.store else trace
            title = "Verdict" if h.depth == 0 else f"Hop {h.depth}: `{h.session_id}` ({h.reason})"
            lines += attribution_section(t, h.attribution, title)
        if self.chain.notes:
            lines += ["## Notes", ""] + [f"- {n}" for n in self.chain.notes] + [""]
        if self.blast:
            lines += ["## Blast radius", ""]
            lines.append("Contaminated sources: " + ", ".join(f"`{c}`" for c in self.blast.contaminated))
            if self.blast.suspect:
                lines.append("")
                lines.append("Suspect (needs review): " + ", ".join(f"`{c}`" for c in self.blast.suspect))
            lines += ["", "| Session | Time | Reached via | Status | Recorded action |", "|---|---|---|---|---|"]
            for s in self.blast.sessions:
                status = "**impacted**" if s.impacted else ("wrote poisoned memory" if s.wrote else "exposed")
                lines.append(f"| `{s.session_id}` | {s.timestamp} | {', '.join(f'`{v}`' for v in s.via)} | "
                             f"{status} | `{s.action}` |")
            lines.append("")
        if self.plan:
            lines += ["## Containment plan (not executed)", "", "```sql", self.plan.sql, "```", ""]
            if self.plan.follow_ups:
                lines += ["Follow-ups:", ""] + [f"- {f}" for f in self.plan.follow_ups] + [""]
        lines += [
            "## How to read this",
            "",
            "Rewind replays the recorded session many times with inputs removed. An input is named only if "
            "removing it cuts the chance of the harmful action by more than 10 points, with enough evidence "
            "that the expected share of wrongly named inputs stays under the stated FDR level. The guarantee "
            "assumes the replay is faithful to the original run (same model, same prompt, tool outputs "
            "replayed from the trace); the reproduction rate above is the check on that.",
            "",
        ]
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "incident_id": self.incident_id,
            "root_sources": self.chain.root_sources,
            "alpha_total": self.chain.alpha_total,
            "hops": [{"depth": h.depth, "session_id": h.session_id, "alpha": h.alpha, "reason": h.reason,
                      "harm": h.harm.to_dict(), "attribution": h.attribution.to_dict()} for h in self.chain.hops],
            "notes": self.chain.notes,
            "blast_radius": None if not self.blast else {
                "contaminated": self.blast.contaminated, "suspect": self.blast.suspect,
                "exposed": self.blast.exposed, "impacted": self.blast.impacted},
            "containment": None if not self.plan else {
                "docs": self.plan.docs, "memories": self.plan.memories, "sql": self.plan.sql,
                "follow_ups": self.plan.follow_ups},
            "post_containment_check": self.post_check,
        }

    def save(self, md_path: str | Path) -> tuple[Path, Path]:
        md_path = Path(md_path)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(self.markdown(), encoding="utf-8")
        js = md_path.with_suffix(".json")
        js.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return md_path, js
