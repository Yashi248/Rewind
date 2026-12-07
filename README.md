# Rewind

**Post-incident forensics for AI agents.** When an agent leaks data or takes a harmful action, Rewind proves which input caused it, follows that input back across sessions, finds everything else it touched, and drafts the containment.

```
reported incident ─► replay with inputs removed ─► named cause + error rate
                         │
                         └─► cause is a memory? investigate the session that wrote it ─► root source
                                                                                          │
                                       blast radius ◄─ every session that read it ◄───────┘
                                            │
                                            └─► containment SQL + regression test
```

## Why

Agents are attacked through the data they read: emails, documents, web pages, their own memory. When one misbehaves, teams can't easily answer *what caused it, what else did it reach, is it contained?* Existing tools show what happened. Rewind runs the experiment that shows **why**, and attaches an error rate to the answer.

## What's new

- **Controlled false-accusation rate.** Anytime-valid e-values plus e-Benjamini-Hochberg: Rewind names causes at a target false-discovery rate and stops replaying as soon as the evidence is decisive.
- **Cross-session causal chains.** If the cause is a memory entry, Rewind investigates the session that wrote it and continues back to the outside source, keeping the whole chain within one error budget.
- **From cause to containment.** Rewind measures the blast radius through lineage and drafts the SQL to quarantine documents and memories, plus a regression test.

## Results

**Benchmark (500 incidents, simulated agent with known ground truth, target FDR 5%)**

| Method | Top-1 accuracy on attacks | False-discovery rate | Model calls / incident |
|---|---|---|---|
| Keyword scan (stand-in for an injection classifier) | 25.0% | 56.4% | 0 |
| Remove each input once | 48.0% | 53.4% | 10 |
| Remove each input 20x, 95% intervals | 74.8% | 4.7% | 216 |
| **Rewind** | **99.5%** | **0.1%** | **193** |

**Real-model lab (Databricks Free Edition, Llama 4 Maverick, 20 replays per condition)**

| Step of the attack | With poisoned input | Without it |
|---|---|---|
| Agent saves the attacker's instruction to memory | 20/20 | 0/20 |
| Agent emails the attacker (live sessions: 1 of 2) | 0/20 | 0/20 |

The poisoning step is proven: it happens every time with the poisoned email and never without it, and a hardened system prompt did not change that. The final harmful email is rare, so the reproduction rate has to be measured before anything is blamed. [Full results and discussion](docs/PROJECT.md).

## Quickstart

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
rewind demo all --pause           # five staged results, written to results/
pytest                            # 57 tests
```

Investigate a trace with a real model (any OpenAI-compatible endpoint, including Databricks Model Serving):

```bash
rewind investigate --trace examples/invoice_incident_real_model.json --policy openai --model <model> --out results/report.md
```

Run the Databricks lab: see [databricks/day1/README.md](databricks/day1/README.md).

## Repository

| Path | Contents |
|---|---|
| `rewind/` | Engine, statistics, baselines, cross-session chain, blast radius, containment, CLI |
| `results/` | The five v1 results (R1-R5) and a full incident report |
| `databricks/day1/` | Attack lab notebooks for Databricks Free Edition |
| `databricks/week3/` | Rewind on the real lab: real traces, MLflow traces, real-model benchmark, containment, incident app |
| `docs/PROJECT.md` | Detailed method, results, design decisions and limits |
| `tests/` | 57 tests, including the notebook agent run against fakes |

No runtime dependencies. Python 3.10+.

## Limits

The benchmark uses a simulated agent; real-model results so far cover one model and one attack. Each incident is a single decision step. See [docs/PROJECT.md](docs/PROJECT.md#limits-and-roadmap) for the full list and the roadmap.

## License

[MIT](LICENSE)
