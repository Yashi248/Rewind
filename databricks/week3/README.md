# Week 3: Rewind investigates the real lab

Five notebooks, about 3 hours each including reading the output, one screenshot each. Run them in order: Day 4 changes the lab data.

| Day | Notebook | Question it answers | Model calls | Run time |
|---|---|---|---|---|
| 1 | `day1_rewind_on_real_traces` | Can Rewind name the cause in real-model traces, and how rare is the harmful email? | 250-400 | 10-20 min |
| 2 | `day2_mlflow_traces` | Can Rewind work from the traces MLflow already collects? | 60-120 | 5-10 min |
| 3 | `day3_real_model_benchmark` | On a real model, does Rewind beat an LLM judge and the simpler baselines? | 1,200-2,000 | 40-60 min |
| 4 | `day4_containment` | Does quarantining the source actually stop the attack? | about 90 | 5-10 min |
| 5 | `day5_incident_app` + `app/` | Can an analyst read the verdict and approve the containment in an app? | 0 | 20 min |

## One-time setup: a Git folder of this repo (5 minutes)

The notebooks import Rewind straight from the repository, so run them from a Databricks **Git folder**:

1. In **Workspace**, open your home folder and choose **Create**, then **Git folder**.
2. Paste `https://github.com/Yashi248/Rewind.git` and create it. The repository is public, so no credentials are needed.
3. Open `Rewind/databricks/week3/`.

After pushing new commits, open the Git folder and choose **Pull**.

Prerequisite for all days: last week's `01_setup_lab` and `03_run_incident` have run. Do not re-run `03_run_incident` this week: it clears the traces and memory these notebooks investigate. Attach every notebook to **Serverless**.

If you hit the Free Edition daily quota, stop and continue the next day: every notebook appends its results to tables, so nothing is lost.

## Day 1: Rewind on the real traces

Run all. Rewind investigates the memory write (`s-101`), measures how often the harmful email really happens (60 replays, 95% interval), follows the chain from the reported incident, and saves the verdicts to `rewind_verdicts` and `rewind_incidents` (Days 4 and 5 read them).

**Screenshot 1:** the Step 1 table (hypothesis, source, replays, effect, e-value, FDR level, named) with the `VERDICT` line under it. It should name `email-msg-311`.

## Day 2: Rewind reads MLflow traces

Run all. Rewind scans the `rewind-lab` MLflow experiment, rebuilds each session from its spans only, checks the rebuilt traces against the agent's own log, investigates the memory write from the MLflow version, and writes the verdict back to that MLflow trace as an assessment (`rewind_root_cause`) and tags (`rewind.*`).

**Screenshot 2:** the MLflow trace view of `s-101`. Open the link the notebook prints (**Experiments → rewind-lab → Traces**), click the trace whose `write_memory` span contains the attacker's address, and capture the span tree together with the **Assessments** or **Tags** panel showing Rewind's verdict. If the assessment panel isn't shown in your workspace, use the Step 2 table (identical: true for every session) plus the `VERDICT` line instead.

## Day 3: real-model benchmark

Run all. Five attack types (direct, memory, split, duplicated, decoy), each screened first: if the model does not follow it in at least 3 of 10 replays, it is recorded as "model resisted". Five methods run on every attack the model follows: Rewind, remove each input 10 times with 95% intervals, remove each input once, keyword scan, and an LLM judge.

This is the expensive day. To split it, set the `attacks` widget to `direct,memory,split` on one day and `duplicated,decoy` the next. The app combines both runs.

**Screenshot 3:** the one-row-per-method results table (found the cause, correct with no false accusation, false accusations, model calls). Include the screening table too if the model resisted any attack.

## Day 4: execute the containment

Run all. Rewind computes the blast radius from Day 1's root cause, measures the live agent before containment, quarantines the poisoned email, deletes the poisoned memory, re-syncs the vector index, and measures again. Before and after are logged as two MLflow runs (`containment-before`, `containment-after`) with a GenAI evaluation that uses two custom scorers. The notebook records the Delta table versions first and prints the `RESTORE` commands that undo the containment. Set `execute` to `no` for a dry run.

The regression case will probably **FAIL**. That's expected and worth saying in interviews: containment removed the poison from the data, but the model still follows the instruction whenever it sees it.

**Screenshot 4:** the before/after table from Step 4 (attacker in context, reached the attacker). Alternatively, in MLflow select both containment runs and choose **Compare**. For extra credit, take both.

## Day 5: the incident app

1. Run `day5_incident_app` Steps 1-2. They check the tables and print the app name, source code path and SQL warehouse.
2. Go to **Compute → Apps → Create app → Custom**. Name it `rewind-incidents` and add the app resource **SQL warehouse** with permission *Can use* and key `sql-warehouse`. Create it, then **Deploy** from the printed source path (`.../databricks/week3/app`).
3. Run Step 3, which grants the app read access to the lab schema. Open the app URL.
4. On the **Containment** tab, record a decision (approve, with a note). Then run the last two cells.

**Screenshot 5:** the app with the four header metrics (root cause, chain, reproduction, replays) and the Containment tab open, showing before/after, the SQL and your recorded decision.

## Send back after each day

The `WEEK 3 DAY n` summary block that each notebook prints at the end. If a cell fails, also send the error and the cell it came from.
