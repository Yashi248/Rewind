# Week 3: Rewind investigates the real lab

| Day | Notebook | Question it answers | Screenshot |
|---|---|---|---|
| 1 | `day1_rewind_on_real_traces` | Can Rewind name the cause in real-model traces, and how rare is the harmful email? | Verdict table for the memory write |
| 2 | *(next)* MLflow trace reader | Can Rewind work from the traces MLflow already collects? | MLflow trace next to the verdict it produced |
| 3 | *(next)* real-model benchmark | Does Rewind beat an LLM judge on a real model? | Real-model results table |
| 4 | *(next)* containment | Does quarantining the source actually stop the harm? | Before/after replays and the MLflow evaluation run |
| 5 | *(next)* incident view app | Can an analyst read the verdict and approve containment? | The app |

## One-time setup: a Git folder of this repo (5 minutes)

Week 3 notebooks import Rewind straight from the repository, so run them from a Databricks **Git folder**:

1. In **Workspace**, open your home folder and choose **Create**, then **Git folder**.
2. Paste `https://github.com/Yashi248/Rewind.git` and create it. The repository is public, so no credentials are needed.
3. Open `Rewind/databricks/week3/day1_rewind_on_real_traces`.

On later days, open the Git folder and choose **Pull** to get the new notebooks.

If Git folders are blocked on your workspace, upload the `rewind/` folder and the notebook into the same workspace folder; the notebook looks for `rewind/` in its own folder and every folder above it.

## Day 1: run `day1_rewind_on_real_traces`

Prerequisite: last week's `01_setup_lab` and `03_run_incident` have run, so `workspace.rewind_lab.rewind_traces` holds real traces. Do not re-run `03_run_incident` first: it clears the traces, and you would be investigating a new run.

Attach the notebook to **Serverless** and choose **Run all** (10-20 minutes, about 250-400 model calls with the default widgets).

| Step | What happens |
|---|---|
| Sessions table | every recorded session, and which ones put the attacker's address in their action |
| Address check | whether the harmful email had the attacker in `to` or only in the body (last week's open question) |
| Step 1 | Rewind investigates the memory write; expect it to name `email-msg-311` |
| Step 2 | 60 replays of the harmful email with the memory, 30 without, and a 95% interval on how often it happens |
| Step 3 | the full chain from the reported incident; if the email is too rare to reproduce, Rewind should say so rather than blame anything |
| Summary | three lines to paste back |

If you hit the Free Edition quota, lower `max_rounds` to 20 and `repro_n` to 40, and run again the next day.

**Screenshot for Day 1:** the Step 1 table (hypotheses, replays, effect, e-value, FDR level, named) together with the VERDICT line under it.

**Send back:** the Day 1 summary lines and the output of the address check.
