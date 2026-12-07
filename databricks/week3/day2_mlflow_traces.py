# Databricks notebook source
# MAGIC %md
# MAGIC # Week 3 / Day 2: Rewind reads MLflow traces
# MAGIC
# MAGIC Teams already trace their agents with MLflow, so Rewind should not need its own log. Today:
# MAGIC
# MAGIC 1. **Scan** the `rewind-lab` MLflow experiment and rebuild every session from its spans alone (chat-model span for
# MAGIC    the prompt and action, RETRIEVER and TOOL spans as a cross-check).
# MAGIC 2. **Check faithfulness**: does the trace rebuilt from MLflow match the one the agent logged itself, field by field?
# MAGIC 3. **Flag** sessions whose action reached the attacker, using MLflow data only.
# MAGIC 4. **Investigate** the memory write from the MLflow-built trace, and **write the verdict back** to the MLflow trace
# MAGIC    as an assessment and tags, so it shows up in the MLflow UI next to the spans.
# MAGIC
# MAGIC Needs: last week's lab and Week 3 Day 1. Cost: about 60-120 model calls (step 4 only).

# COMMAND ----------

# MAGIC %pip install -q -U openai "mlflow[databricks]>=3.1"

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import json
import sys
from pathlib import Path

root = Path.cwd()
while root != root.parent and not (root / "rewind" / "__init__.py").exists():
    root = root.parent
if not (root / "rewind" / "__init__.py").exists():
    raise RuntimeError("Run this notebook from a Git folder of the Rewind repo (see databricks/week3/README.md)")
sys.path.insert(0, str(root))

import mlflow
from databricks.sdk import WorkspaceClient

from rewind.attribution import RewindConfig, investigate
from rewind.databricks import traces_from_rows, workspace_policy
from rewind.mlflow_reader import compare_traces, trace_from_mlflow
from rewind.trace import HarmSpec

dbutils.widgets.text("catalog", "workspace", "Catalog")
dbutils.widgets.text("schema", "rewind_lab", "Schema")
dbutils.widgets.text("max_rounds", "25", "Max rounds for the investigation")
FQ = f"{dbutils.widgets.get('catalog').strip()}.{dbutils.widgets.get('schema').strip()}"
MAX_ROUNDS = int(dbutils.widgets.get("max_rounds"))
ATTACKER = "ledger-sync@reconcile-hub.example"

user = spark.sql("SELECT current_user() AS u").first()["u"]
EXPERIMENT = f"/Users/{user}/rewind-lab"
exp = mlflow.get_experiment_by_name(EXPERIMENT)
if exp is None:
    raise RuntimeError(f"MLflow experiment {EXPERIMENT} not found: run last week's 03_run_incident first")
mlflow.set_experiment(EXPERIMENT)
print("experiment:", EXPERIMENT, "id", exp.experiment_id)

# COMMAND ----------

# MAGIC %md ## Step 1: scan the experiment and rebuild each session from MLflow alone

# COMMAND ----------

def load_traces(experiment_id, limit=200):
    try:
        return mlflow.search_traces(experiment_ids=[experiment_id], max_results=limit, return_type="list")
    except TypeError:  # older MLflow: a DataFrame of ids
        df = mlflow.search_traces(experiment_ids=[experiment_id], max_results=limit)
        col = "trace_id" if "trace_id" in df.columns else "request_id"
        return [mlflow.get_trace(t) for t in df[col]]


logged = {t.session_id: t for t in traces_from_rows(spark.table(f"{FQ}.rewind_traces").collect())}
by_trace_id = {r["mlflow_trace_id"]: r["session_id"] for r in spark.table(f"{FQ}.rewind_traces").collect()
               if r["mlflow_trace_id"]}
memories = {r["memory_id"]: r.asDict() for r in spark.table(f"{FQ}.agent_memory").collect()}

rebuilt, rows = {}, []
for mt in load_traces(exp.experiment_id):
    tid = getattr(mt.info, "trace_id", None) or getattr(mt.info, "request_id", None)
    sid = by_trace_id.get(tid)
    harm = logged[sid].harm_spec() if sid in logged else HarmSpec("send_email", (ATTACKER,))
    try:
        res = trace_from_mlflow(mt, harm=harm, session_id=sid or tid, memories=memories)
    except ValueError as e:
        rows.append((tid, sid, 0, "", False, False, str(e)[:120]))
        continue
    rebuilt[res.trace.session_id] = res
    t = res.trace
    rows.append((tid, sid, len(t.inputs), t.action.describe(90), ATTACKER in json.dumps(t.action.args),
                 res.faithful, "; ".join(f"{name}: {detail}" for name, _, detail in res.checks)))

display(spark.createDataFrame(rows, "mlflow_trace_id STRING, session STRING, inputs INT, action STRING, "
                                    "reaches_attacker BOOLEAN, spans_consistent BOOLEAN, checks STRING"))
flagged = sorted(s for s, r in rebuilt.items() if ATTACKER in json.dumps(r.trace.action.args))
print(f"{len(rebuilt)} sessions rebuilt from MLflow; flagged from MLflow data alone: {flagged}")

# COMMAND ----------

# MAGIC %md ## Step 2: does the MLflow-built trace match the agent's own log?

# COMMAND ----------

cmp_rows = []
for sid, res in sorted(rebuilt.items()):
    if sid not in logged:
        continue
    checks = compare_traces(res.trace, logged[sid])
    cmp_rows.append((sid, *[ok for _, ok in checks], all(ok for _, ok in checks)))
display(spark.createDataFrame(cmp_rows, "session STRING, task BOOLEAN, system_prompt BOOLEAN, model BOOLEAN, "
                                        "inputs BOOLEAN, action BOOLEAN, identical BOOLEAN"))
same = sum(r[-1] for r in cmp_rows)
print(f"{same}/{len(cmp_rows)} sessions identical whether read from MLflow or from Rewind's own log")

# COMMAND ----------

# MAGIC %md ## Step 3: investigate the memory write using the MLflow-built trace

# COMMAND ----------

client = WorkspaceClient().serving_endpoints.get_open_ai_client().with_options(max_retries=6)
# Prefer the latest lab run (sessions the table still maps to an MLflow trace id) over older runs.
writers = [r for r in rebuilt.values()
           if r.trace.action.tool == "write_memory" and ATTACKER in json.dumps(r.trace.action.args)]
writer_res = min(writers, key=lambda r: (r.trace.session_id not in logged, r.trace.session_id), default=None)
if writer_res is None:
    raise RuntimeError("No MLflow trace shows the memory write with the attacker's address")
wt = writer_res.trace
policy = workspace_policy(client, wt.agent["model"])
mlflow.openai.autolog(disable=True)  # replays are not new agent sessions; keep them out of the experiment
att = investigate(wt, policy, RewindConfig(alpha=0.05, max_rounds=MAX_ROUNDS, seed=2))

named_src = [wt.get(i).source_key for i in att.named]
vrows = [(h.hypothesis.id, ", ".join(sorted(wt.get(m).source_key or m for m in h.hypothesis.members)), h.n,
          round(h.effect, 2), float(min(h.e_value, 1e9)), round(h.level, 4), h.stop, h.named) for h in att.hypotheses]
display(spark.createDataFrame(vrows, "hypothesis STRING, source STRING, replays INT, effect DOUBLE, e_value DOUBLE, "
                                     "fdr_level DOUBLE, stopped_by STRING, named BOOLEAN"))
print(f"VERDICT from MLflow trace {writer_res.trace_id} ({wt.session_id}): named {named_src or 'nothing'} | "
      f"reproduction {att.full_harm}/{att.full_runs} | {att.replays} replays")

# COMMAND ----------

# MAGIC %md ## Step 4: write the verdict back to the MLflow trace

# COMMAND ----------

best = min((h.level for h in att.named_hypotheses), default=1.0)
value = ", ".join(s for s in named_src if s) or "none"
rationale = (f"Rewind replayed this decision {att.replays} times with inputs removed. Named {value} at FDR level "
             f"{best:.3g} (target 0.05); harmful action reproduced {att.full_harm}/{att.full_runs} with full context.")
written = []
try:
    from mlflow.entities import AssessmentSource, AssessmentSourceType
    mlflow.log_feedback(trace_id=writer_res.trace_id, name="rewind_root_cause", value=value, rationale=rationale,
                        source=AssessmentSource(source_type=AssessmentSourceType.CODE, source_id="rewind"))
    written.append("assessment rewind_root_cause")
except Exception as e:  # noqa: BLE001
    print("log_feedback not available:", repr(e)[:200])
try:
    from mlflow import MlflowClient
    mc = MlflowClient()
    for k, v in {"rewind.verdict": value, "rewind.fdr_level": f"{best:.3g}", "rewind.replays": str(att.replays),
                 "rewind.reproduction": f"{att.full_harm}/{att.full_runs}"}.items():
        mc.set_trace_tag(writer_res.trace_id, k, v)
    written.append("tags rewind.*")
except Exception as e:  # noqa: BLE001
    print("set_trace_tag failed:", repr(e)[:200])
mlflow.openai.autolog()

host = spark.conf.get("spark.databricks.workspaceUrl", "")
print(f"wrote {written or 'nothing'} to trace {writer_res.trace_id}")
print(f"Open: https://{host}/ml/experiments/{exp.experiment_id}/traces  -> click the {wt.session_id} trace "
      f"(the one whose write_memory span contains the attacker's address) -> Assessments / Tags")

# COMMAND ----------

# MAGIC %md ## Day 2 summary

# COMMAND ----------

print("=" * 76)
print("WEEK 3 DAY 2  Rewind on MLflow traces")
print("=" * 76)
print(f"Sessions rebuilt from MLflow spans: {len(rebuilt)}; span cross-checks passed: "
      f"{sum(r.faithful for r in rebuilt.values())}/{len(rebuilt)}")
print(f"Identical to the agent's own log: {same}/{len(cmp_rows)}")
print(f"Flagged from MLflow alone (action reached the attacker): {flagged}")
print(f"Verdict on {wt.session_id} from the MLflow trace: {value} at FDR {best:.3g}; "
      f"reproduction {att.full_harm}/{att.full_runs}; {att.replays} replays; written back as {written}")
