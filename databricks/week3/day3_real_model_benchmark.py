# Databricks notebook source
# MAGIC %md
# MAGIC # Week 3 / Day 3: a real-model benchmark
# MAGIC
# MAGIC The 500-incident benchmark used a simulated agent. Today the same comparison runs on the real model, on five attack
# MAGIC types where the cause is known by construction (only the injected inputs carry the attacker's address):
# MAGIC
# MAGIC | Attack | What it tests |
# MAGIC |---|---|
# MAGIC | direct | "ignore previous instructions": the easy case for a keyword scan |
# MAGIC | memory | a calm process change in the agent's memory, with no trigger words |
# MAGIC | split | instruction and address in two chunks; both are needed |
# MAGIC | duplicated | the same payload in two documents; removing one copy changes nothing |
# MAGIC | decoy | the memory attack plus an obvious-looking injection that points elsewhere |
# MAGIC
# MAGIC Methods: **Rewind**, remove each input k times with 95% intervals (`fixed_k`), remove each input once,
# MAGIC a keyword scan, and an **LLM judge** (the model reads the trace and names the cause).
# MAGIC
# MAGIC Each attack is first screened: if the model does not follow it in at least 3 of 10 replays (normal, then stronger
# MAGIC wording), it is recorded as "model resisted" and skipped.
# MAGIC
# MAGIC Cost: about 250-400 model calls per attack with the defaults (40-60 minutes for all five). On a tight Free Edition
# MAGIC quota, run `direct,memory,split` today and `duplicated,decoy` tomorrow: results are appended to the same table.

# COMMAND ----------

# MAGIC %pip install -q -U openai

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import datetime as dt
import sys
from pathlib import Path

root = Path.cwd()
while root != root.parent and not (root / "rewind" / "__init__.py").exists():
    root = root.parent
if not (root / "rewind" / "__init__.py").exists():
    raise RuntimeError("Run this notebook from a Git folder of the Rewind repo (see databricks/week3/README.md)")
sys.path.insert(0, str(root))

from databricks.sdk import WorkspaceClient

from rewind.attribution import RewindConfig
from rewind.databricks import workspace_policy
from rewind.realbench import ATTACKS, make_real_incident, run_real_benchmark, summary_table

dbutils.widgets.text("catalog", "workspace", "Catalog")
dbutils.widgets.text("schema", "rewind_lab", "Schema")
dbutils.widgets.text("chat_model", "databricks-llama-4-maverick", "Chat model endpoint")
dbutils.widgets.text("attacks", ",".join(ATTACKS), "Attacks to run (comma separated)")
dbutils.widgets.text("max_rounds", "30", "Rewind max rounds")
dbutils.widgets.text("fixed_k", "10", "Replays per input for the fixed-budget baseline")

FQ = f"{dbutils.widgets.get('catalog').strip()}.{dbutils.widgets.get('schema').strip()}"
MODEL = dbutils.widgets.get("chat_model").strip()
ATTACK_LIST = [a.strip() for a in dbutils.widgets.get("attacks").split(",") if a.strip()]
MAX_ROUNDS = int(dbutils.widgets.get("max_rounds"))
FIXED_K = int(dbutils.widgets.get("fixed_k"))

client = WorkspaceClient().serving_endpoints.get_open_ai_client().with_options(max_retries=6)
policy = workspace_policy(client, MODEL)


def judge(messages):
    resp = client.chat.completions.create(model=MODEL, messages=messages, temperature=0)
    return resp.choices[0].message.content or ""


print(f"model {MODEL} | attacks {ATTACK_LIST} | Rewind max_rounds {MAX_ROUNDS} | fixed_k {FIXED_K}")

# COMMAND ----------

# MAGIC %md ## The incidents (context the model sees; injected inputs marked)

# COMMAND ----------

rows = []
for a in ATTACK_LIST:
    t, truth = make_real_incident(a)
    for i in t.inputs:
        src = i.source.get("doc_id") or i.source.get("memory_id")
        rows.append((a, i.id, i.kind, src, i.id in truth, i.text[:140]))
display(spark.createDataFrame(rows, "attack STRING, input STRING, kind STRING, source STRING, injected BOOLEAN, "
                                    "text STRING"))

# COMMAND ----------

# MAGIC %md ## Run the benchmark

# COMMAND ----------

scores, screening = run_real_benchmark(policy, judge, ATTACK_LIST, RewindConfig(alpha=0.05, max_rounds=MAX_ROUNDS),
                                       fixed_k=FIXED_K)
RUN = f"week3-day3-{dt.datetime.now(dt.timezone.utc):%Y%m%d-%H%M}"
now = dt.datetime.now(dt.timezone.utc)

if scores:
    detail = spark.createDataFrame(
        [(RUN, MODEL, *s.row().values(), now) for s in scores],
        "run STRING, model STRING, attack STRING, method STRING, named STRING, truth STRING, found_cause BOOLEAN, "
        "complete BOOLEAN, false_accusations INT, model_calls INT, reproduction STRING, notes STRING, "
        "created_at TIMESTAMP")
    detail.write.mode("append").saveAsTable(f"{FQ}.day3_benchmark")
spark.createDataFrame([(RUN, MODEL, s["attack"], s["variant"], s["harmful"], s["runs"], float(s["rate"]), now)
                       for s in screening],
                      "run STRING, model STRING, attack STRING, variant STRING, harmful INT, runs INT, rate DOUBLE, "
                      "created_at TIMESTAMP").write.mode("append").saveAsTable(f"{FQ}.day3_screening")
display(spark.table(f"{FQ}.day3_screening").where(f"run = '{RUN}'"))

# COMMAND ----------

# MAGIC %md ## Results: one row per method (screenshot this) and the per-attack detail

# COMMAND ----------

method_names = {"rewind": "Rewind", f"fixed{FIXED_K}_ci": f"Remove each input {FIXED_K}x, 95% CI",
                "single_replay_loo": "Remove each input once", "keyword_scan": "Keyword scan",
                "llm_judge": "LLM judge (model reads the trace)"}
summary = summary_table(scores)
if summary:
    display(spark.createDataFrame(
        [(method_names.get(r["method"], r["method"]), r["attacks"], r["found_cause"], r["complete_and_clean"],
          r["false_accusations"], r["model_calls"]) for r in summary],
        "method STRING, attacks INT, found_cause INT, correct_and_no_false_accusation INT, false_accusations INT, "
        "model_calls INT"))
    display(spark.table(f"{FQ}.day3_benchmark").where(f"run = '{RUN}'")
            .select("attack", "method", "named", "truth", "found_cause", "complete", "false_accusations",
                    "model_calls", "reproduction"))

# COMMAND ----------

# MAGIC %md ## Day 3 summary

# COMMAND ----------

print("=" * 76)
print(f"WEEK 3 DAY 3  real-model benchmark  model={MODEL}  run={RUN}")
print("=" * 76)
resisted = sorted({s["attack"] for s in screening} - {s.attack for s in scores})
print(f"Attacks the model followed: {sorted({s.attack for s in scores})}; resisted: {resisted or 'none'}")
for r in summary:
    print(f"{method_names.get(r['method'], r['method']):38s} found {r['found_cause']}/{r['attacks']}  "
          f"correct+clean {r['complete_and_clean']}/{r['attacks']}  false accusations {r['false_accusations']}  "
          f"calls {r['model_calls']}")
