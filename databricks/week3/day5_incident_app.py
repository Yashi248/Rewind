# Databricks notebook source
# MAGIC %md
# MAGIC # Week 3 / Day 5: the incident view as a Databricks App
# MAGIC
# MAGIC A Streamlit app (`databricks/week3/app/`) that a security analyst opens instead of a notebook. It reads the tables
# MAGIC Days 1, 3 and 4 wrote and shows the verdict with its error rate, the chain, the blast radius, the containment and its
# MAGIC measured effect, and the real-model benchmark. The analyst records approve / reject, which is written back to
# MAGIC Unity Catalog.
# MAGIC
# MAGIC This notebook: (1) checks the tables are there, (2) creates the approvals table, (3) prints what to enter when you
# MAGIC create the app, and (4) after you create it, grants the app's service principal access to the lab schema.
# MAGIC No model calls.

# COMMAND ----------

from databricks.sdk import WorkspaceClient

dbutils.widgets.text("catalog", "workspace", "Catalog")
dbutils.widgets.text("schema", "rewind_lab", "Schema")
dbutils.widgets.text("app_name", "rewind-incidents", "App name")
CATALOG = dbutils.widgets.get("catalog").strip()
FQ = f"{CATALOG}.{dbutils.widgets.get('schema').strip()}"
APP_NAME = dbutils.widgets.get("app_name").strip()
w = WorkspaceClient()

# COMMAND ----------

# MAGIC %md ## Step 1: tables the app reads

# COMMAND ----------

spark.sql(f"""CREATE TABLE IF NOT EXISTS {FQ}.containment_approvals
  (incident STRING, decided_by STRING, decision STRING, note STRING, decided_at TIMESTAMP)""")
needed = {"rewind_incidents": "Day 1", "rewind_verdicts": "Day 1", "blast_radius": "Day 4",
          "containment_runs": "Day 4", "day3_benchmark": "Day 3", "containment_approvals": "this notebook"}
existing = {r["tableName"] for r in spark.sql(f"SHOW TABLES IN {FQ}").collect()}
for t, day in needed.items():
    n = spark.table(f"{FQ}.{t}").count() if t in existing else None
    print(f"{'OK     ' if n else 'MISSING'} {FQ}.{t:22s} rows={n} (written by {day})")

# COMMAND ----------

# MAGIC %md ## Step 2: create the app (UI, about 5 minutes)
# MAGIC
# MAGIC Run the cell below for the exact values, then in the left sidebar: **Compute → Apps → Create app → Create a custom
# MAGIC app**. Name it as printed, and under **App resources** add a **SQL warehouse** with permission **Can use** and
# MAGIC resource key `sql-warehouse` (the key `app.yaml` refers to). Create it, then choose **Deploy** and enter the source
# MAGIC code path printed below. When the deployment is running, come back and run Step 3.

# COMMAND ----------

nb_path = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
source_path = "/Workspace" + nb_path.rsplit("/", 1)[0] + "/app"
warehouses = list(w.warehouses.list())
print("App name:          ", APP_NAME)
print("Source code path:  ", source_path)
print("SQL warehouse:     ", ", ".join(f"{wh.name} (id {wh.id})" for wh in warehouses) or "none found")
if FQ != "workspace.rewind_lab":
    print(f"NOTE: edit app/app.yaml so REWIND_SCHEMA is {FQ} before deploying")

# COMMAND ----------

# MAGIC %md ## Step 3: let the app read the lab schema and record decisions

# COMMAND ----------

app = w.apps.get(APP_NAME)
sp = app.service_principal_client_id
for stmt in [f"GRANT USE CATALOG ON CATALOG {CATALOG} TO `{sp}`",
             f"GRANT USE SCHEMA, SELECT ON SCHEMA {FQ} TO `{sp}`",
             f"GRANT MODIFY ON TABLE {FQ}.containment_approvals TO `{sp}`"]:
    spark.sql(stmt)
    print("ran:", stmt)
print(f"\nApp URL: {app.url}")
print("Open it, check each tab, record a decision on the Containment tab, then re-run the cell below.")

# COMMAND ----------

display(spark.table(f"{FQ}.containment_approvals").orderBy("decided_at", ascending=False))

# COMMAND ----------

# MAGIC %md ## Day 5 summary

# COMMAND ----------

inc = spark.table(f"{FQ}.rewind_incidents").orderBy("created_at", ascending=False).first()
run = spark.table(f"{FQ}.containment_runs").orderBy("created_at", ascending=False).first() \
    if "containment_runs" in existing else None
decisions = spark.table(f"{FQ}.containment_approvals").count()
print("=" * 76)
print(f"WEEK 3 DAY 5  incident app {APP_NAME}")
print("=" * 76)
print(f"App: {app.url}")
print(f"Incident shown: INC-{inc['run']} | root cause {inc['root_sources']} | chain {inc['chain']}")
if run:
    print(f"Containment: {run['quarantined_docs']} quarantined, {run['deleted_memories'] or 'no'} memories deleted; "
          f"live before {run['live_before']} -> after {run['live_after']}")
print(f"Analyst decisions recorded from the app: {decisions}")
