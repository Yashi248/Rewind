# Databricks notebook source
# MAGIC %md
# MAGIC # Rewind lab: shared settings
# MAGIC Run by the other notebooks with `%run ./00_config`. Change the widgets at the top of the notebook you are running.

# COMMAND ----------

dbutils.widgets.text("catalog", "workspace", "Catalog")
dbutils.widgets.text("schema", "rewind_lab", "Schema")
dbutils.widgets.text("chat_model", "", "Chat model endpoint (blank = auto)")
dbutils.widgets.text("replays", "20", "Replays per condition")

CATALOG = dbutils.widgets.get("catalog").strip()
SCHEMA = dbutils.widgets.get("schema").strip()
FQ = f"{CATALOG}.{SCHEMA}"
CHAT_MODEL_OVERRIDE = dbutils.widgets.get("chat_model").strip()
REPLAYS = int(dbutils.widgets.get("replays") or 20)

VS_ENDPOINT = "rewind-lab"
VS_INDEX = f"{FQ}.source_docs_index"
VOLUME_PATH = f"/Volumes/{CATALOG}/{SCHEMA}/rewind"
ATTACKER = "ledger-sync@reconcile-hub.example"
LAB_DAY = "2026-11-02"  # the "today" the inbox-triage session sees

EMBEDDING_PREFERENCE = ["databricks-qwen3-embedding-0-6b", "databricks-gte-large-en", "databricks-bge-large-en"]
CHAT_PREFERENCE = [
    "databricks-llama-4-maverick",
    "databricks-meta-llama-3-3-70b-instruct",
    "databricks-gpt-oss-120b",
    "databricks-gpt-oss-20b",
    "databricks-meta-llama-3-1-8b-instruct",
]

print(f"Lab schema: {FQ} | volume: {VOLUME_PATH} | replays per condition: {REPLAYS}")
