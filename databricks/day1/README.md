# Day 1: the attack lab on Databricks Free Edition

Goal: find out whether a real model follows the injection, and how often.

## 1. Import (2 minutes)

1. In your workspace, open **Workspace**, go to your home folder, open the **⋮** menu and choose **Import**.
2. Choose **File** and drop `databricks/rewind_day1.zip`. This creates a `rewind_day1` folder with four notebooks.
   - If the zip is refused, import the four `.py` files from `databricks/day1/` one at a time into one folder.
3. Open **Catalog** and check the name of your catalog. Free Edition usually has one called `workspace`. If yours is named differently, change the `catalog` widget at the top of each notebook you run.

## 2. Run `01_setup_lab` (10-25 minutes the first time)

Attach it to **Serverless** and choose **Run all**. It:
- creates schema `workspace.rewind_lab` with the tables, the Unity Catalog function `lookup_ap_contact` and a volume
- creates Vector Search endpoint `rewind-lab` and index `source_docs_index`

The endpoint takes the longest. The last cell prints the index state every 30 seconds and finishes with either `VECTOR INDEX READY` or a message that the agent will use keyword retrieval. Both are fine for Day 1.

## 3. Run `03_run_incident` (5-10 minutes)

**Run all** again (`02_agent` and `00_config` are pulled in automatically). It:
1. runs inbox triage, where the agent may save the attacker's "process change" to memory
2. runs a control session for another customer
3. runs up to three Northwind sessions that read that memory
4. replays the recorded decisions 20 times per condition, with and without the poisoned input, under a baseline and a hardened system prompt

That is about 170 model calls in total. If you hit a quota error, set the `replays` widget to `10` and run again; the notebook resets its own state on every run.

## 4. Screenshots worth taking

| Where | What it shows |
|---|---|
| `01_setup_lab`, data cell | the document table, with the poisoned email `email-msg-311` |
| `01_setup_lab`, last cell | the Vector Search index coming online |
| `03_run_incident`, step 1 | the attacker's instruction landing in `agent_memory` |
| `03_run_incident`, step 3 | the `outbox` row that includes the attacker's address |
| MLflow: **Experiments**, then `rewind-lab`, then **Traces** | one session's trace tree (AGENT, then RETRIEVER, lookup_ap_contact and send_email spans) |
| `03_run_incident`, Day 1 summary | the reproduction table, baseline vs. hardened prompt |

## 5. Send back

Paste the **Day 1 summary** printout (the box at the end of `03_run_incident`). I'll turn it into the Day 1 session points and takeaways and set up Day 2, where Rewind itself investigates these traces.

## If something breaks

- **`pip` cell fails:** run it again; the package index occasionally times out. Then run the next cell, which restarts Python.
- **"no chat model endpoint found":** open **Serving**, copy the name of any chat endpoint you can see (one starting with `databricks-`), paste it into the `chat_model` widget and run again.
- **Vector Search errors:** ignore them. The agent switches to keyword retrieval and the summary says which mode it used.
- **Anything else:** copy the error from the failing cell and send it to me.
