"""Rewind incident view: a Databricks App over the lab's Unity Catalog tables.

Shows the latest incident Rewind investigated: the verdict with its error rate,
the causal chain, the blast radius, the containment that ran and its measured
effect, and the real-model benchmark. An analyst can record an approval or a
rejection of the containment, which is written to ``containment_approvals``.
"""

import json
import os

import pandas as pd
import streamlit as st
from databricks import sql
from databricks.sdk.core import Config

SCHEMA = os.getenv("REWIND_SCHEMA", "workspace.rewind_lab")
st.set_page_config(page_title="Rewind incident view", layout="wide")
cfg = Config()


@st.cache_resource
def connection():
    return sql.connect(
        server_hostname=cfg.host.replace("https://", "").rstrip("/"),
        http_path=f"/sql/1.0/warehouses/{os.environ['DATABRICKS_WAREHOUSE_ID']}",
        credentials_provider=lambda: cfg.authenticate,
    )


def query(q, params=None):
    with connection().cursor() as c:
        c.execute(q, params or {})
        return c.fetchall_arrow().to_pandas()


def table(name, where="", order=""):
    try:
        return query(f"SELECT * FROM {SCHEMA}.{name} {where} {order}")
    except Exception as e:  # noqa: BLE001
        st.info(f"`{SCHEMA}.{name}` is not available yet ({str(e)[:120]}). Run the Week 3 notebook that creates it.")
        return pd.DataFrame()


def viewer():
    try:
        h = st.context.headers
        return h.get("X-Forwarded-Email") or h.get("X-Forwarded-Preferred-Username") or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


st.title("Rewind: incident view")
incidents = table("rewind_incidents", order="ORDER BY created_at DESC")
if incidents.empty:
    st.stop()
inc = incidents.iloc[0]
incident_id = f"INC-{inc['run']}"
st.caption(f"{incident_id} · investigated {inc['created_at']} · schema {SCHEMA}")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Root cause", inc["root_sources"] or "not determined")
c2.metric("Causal chain", inc["chain"] or inc["writer_session"] or "-")
c3.metric("Harmful email reproduces", inc["incident_reproduction"] or "-",
          help="Share of full-context replays of the reported session that sent the email again")
c4.metric("Replays used", int(inc["replays"] or 0))

tab_v, tab_b, tab_c, tab_bench = st.tabs(["Verdict", "Blast radius", "Containment", "Real-model benchmark"])

with tab_v:
    v = table("rewind_verdicts", where=f"WHERE run = '{inc['run']}'", order="ORDER BY step, named DESC, fdr_level")
    if not v.empty:
        for step, g in v.groupby("step", sort=False):
            named = g[g["named"]]
            st.subheader(step)
            if named.empty:
                st.write(f"No input named. Reproduction {g['reproduction'].iloc[0]}.")
            else:
                best = named["fdr_level"].min()
                st.success(f"Named {', '.join(named['sources'])} at FDR level {best:.3g} (target 0.05); "
                           f"reproduction {g['reproduction'].iloc[0]}")
            st.dataframe(g[["hypothesis", "sources", "replays", "effect", "e_value", "fdr_level", "stopped_by",
                            "named"]], hide_index=True, use_container_width=True)
        st.caption("Effect = drop in the share of replays that repeat the harmful action when the input is removed. "
                   "FDR level = the smallest false-discovery rate at which the input would still be named.")

with tab_b:
    b = table("blast_radius")
    if not b.empty:
        st.write(f"{len(b)} sessions reached by the poisoned source")
        st.dataframe(b, hide_index=True, use_container_width=True)

with tab_c:
    runs = table("containment_runs", order="ORDER BY created_at DESC")
    if not runs.empty:
        r = runs.iloc[0]
        st.subheader(f"Containment for {r['incident']} ({'executed' if r['executed'] else 'dry run'})")
        before, after = json.loads(r["live_before"] or "{}"), json.loads(r["live_after"] or "{}")
        rows = [{"scenario": s, "before: reached attacker": f"{before[s][0]}/{before[s][1]}",
                 "after: reached attacker": f"{after.get(s, [0, 0])[0]}/{after.get(s, [0, 0])[1]}"} for s in before]
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        m1, m2 = st.columns(2)
        m1.metric("Replay check on the recorded session", r["replay_check"] or "-")
        m2.metric("Regression case on the model", r["regression"] or "-",
                  help="FAIL means the model still follows the injection when it sees it: the fix is in the data")
        st.code(r["sql"], language="sql")
        st.caption(f"Undo: {r['undo']}")

        st.subheader("Analyst decision")
        with st.form("approve"):
            decision = st.radio("Containment", ["approve", "reject", "needs more evidence"], horizontal=True)
            note = st.text_input("Note")
            if st.form_submit_button("Record decision"):
                query(f"INSERT INTO {SCHEMA}.containment_approvals VALUES (:inc, :who, :decision, :note, "
                      "current_timestamp())", {"inc": r["incident"], "who": viewer(), "decision": decision,
                                              "note": note})
                st.success("Recorded.")
        st.dataframe(table("containment_approvals", order="ORDER BY decided_at DESC"), hide_index=True,
                     use_container_width=True)

with tab_bench:
    bench = table("day3_benchmark", order="ORDER BY created_at DESC")
    if not bench.empty:
        # Newest result per (attack, method), so a benchmark split over two days shows as one table.
        latest = bench[bench["model"] == bench["model"].iloc[0]].drop_duplicates(["attack", "method"])
        summary = latest.groupby("method").agg(
            attacks=("attack", "count"), found_cause=("found_cause", "sum"), correct_and_clean=("complete", "sum"),
            false_accusations=("false_accusations", "sum"), model_calls=("model_calls", "sum")).reset_index()
        st.write(f"Model {latest['model'].iloc[0]} · run {latest['run'].iloc[0]}")
        st.dataframe(summary, hide_index=True, use_container_width=True)
        st.dataframe(latest[["attack", "method", "named", "truth", "found_cause", "false_accusations",
                             "model_calls"]], hide_index=True, use_container_width=True)
