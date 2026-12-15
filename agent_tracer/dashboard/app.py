"""agent-tracer dashboard. Start it with: agent-tracer dashboard

Reads runs from a local SQLite file ($AGENT_TRACER_DB) or from a running API
($AGENT_TRACER_API), so it works on a laptop and in Docker Compose.
"""

from __future__ import annotations

import os
import sqlite3

import httpx
import pandas as pd
import streamlit as st

from agent_tracer.dashboard import charts
from agent_tracer.dashboard.data import (
    ApiSource,
    LocalSource,
    Source,
    claims_frame,
    content_of,
    kpis,
    runs_frame,
    scores_frame,
    waterfall_frame,
)

st.set_page_config(page_title="agent-tracer", layout="wide")


def theme() -> dict:
    kind = getattr(getattr(st.context, "theme", None), "type", None)
    return charts.DARK if kind == "dark" else charts.LIGHT


def money(value: float | None) -> str:
    return "-" if value is None or pd.isna(value) else f"${value:.4f}"


def seconds(value: float | None) -> str:
    if value is None or pd.isna(value):
        return "-"
    return f"{value:.2f} s" if value >= 1 else f"{value * 1000:.0f} ms"


# --- Data source -------------------------------------------------------------
with st.sidebar:
    st.header("Data source")
    default_api = os.environ.get("AGENT_TRACER_API", "")
    mode = st.radio("Read runs from", ["Local database", "API"], index=1 if default_api else 0)
    source: Source
    if mode == "API":
        source = ApiSource(st.text_input("API URL", default_api or "http://localhost:4318"))
    else:
        source = LocalSource(
            st.text_input("SQLite file", os.environ.get("AGENT_TRACER_DB", "agent_tracer.db"))
        )
    limit = st.slider("Runs to load", min_value=10, max_value=1000, value=200, step=10)
    st.button("Refresh", width="stretch")

st.title("agent-tracer")
try:
    runs = runs_frame(source.runs(limit))
except (httpx.HTTPError, sqlite3.Error, OSError) as exc:
    st.error(f"Could not load runs from {source.label}: {exc}")
    st.stop()

st.caption(f"Reading from {source.label}")
if runs.empty:
    st.info(
        "No runs yet. Run `python examples/quickstart.py`, or point an agent's OpenTelemetry "
        "exporter at the API, then press Refresh."
    )
    st.stop()

# --- Filters (one row, above everything they filter) -------------------------
filter_service, filter_errors = st.columns([3, 1], vertical_alignment="bottom")
services = filter_service.multiselect("Service", sorted(runs["service"].dropna().unique()), placeholder="All")
only_errors = filter_errors.toggle("Only runs with errors")
shown = runs
if services:
    shown = shown[shown["service"].isin(services)]
if only_errors:
    shown = shown[shown["errors"] > 0]
if shown.empty:
    st.warning("No runs match these filters.")
    st.stop()

# --- Overview ----------------------------------------------------------------
numbers = kpis(shown)
tiles = st.columns(5)
tiles[0].metric("Runs", f"{numbers['runs']:,}")
tiles[1].metric(
    "Total cost",
    money(numbers["cost_usd"]),
    help=f"{numbers['unpriced']} LLM calls used models with no known price and are not included."
    if numbers["unpriced"]
    else None,
)
tiles[2].metric("Median duration", seconds(numbers["p50_s"]))
tiles[3].metric("95th percentile duration", seconds(numbers["p95_s"]))
tiles[4].metric("Runs with errors", f"{numbers['error_rate']:.0%}")

colors = theme()
left, right = st.columns(2)
with left:
    st.markdown("**Cost per run (USD)**")
    st.plotly_chart(charts.over_time(shown, "cost_usd", colors, "$.4f"), width="stretch", theme=None)
with right:
    st.markdown("**Duration per run (seconds)**")
    st.plotly_chart(charts.over_time(shown, "duration_s", colors, ".2f"), width="stretch", theme=None)

st.subheader("Runs")
st.caption("Select a row to inspect that run.")
table = st.dataframe(
    shown.drop(columns=["trace_id"]),
    hide_index=True,
    width="stretch",
    on_select="rerun",
    selection_mode="single-row",
    column_config={
        "run_id": "Run",
        "name": "Name",
        "service": "Service",
        "started": st.column_config.DatetimeColumn("Started", format="YYYY-MM-DD HH:mm:ss"),
        "duration_s": st.column_config.NumberColumn("Duration (s)", format="%.2f"),
        "llm_calls": "LLM calls",
        "tool_calls": "Tool calls",
        "tokens": st.column_config.NumberColumn("Tokens", format="localized"),
        "cost_usd": st.column_config.NumberColumn("Cost", format="$%.4f"),
        "unpriced_calls": "Unpriced calls",
        "errors": "Errors",
    },
)
selected_rows = table.selection.rows if table is not None and hasattr(table, "selection") else []
selected = shown.iloc[selected_rows[0] if selected_rows else 0]

# --- One run -----------------------------------------------------------------
detail = source.run_detail(selected["trace_id"])
if detail is None:
    st.warning("That run is no longer available.")
    st.stop()
run, spans, agents = detail["run"], detail["spans"], detail["agents"]

st.divider()
st.subheader(f"Selected run: {run['name'].removeprefix('run ')}")
st.caption(
    f"{run['trace_id']} · {run['service'] or 'unknown service'} · "
    f"started {selected['started']:%Y-%m-%d %H:%M:%S}"
)
facts = st.columns(6)
facts[0].metric("Duration", seconds(run["duration_ms"] / 1000))
facts[1].metric("LLM calls", run["llm_calls"])
facts[2].metric("Tool calls", run["tool_calls"])
facts[3].metric("Tokens in / out", f"{run['input_tokens']:,} / {run['output_tokens']:,}")
facts[4].metric("Cost", money(run["cost_usd"]))
facts[5].metric("Errors", run["errors"])

timeline = waterfall_frame(spans)
st.markdown("**Timeline**")
st.plotly_chart(charts.waterfall(timeline, colors), width="stretch", theme=None)
with st.expander("Spans as a table"):
    st.dataframe(
        timeline[["label", "category", "offset_ms", "duration_ms", "tokens", "cost_usd", "error_type"]],
        hide_index=True,
        width="stretch",
        column_config={
            "label": "Span",
            "category": "Type",
            "offset_ms": st.column_config.NumberColumn("Starts at (ms)", format="%.0f"),
            "duration_ms": st.column_config.NumberColumn("Duration (ms)", format="%.0f"),
            "tokens": st.column_config.NumberColumn("Tokens", format="localized"),
            "cost_usd": st.column_config.NumberColumn("Cost", format="$%.4f"),
            "error_type": "Error",
        },
    )

if agents:
    chart_col, table_col = st.columns([3, 2])
    with chart_col:
        st.markdown("**Cost by agent**")
        st.plotly_chart(charts.cost_by_agent(agents, colors), width="stretch", theme=None)
    with table_col:
        st.markdown("**Agent totals**")
        st.dataframe(
            pd.DataFrame(agents)[
                ["agent", "llm_calls", "tool_calls", "input_tokens", "output_tokens", "errors"]
            ],
            hide_index=True,
            width="stretch",
            column_config={
                "agent": "Agent",
                "llm_calls": "LLM calls",
                "tool_calls": "Tool calls",
                "input_tokens": st.column_config.NumberColumn("Tokens in", format="localized"),
                "output_tokens": st.column_config.NumberColumn("Tokens out", format="localized"),
                "errors": "Errors",
            },
        )

evaluations = detail.get("evaluations") or []
if evaluations:
    st.markdown("**Scores**")
    st.dataframe(
        scores_frame(evaluations),
        hide_index=True,
        width="stretch",
        column_config={
            "case_id": "Case",
            "metric": "Metric",
            "score": st.column_config.ProgressColumn("Score", min_value=0, max_value=1, format="%.2f"),
            "label": "Label",
            "explanation": "Explanation",
        },
    )
    claims = claims_frame(evaluations)
    if claims.empty:
        st.caption("No claims recorded. Run the evaluation with --capture-content to see them here.")
    else:
        with st.expander("Claims the judge checked"):
            st.dataframe(
                claims,
                hide_index=True,
                width="stretch",
                column_config={
                    "case_id": "Case",
                    "metric": "Metric",
                    "claim": "Claim",
                    "verdict": "Verdict",
                    "reason": "Judge's reason",
                    "quote": "Quote",
                    "quote_found": st.column_config.TextColumn(
                        "Quote in documents", help="Checked by code, not by the judge."
                    ),
                },
            )

st.markdown("**Span inspector**")
labels = [f"{row.label.strip()}  ({row.duration_ms:,.0f} ms)" for row in timeline.itertuples()]
# Open on the most interesting span: the first failure, otherwise the first LLM call.
first_error = timeline.index[timeline["error"]]
first_llm = timeline.index[timeline["category"] == "LLM call"]
default = int(first_error[0] if len(first_error) else first_llm[0] if len(first_llm) else 0)
choice = st.selectbox(
    "Span", range(len(spans)), index=default, format_func=lambda i: labels[i], label_visibility="collapsed"
)
span = spans[choice]
if span["status"] == "ERROR":
    messages = [
        e["attributes"].get("exception.message", "") for e in span["events"] if e["name"] == "exception"
    ]
    st.error(f"⚠ {span['error_type'] or 'Error'}: {messages[0] if messages else ''}")
content = content_of(span)
if content:
    for title, text in content.items():
        st.markdown(f"*{title}*")
        st.code(text, language="json" if text.lstrip().startswith(("[", "{")) else None, wrap_lines=True)
else:
    st.caption("No prompt or completion recorded. Start tracing with capture_content=True to see them here.")
with st.expander("All attributes"):
    st.json(span["attributes"], expanded=True)
