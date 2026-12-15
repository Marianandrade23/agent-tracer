"""Where the dashboard gets runs from, and the tables its charts draw.

Kept free of Streamlit so it can be unit tested.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Protocol

import httpx
import pandas as pd

from agent_tracer import conventions as c
from agent_tracer.storage import TraceStore

# Span types in the order they get chart colors (the order is part of the palette's
# colorblind-safety check, so don't reorder it).
CATEGORIES = ("Run", "Agent", "LLM call", "Tool", "Other")

RUN_COLUMNS = [
    "trace_id",
    "run_id",
    "name",
    "service",
    "started",
    "duration_s",
    "llm_calls",
    "tool_calls",
    "tokens",
    "cost_usd",
    "unpriced_calls",
    "errors",
]


class Source(Protocol):
    label: str

    def runs(self, limit: int) -> list[dict[str, Any]]: ...

    def run_detail(self, run_id: str) -> dict[str, Any] | None: ...


class LocalSource:
    """Read straight from a SQLite file written by ``agent_tracer.init()``."""

    def __init__(self, db_path: str) -> None:
        self.store = TraceStore(db_path)
        self.label = f"SQLite file {db_path}"

    def runs(self, limit: int) -> list[dict[str, Any]]:
        return self.store.runs(limit)

    def run_detail(self, run_id: str) -> dict[str, Any] | None:
        run = self.store.run(run_id)
        if run is None:
            return None
        return {
            "run": run,
            "spans": self.store.spans(run_id),
            "agents": self.store.breakdown(run_id),
            "evaluations": self.store.evaluations(run_id),
        }


class ApiSource:
    """Read from a running ``agent-tracer serve``."""

    def __init__(self, base_url: str, client: httpx.Client | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.client = client or httpx.Client(timeout=10)
        self.label = f"API {self.base_url}"

    def runs(self, limit: int) -> list[dict[str, Any]]:
        response = self.client.get(f"{self.base_url}/api/runs", params={"limit": limit})
        response.raise_for_status()
        return response.json()

    def run_detail(self, run_id: str) -> dict[str, Any] | None:
        response = self.client.get(f"{self.base_url}/api/runs/{run_id}")
        if response.status_code == 404:
            return None
        response.raise_for_status()
        return response.json()


def _local_time(ns: pd.Series) -> pd.Series:
    local_tz = datetime.now().astimezone().tzinfo
    return pd.to_datetime(ns, unit="ns", utc=True).dt.tz_convert(local_tz).dt.tz_localize(None)


def runs_frame(runs: list[dict[str, Any]]) -> pd.DataFrame:
    """One row per run, newest first, with the columns the dashboard shows."""
    if not runs:
        return pd.DataFrame(columns=RUN_COLUMNS)
    df = pd.DataFrame(runs)
    df["run_id"] = df["trace_id"].str[:12]
    df["started"] = _local_time(df["start_ns"])
    df["duration_s"] = df["duration_ms"] / 1000
    df["tokens"] = df["input_tokens"] + df["output_tokens"]
    df["cost_usd"] = pd.to_numeric(df["cost_usd"], errors="coerce")
    return df[RUN_COLUMNS].sort_values("started", ascending=False, ignore_index=True)


def kpis(df: pd.DataFrame) -> dict[str, Any]:
    """Headline numbers for a set of runs."""
    if df.empty:
        return {"runs": 0, "cost_usd": 0.0, "p50_s": None, "p95_s": None, "error_rate": None, "unpriced": 0}
    return {
        "runs": len(df),
        "cost_usd": float(df["cost_usd"].sum(skipna=True)),
        "p50_s": float(df["duration_s"].quantile(0.50)),
        "p95_s": float(df["duration_s"].quantile(0.95)),
        "error_rate": float((df["errors"] > 0).mean()),
        "unpriced": int(df["unpriced_calls"].sum()),
    }


def span_category(span: dict[str, Any]) -> str:
    operation = span.get("operation")
    if operation == c.OP_AGENT:
        return "Agent"
    if operation == c.OP_TOOL:
        return "Tool"
    if span.get("model"):
        return "LLM call"
    if c.RUN_NAME in (span.get("attributes") or {}):
        return "Run"
    return "Other"


def waterfall_frame(spans: list[dict[str, Any]]) -> pd.DataFrame:
    """Rows for the timeline chart, in tree order, with depth and offset from the run start."""
    if not spans:
        return pd.DataFrame()
    ids = {s["span_id"] for s in spans}
    depth: dict[str, int] = {}
    run_start = min(s["start_ns"] for s in spans)
    rows = []
    for index, span in enumerate(spans):
        parent = span["parent_id"]
        level = depth[parent] + 1 if parent in ids and parent in depth else 0
        depth[span["span_id"]] = level
        tokens = (span.get("input_tokens") or 0) + (span.get("output_tokens") or 0)
        rows.append(
            {
                "row": index,
                "span_id": span["span_id"],
                "name": span["name"],
                "label": "   " * level + span["name"],
                "depth": level,
                "category": span_category(span),
                "offset_ms": (span["start_ns"] - run_start) / 1e6,
                "duration_ms": span["duration_ms"],
                "tokens": tokens or None,
                "cost_usd": span.get("cost_usd") if span.get("operation") != c.OP_AGENT else None,
                "error": span["status"] == "ERROR",
                "error_type": span.get("error_type"),
            }
        )
    return pd.DataFrame(rows)


def scores_frame(evaluations: list[dict[str, Any]]) -> pd.DataFrame:
    """One row per score, in the order they were recorded."""
    columns = ["case_id", "metric", "score", "label", "explanation"]
    df = pd.DataFrame(evaluations, columns=columns)
    df["score"] = pd.to_numeric(df["score"], errors="coerce")
    return df


def claims_frame(evaluations: list[dict[str, Any]]) -> pd.DataFrame:
    """One row per checked claim, with the judge's evidence. Problems come first."""
    order = {"contradicted": 0, "not_found": 1, "supported": 2}
    rows = [
        {
            "case_id": evaluation["case_id"],
            "metric": evaluation["metric"],
            "claim": claim.get("text"),
            "verdict": claim.get("verdict"),
            "reason": claim.get("reason"),
            "quote": claim.get("quote"),
            "quote_found": {True: "yes", False: "NO"}.get(claim.get("quote_found"), "-"),
        }
        for evaluation in evaluations
        for claim in evaluation["claims"]
    ]
    rows.sort(key=lambda row: order.get(row["verdict"], 1))
    return pd.DataFrame(rows)


def content_of(span: dict[str, Any]) -> dict[str, str]:
    """Prompt/completion or tool arguments/result, when content capture was on."""
    attrs = span.get("attributes") or {}
    keys = {
        "Input": (c.INPUT_MESSAGES, c.TOOL_ARGUMENTS),
        "Output": (c.OUTPUT_MESSAGES, c.TOOL_RESULT),
    }
    found = {}
    for title, candidates in keys.items():
        for key in candidates:
            if attrs.get(key):
                found[title] = str(attrs[key])
                break
    return found
