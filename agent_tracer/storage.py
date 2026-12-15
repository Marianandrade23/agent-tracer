"""Store spans in SQLite and answer questions about runs.

Each OpenTelemetry trace is one *run*. ``TraceStore`` can list runs with their
totals, return every span of a run, and break a run down by agent: who called the
model, how many tokens they used, and what it cost.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from collections import defaultdict
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult

from agent_tracer import conventions as c
from agent_tracer.pricing import cost_usd

logger = logging.getLogger(__name__)

NO_AGENT = "(no agent)"

_COLUMNS = (
    "span_id",
    "trace_id",
    "parent_id",
    "name",
    "kind",
    "operation",
    "service",
    "start_ns",
    "end_ns",
    "status",
    "error_type",
    "model",
    "agent_name",
    "tool_name",
    "input_tokens",
    "output_tokens",
    "cost_usd",
    "attributes",
    "events",
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS spans (
    span_id       TEXT PRIMARY KEY,
    trace_id      TEXT NOT NULL,
    parent_id     TEXT,
    name          TEXT NOT NULL,
    kind          TEXT,
    operation     TEXT,
    service       TEXT,
    start_ns      INTEGER NOT NULL,
    end_ns        INTEGER NOT NULL,
    status        TEXT NOT NULL,
    error_type    TEXT,
    model         TEXT,
    agent_name    TEXT,
    tool_name     TEXT,
    input_tokens  INTEGER,
    output_tokens INTEGER,
    cost_usd      REAL,
    attributes    TEXT NOT NULL,
    events        TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_spans_trace ON spans (trace_id);
CREATE INDEX IF NOT EXISTS idx_spans_start ON spans (start_ns);
"""

# Some frameworks also put token totals on agent spans. Counting only non-agent
# spans keeps a run's totals from being double counted.
_COUNTS = f"COALESCE(operation, '') != '{c.OP_AGENT}'"
_IS_LLM = f"(model IS NOT NULL AND {_COUNTS})"

# An exception marks every span it passes through as failed. Count only the span
# where it started: a failed span with no failed child.
_ERROR_ORIGIN = (
    "(status = 'ERROR' AND NOT EXISTS ("
    "SELECT 1 FROM spans AS child WHERE child.parent_id = spans.span_id AND child.status = 'ERROR'))"
)


class TraceStore:
    """Read and write spans in a SQLite file."""

    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(_SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def add(self, spans: Iterable[ReadableSpan]) -> int:
        """Insert finished SDK spans. Re-inserting a span replaces it."""
        return self.insert_rows(_to_row(span) for span in spans)

    def insert_rows(self, rows: Iterable[tuple[Any, ...]]) -> int:
        """Insert rows made by ``build_row`` (used by the OTLP ingest API)."""
        rows = list(rows)
        placeholders = ", ".join("?" for _ in _COLUMNS)
        with self._connect() as conn:
            conn.executemany(
                f"INSERT OR REPLACE INTO spans ({', '.join(_COLUMNS)}) VALUES ({placeholders})", rows
            )
        return len(rows)

    def runs(self, limit: int = 100) -> list[dict[str, Any]]:
        """Most recent runs first, with totals for tokens, cost, calls and errors."""
        return self._summaries("", (limit,))

    def run(self, trace_id: str) -> dict[str, Any] | None:
        """Totals for one run, or None if it doesn't exist."""
        found = self._summaries("WHERE trace_id = ?", (trace_id, 1))
        return found[0] if found else None

    def _summaries(self, where: str, params: tuple[Any, ...]) -> list[dict[str, Any]]:
        sql = f"""
            SELECT trace_id,
                   COALESCE(MAX(CASE WHEN parent_id IS NULL THEN name END), MIN(name)) AS name,
                   MAX(service) AS service,
                   MIN(start_ns) AS start_ns,
                   MAX(end_ns) AS end_ns,
                   COUNT(*) AS spans,
                   SUM({_ERROR_ORIGIN}) AS errors,
                   SUM({_IS_LLM}) AS llm_calls,
                   SUM(COALESCE(operation, '') = '{c.OP_TOOL}') AS tool_calls,
                   SUM(CASE WHEN {_COUNTS} THEN COALESCE(input_tokens, 0) ELSE 0 END) AS input_tokens,
                   SUM(CASE WHEN {_COUNTS} THEN COALESCE(output_tokens, 0) ELSE 0 END) AS output_tokens,
                   SUM(CASE WHEN {_COUNTS} THEN cost_usd END) AS cost_usd,
                   SUM({_IS_LLM} AND cost_usd IS NULL) AS unpriced_calls
            FROM spans
            {where}
            GROUP BY trace_id
            ORDER BY start_ns DESC
            LIMIT ?
        """
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [_with_duration(dict(row)) for row in rows]

    def find_trace(self, prefix: str) -> str | None:
        """Resolve a full trace id from a unique prefix (like a short git hash)."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT DISTINCT trace_id FROM spans WHERE trace_id LIKE ? LIMIT 2", (f"{prefix}%",)
            ).fetchall()
        return rows[0]["trace_id"] if len(rows) == 1 else None

    def spans(self, trace_id: str) -> list[dict[str, Any]]:
        """All spans of one run, in start order, with attributes and events decoded."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM spans WHERE trace_id = ? ORDER BY start_ns, rowid", (trace_id,)
            ).fetchall()
        result = []
        for row in rows:
            span = _with_duration(dict(row))
            span["attributes"] = json.loads(span["attributes"])
            span["events"] = json.loads(span["events"])
            result.append(span)
        return _tree_order(result)

    def breakdown(self, trace_id: str) -> list[dict[str, Any]]:
        """Per-agent totals for one run, most expensive first.

        Each LLM and tool call is charged to its nearest enclosing agent, so with
        nested agents the parent only pays for the calls it made itself.
        """
        spans = self.spans(trace_id)
        by_id = {span["span_id"]: span for span in spans}
        totals: dict[str, dict[str, Any]] = {}

        def bucket(name: str) -> dict[str, Any]:
            return totals.setdefault(
                name,
                {
                    "agent": name,
                    "invocations": 0,
                    "duration_ms": 0.0,
                    "llm_calls": 0,
                    "tool_calls": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "cost_usd": 0.0,
                    "unpriced_calls": 0,
                    "errors": 0,
                },
            )

        has_failed_child = {s["parent_id"] for s in spans if s["status"] == "ERROR"}

        for span in spans:
            error_started_here = span["status"] == "ERROR" and span["span_id"] not in has_failed_child
            if span["operation"] == c.OP_AGENT:
                row = bucket(span["agent_name"] or NO_AGENT)
                row["invocations"] += 1
                row["duration_ms"] += span["duration_ms"]
                row["errors"] += error_started_here
                continue
            row = bucket(_owning_agent(span, by_id))
            row["errors"] += error_started_here
            if span["operation"] == c.OP_TOOL:
                row["tool_calls"] += 1
            elif span["model"]:
                row["llm_calls"] += 1
                row["input_tokens"] += span["input_tokens"] or 0
                row["output_tokens"] += span["output_tokens"] or 0
                if span["cost_usd"] is None:
                    row["unpriced_calls"] += 1
                else:
                    row["cost_usd"] += span["cost_usd"]

        rows = [r for r in totals.values() if r["invocations"] or r["llm_calls"] or r["tool_calls"]]
        return sorted(
            rows, key=lambda r: (r["cost_usd"], r["input_tokens"] + r["output_tokens"]), reverse=True
        )

    def evaluations(self, trace_id: str) -> list[dict[str, Any]]:
        """Scores recorded inside this run, or recorded by a later eval run about it."""
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT trace_id, span_id, attributes, events FROM spans
                WHERE events LIKE '%{c.EVALUATION_EVENT}%'
                  AND (trace_id = :id OR json_extract(attributes, '$."{c.EVAL_TARGET_TRACE}"') = :id)
                ORDER BY start_ns, rowid
                """,
                {"id": trace_id},
            ).fetchall()
        found = []
        for row in rows:
            span_attrs = json.loads(row["attributes"])
            for event in json.loads(row["events"]):
                attrs = event["attributes"]
                if event["name"] != c.EVALUATION_EVENT or not attrs.get(c.EVALUATION_NAME):
                    continue
                found.append(
                    {
                        "eval_trace_id": row["trace_id"],
                        "span_id": row["span_id"],
                        "case_id": span_attrs.get(c.EVAL_CASE_ID),
                        "target_trace_id": span_attrs.get(c.EVAL_TARGET_TRACE),
                        "metric": str(attrs[c.EVALUATION_NAME]),
                        "score": attrs.get(c.EVALUATION_SCORE),
                        "label": attrs.get(c.EVALUATION_LABEL),
                        "explanation": attrs.get(c.EVALUATION_EXPLANATION),
                        "claims": _claims(attrs.get(c.EVAL_CLAIMS)),
                    }
                )
        return found


class SQLiteSpanExporter(SpanExporter):
    """OpenTelemetry exporter that writes spans to a ``TraceStore``."""

    def __init__(self, path: str | Path) -> None:
        self.store = TraceStore(path)

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        try:
            self.store.add(spans)
        except sqlite3.Error:
            logger.exception("agent-tracer could not write %d spans to %s", len(spans), self.store.path)
            return SpanExportResult.FAILURE
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        pass

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        return True


def _owning_agent(span: dict[str, Any], by_id: dict[str, dict[str, Any]]) -> str:
    parent_id = span["parent_id"]
    while parent_id in by_id:
        parent = by_id[parent_id]
        if parent["operation"] == c.OP_AGENT:
            return parent["agent_name"] or NO_AGENT
        parent_id = parent["parent_id"]
    return NO_AGENT


def _tree_order(spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Depth-first order: every parent comes before its children, siblings by start time.

    Sorting by timestamp alone isn't enough: on coarse clocks (Windows) a parent and
    its first child can have exactly the same start time.
    """
    ids = {span["span_id"] for span in spans}
    children: dict[str | None, list[dict[str, Any]]] = defaultdict(list)
    for span in spans:
        children[span["parent_id"] if span["parent_id"] in ids else None].append(span)

    ordered: list[dict[str, Any]] = []
    seen: set[str] = set()
    stack = list(reversed(children[None]))
    while stack:
        span = stack.pop()
        if span["span_id"] in seen:
            continue
        seen.add(span["span_id"])
        ordered.append(span)
        stack.extend(reversed(children.get(span["span_id"], [])))
    # Spans in a parent cycle are never reached from a root; keep them rather than drop them.
    ordered.extend(span for span in spans if span["span_id"] not in seen)
    return ordered


def _with_duration(row: dict[str, Any]) -> dict[str, Any]:
    row["duration_ms"] = (row["end_ns"] - row["start_ns"]) / 1e6
    return row


def _claims(value: Any) -> list[dict[str, Any]]:
    """Decode the claims of an evaluation. Spans can come from anywhere, so don't trust the JSON."""
    try:
        claims = json.loads(value) if value else []
    except (TypeError, ValueError):
        return []
    return [claim for claim in claims if isinstance(claim, dict)] if isinstance(claims, list) else []


def _as_int(value: Any) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _to_row(span: ReadableSpan) -> tuple[Any, ...]:
    context = span.get_span_context()
    return build_row(
        span_id=format(context.span_id, "016x"),
        trace_id=format(context.trace_id, "032x"),
        parent_id=format(span.parent.span_id, "016x") if span.parent else None,
        name=span.name,
        kind=span.kind.name,
        service=span.resource.attributes.get("service.name"),
        start_ns=span.start_time,
        end_ns=span.end_time or span.start_time,
        status=span.status.status_code.name,
        attributes=dict(span.attributes or {}),
        events=[
            {"name": e.name, "time_ns": e.timestamp, "attributes": dict(e.attributes or {})}
            for e in span.events
        ],
    )


def build_row(
    *,
    span_id: str,
    trace_id: str,
    parent_id: str | None,
    name: str,
    kind: str,
    service: str | None,
    start_ns: int,
    end_ns: int,
    status: str,
    attributes: dict[str, Any],
    events: list[dict[str, Any]],
) -> tuple[Any, ...]:
    """Turn one span into a database row, computing cost from the price table."""
    attrs = attributes
    operation = attrs.get(c.OPERATION)
    model = attrs.get(c.RESPONSE_MODEL) or attrs.get(c.REQUEST_MODEL)
    input_tokens = _as_int(attrs.get(c.INPUT_TOKENS))
    output_tokens = _as_int(attrs.get(c.OUTPUT_TOKENS))

    cost = attrs.get(c.COST_USD)
    if cost is None and model and operation != c.OP_AGENT and (input_tokens or output_tokens):
        cost = cost_usd(str(model), input_tokens or 0, output_tokens or 0)

    return (
        span_id,
        trace_id,
        parent_id,
        name,
        kind,
        operation,
        service,
        start_ns,
        end_ns,
        status,
        attrs.get(c.ERROR_TYPE),
        str(model) if model else None,
        attrs.get(c.AGENT_NAME),
        attrs.get(c.TOOL_NAME),
        input_tokens,
        output_tokens,
        cost,
        json.dumps(attrs, default=str),
        json.dumps(events, default=str),
    )
