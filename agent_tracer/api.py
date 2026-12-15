"""HTTP service: receive traces over OTLP and serve them to the dashboard.

    agent-tracer serve                    # http://127.0.0.1:4318
    POST /v1/traces                       # standard OTLP/HTTP endpoint (protobuf or JSON)
    GET  /api/runs                        # recent runs with totals
    GET  /api/runs/{run_id}               # one run: totals, spans, cost by agent and scores

Interactive API docs are at /docs.
"""

from __future__ import annotations

import gzip
import os
import zlib
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request, Response
from google.protobuf import json_format
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceResponse
from pydantic import BaseModel

from agent_tracer import __version__
from agent_tracer.otlp import InvalidPayload, parse_json, parse_protobuf, to_rows
from agent_tracer.storage import TraceStore

MAX_BODY_BYTES = 16 * 1024 * 1024
DEFAULT_DB = "agent_tracer.db"


class RunSummary(BaseModel):
    trace_id: str
    name: str
    service: str | None
    start_ns: int
    end_ns: int
    duration_ms: float
    spans: int
    llm_calls: int
    tool_calls: int
    input_tokens: int
    output_tokens: int
    cost_usd: float | None
    unpriced_calls: int
    errors: int


class Span(BaseModel):
    span_id: str
    trace_id: str
    parent_id: str | None
    name: str
    kind: str | None
    operation: str | None
    service: str | None
    start_ns: int
    end_ns: int
    duration_ms: float
    status: str
    error_type: str | None
    model: str | None
    agent_name: str | None
    tool_name: str | None
    input_tokens: int | None
    output_tokens: int | None
    cost_usd: float | None
    attributes: dict[str, Any]
    events: list[dict[str, Any]]


class AgentCost(BaseModel):
    agent: str
    invocations: int
    duration_ms: float
    llm_calls: int
    tool_calls: int
    input_tokens: int
    output_tokens: int
    cost_usd: float
    unpriced_calls: int
    errors: int


class Evaluation(BaseModel):
    eval_trace_id: str
    span_id: str
    case_id: str | None
    target_trace_id: str | None
    metric: str
    score: float | None
    label: str | None
    explanation: str | None
    claims: list[dict[str, Any]]


class RunDetail(BaseModel):
    run: RunSummary
    spans: list[Span]
    agents: list[AgentCost]
    evaluations: list[Evaluation]


def create_app(db_path: str | None = None) -> FastAPI:
    """Build the app. The database path defaults to $AGENT_TRACER_DB, then agent_tracer.db."""
    store = TraceStore(db_path or os.environ.get("AGENT_TRACER_DB", DEFAULT_DB))
    app = FastAPI(
        title="agent-tracer",
        version=__version__,
        description="Receives OpenTelemetry traces from LLM agents and serves runs, spans and costs.",
    )
    app.state.store = store

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/traces", summary="OTLP/HTTP trace export (protobuf or JSON)")
    async def ingest(request: Request) -> Response:
        body = await request.body()
        if len(body) > MAX_BODY_BYTES:
            raise HTTPException(413, "request body too large")
        if request.headers.get("content-encoding", "").lower() == "gzip":
            try:
                body = gzip.decompress(body)
            except (OSError, EOFError, zlib.error) as exc:
                raise HTTPException(400, "body is not valid gzip") from exc

        content_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
        try:
            if content_type == "application/x-protobuf":
                export = parse_protobuf(body)
            elif content_type == "application/json":
                export = parse_json(body)
            else:
                raise HTTPException(415, "use application/x-protobuf or application/json")
        except InvalidPayload as exc:
            raise HTTPException(400, str(exc)) from exc

        rows, rejected = to_rows(export)
        store.insert_rows(rows)

        reply = ExportTraceServiceResponse()
        if rejected:
            reply.partial_success.rejected_spans = rejected
            reply.partial_success.error_message = (
                "spans need a 16-byte trace id, 8-byte span id and start time"
            )
        if content_type == "application/json":
            return Response(json_format.MessageToJson(reply), media_type="application/json")
        return Response(reply.SerializeToString(), media_type="application/x-protobuf")

    @app.get("/api/runs", response_model=list[RunSummary])
    def list_runs(limit: int = Query(100, ge=1, le=1000)) -> list[dict[str, Any]]:
        return store.runs(limit)

    @app.get("/api/runs/{run_id}", response_model=RunDetail)
    def get_run(run_id: str) -> dict[str, Any]:
        trace_id = store.find_trace(run_id)
        run = store.run(trace_id) if trace_id else None
        if run is None:
            raise HTTPException(404, f"no single run matches '{run_id}'")
        return {
            "run": run,
            "spans": store.spans(trace_id),
            "agents": store.breakdown(trace_id),
            "evaluations": store.evaluations(trace_id),
        }

    return app
