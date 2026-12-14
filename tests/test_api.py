import gzip
import json

import pytest
from fastapi.testclient import TestClient
from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceResponse
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import agent_tracer
from agent_tracer import conventions as c
from agent_tracer.api import create_app

PROTOBUF = {"content-type": "application/x-protobuf"}
JSON = {"content-type": "application/json"}


@pytest.fixture
def client(tmp_path):
    return TestClient(create_app(str(tmp_path / "api.db")))


def sdk_export() -> tuple[bytes, str]:
    """Spans from the real OpenTelemetry SDK, encoded exactly like the OTLP exporter sends them."""
    memory = InMemorySpanExporter()
    agent_tracer.init(None, service_name="remote-agent", exporters=[memory], batch=False, set_global=False)
    with agent_tracer.run("remote") as run:
        with agent_tracer.agent("planner"), agent_tracer.llm("gpt-4o-mini") as call:
            call.usage(1_000, 200)
        with agent_tracer.agent("worker"):
            with pytest.raises(TimeoutError), agent_tracer.tool("search"):
                raise TimeoutError
            with agent_tracer.llm("gpt-4o") as call:
                call.usage(2_000, 100)
    agent_tracer.shutdown()
    return encode_spans(memory.get_finished_spans()).SerializeToString(), run.trace_id


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_ingest_protobuf_from_the_real_sdk(client):
    body, trace_id = sdk_export()
    response = client.post("/v1/traces", content=body, headers=PROTOBUF)

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/x-protobuf"
    assert ExportTraceServiceResponse.FromString(response.content).partial_success.rejected_spans == 0

    [run] = client.get("/api/runs").json()
    assert run["trace_id"] == trace_id
    assert run["service"] == "remote-agent"
    assert run["name"] == "run remote"
    assert (run["llm_calls"], run["tool_calls"], run["errors"]) == (2, 1, 1)
    assert (run["input_tokens"], run["output_tokens"]) == (3_000, 300)
    expected = (1_000 * 0.15 + 200 * 0.60 + 2_000 * 2.50 + 100 * 10.00) / 1_000_000
    assert run["cost_usd"] == pytest.approx(expected)


def test_ingest_gzip(client):
    body, _ = sdk_export()
    response = client.post(
        "/v1/traces", content=gzip.compress(body), headers={**PROTOBUF, "content-encoding": "gzip"}
    )
    assert response.status_code == 200
    assert len(client.get("/api/runs").json()) == 1


def otlp_json_span(**overrides):
    span = {
        "traceId": "5b8aa5a2d2c872e8321cf37308d69df2",
        "spanId": "051581bf3cb55c13",
        "name": "chat gpt-4o-mini",
        "kind": 3,
        "startTimeUnixNano": "1700000000000000000",
        "endTimeUnixNano": "1700000000250000000",
        "attributes": [
            {"key": c.OPERATION, "value": {"stringValue": "chat"}},
            {"key": c.REQUEST_MODEL, "value": {"stringValue": "gpt-4o-mini"}},
            {"key": c.INPUT_TOKENS, "value": {"intValue": "1000000"}},
            {"key": c.OUTPUT_TOKENS, "value": {"intValue": "0"}},
            {"key": "tags", "value": {"arrayValue": {"values": [{"stringValue": "a"}]}}},
        ],
        "status": {"code": 2, "message": "boom"},
    }
    span.update(overrides)
    return span


def otlp_json(*spans):
    return {
        "resourceSpans": [
            {
                "resource": {"attributes": [{"key": "service.name", "value": {"stringValue": "js-agent"}}]},
                "scopeSpans": [{"spans": list(spans)}],
            }
        ]
    }


def test_ingest_otlp_json_with_hex_ids(client):
    response = client.post("/v1/traces", content=json.dumps(otlp_json(otlp_json_span())), headers=JSON)
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/json"

    detail = client.get("/api/runs/5b8aa5a2").json()
    [span] = detail["spans"]
    assert span["trace_id"] == "5b8aa5a2d2c872e8321cf37308d69df2"
    assert span["span_id"] == "051581bf3cb55c13"
    assert span["kind"] == "CLIENT"
    assert span["status"] == "ERROR"
    assert span["duration_ms"] == pytest.approx(250)
    assert span["attributes"]["tags"] == ["a"]
    assert detail["run"]["service"] == "js-agent"
    assert detail["run"]["cost_usd"] == pytest.approx(0.15)  # 1M input tokens of gpt-4o-mini


def test_invalid_spans_are_reported_as_partial_success(client):
    bad = otlp_json_span(spanId="abcd", name="bad id")
    response = client.post("/v1/traces", content=json.dumps(otlp_json(otlp_json_span(), bad)), headers=JSON)
    assert response.status_code == 200
    assert response.json()["partialSuccess"]["rejectedSpans"] == "1"
    assert len(client.get("/api/runs/5b8aa5a2").json()["spans"]) == 1


@pytest.mark.parametrize(
    ("body", "headers", "status"),
    [
        (b"not protobuf", PROTOBUF, 400),
        (b"{not json", JSON, 400),
        (b'{"resourceSpans": [{"scopeSpans": [{"spans": [{"traceId": "zz"}]}]}]}', JSON, 400),
        (b"plain", {"content-type": "text/plain"}, 415),
        (b"not gzip", {**PROTOBUF, "content-encoding": "gzip"}, 400),
    ],
)
def test_bad_requests_are_rejected(client, body, headers, status):
    assert client.post("/v1/traces", content=body, headers=headers).status_code == status


def test_run_detail_has_spans_and_agent_costs(client):
    body, trace_id = sdk_export()
    client.post("/v1/traces", content=body, headers=PROTOBUF)

    detail = client.get(f"/api/runs/{trace_id[:10]}").json()
    assert detail["run"]["trace_id"] == trace_id
    assert [s["name"] for s in detail["spans"]][0] == "run remote"
    agents = {a["agent"]: a for a in detail["agents"]}
    assert agents["worker"]["errors"] == 1
    assert agents["worker"]["input_tokens"] == 2_000
    assert agents["planner"]["llm_calls"] == 1


def test_unknown_run_is_404(client):
    assert client.get("/api/runs/does-not-exist").status_code == 404


def test_runs_limit_is_validated(client):
    assert client.get("/api/runs?limit=0").status_code == 422
