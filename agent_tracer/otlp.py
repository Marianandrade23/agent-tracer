"""Decode OTLP/HTTP trace exports (protobuf or JSON) into database rows.

OTLP is the wire format every OpenTelemetry SDK speaks. Accepting it means any
agent, in any language or framework, can send traces to agent-tracer with a
standard exporter and no agent-tracer code.

Spec: https://opentelemetry.io/docs/specs/otlp/
"""

from __future__ import annotations

import base64
import json
from typing import Any

from google.protobuf import json_format
from google.protobuf.message import DecodeError
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.proto.common.v1.common_pb2 import AnyValue

from agent_tracer.storage import build_row

# OTLP enum values -> names used by the Python SDK (and stored in the database)
_KINDS = {1: "INTERNAL", 2: "SERVER", 3: "CLIENT", 4: "PRODUCER", 5: "CONSUMER"}
_STATUS = {0: "UNSET", 1: "OK", 2: "ERROR"}
_ID_FIELDS = ("traceId", "spanId", "parentSpanId")


class InvalidPayload(ValueError):
    """The request body is not a valid OTLP trace export."""


def parse_protobuf(body: bytes) -> ExportTraceServiceRequest:
    request = ExportTraceServiceRequest()
    try:
        request.ParseFromString(body)
    except DecodeError as exc:
        raise InvalidPayload(f"not a valid OTLP protobuf message: {exc}") from exc
    return request


def parse_json(body: bytes) -> ExportTraceServiceRequest:
    """Parse OTLP/JSON. Unlike protobuf's own JSON mapping, OTLP encodes ids as hex."""
    try:
        data = json.loads(body)
        for resource_spans in data.get("resourceSpans", []):
            for scope_spans in resource_spans.get("scopeSpans", []):
                for span in scope_spans.get("spans", []):
                    _hex_ids_to_base64(span)
                    for link in span.get("links", []):
                        _hex_ids_to_base64(link)
        return json_format.ParseDict(data, ExportTraceServiceRequest(), ignore_unknown_fields=True)
    except (ValueError, AttributeError, TypeError, json_format.ParseError) as exc:
        raise InvalidPayload(f"not a valid OTLP JSON message: {exc}") from exc


def _hex_ids_to_base64(obj: dict[str, Any]) -> None:
    for field in _ID_FIELDS:
        if obj.get(field):
            obj[field] = base64.b64encode(bytes.fromhex(obj[field])).decode()


def to_rows(request: ExportTraceServiceRequest) -> tuple[list[tuple[Any, ...]], int]:
    """Convert a request into database rows. Returns (rows, number of rejected spans)."""
    rows: list[tuple[Any, ...]] = []
    rejected = 0
    for resource_spans in request.resource_spans:
        service = _attributes(resource_spans.resource.attributes).get("service.name")
        for scope_spans in resource_spans.scope_spans:
            for span in scope_spans.spans:
                if len(span.trace_id) != 16 or len(span.span_id) != 8 or not span.start_time_unix_nano:
                    rejected += 1
                    continue
                rows.append(
                    build_row(
                        span_id=span.span_id.hex(),
                        trace_id=span.trace_id.hex(),
                        parent_id=span.parent_span_id.hex() or None,
                        name=span.name,
                        kind=_KINDS.get(span.kind, "INTERNAL"),
                        service=service,
                        start_ns=span.start_time_unix_nano,
                        end_ns=span.end_time_unix_nano or span.start_time_unix_nano,
                        status=_STATUS.get(span.status.code, "UNSET"),
                        attributes=_attributes(span.attributes),
                        events=[
                            {
                                "name": event.name,
                                "time_ns": event.time_unix_nano,
                                "attributes": _attributes(event.attributes),
                            }
                            for event in span.events
                        ],
                    )
                )
    return rows, rejected


def _attributes(key_values: Any) -> dict[str, Any]:
    return {kv.key: _value(kv.value) for kv in key_values}


def _value(value: AnyValue) -> Any:
    kind = value.WhichOneof("value")
    if kind == "array_value":
        return [_value(v) for v in value.array_value.values]
    if kind == "kvlist_value":
        return {kv.key: _value(kv.value) for kv in value.kvlist_value.values}
    if kind == "bytes_value":
        return value.bytes_value.hex()
    return getattr(value, kind) if kind else None
