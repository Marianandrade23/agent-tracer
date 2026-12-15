"""Wrap agents, LLM calls and tools in OpenTelemetry spans.

    import agent_tracer

    agent_tracer.init("agent_tracer.db")

    with agent_tracer.run("answer-question"):
        with agent_tracer.agent("researcher"):
            with agent_tracer.llm("gpt-4o-mini", provider="openai") as call:
                reply = client.chat.completions.create(...)
                call.usage(reply.usage.prompt_tokens, reply.usage.completion_tokens)

Every helper is also a decorator: ``@agent_tracer.tool("web_search")``.

If ``init()`` was never called, spans go to whatever global OpenTelemetry provider
is configured (or nowhere), so instrumented code never breaks because of tracing.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor, SpanExporter
from opentelemetry.trace import Span, SpanKind, Status, StatusCode

from agent_tracer import conventions as c

MAX_CONTENT_CHARS = 16_000
_TRACER_NAME = "agent_tracer"


@dataclass
class _Config:
    provider: TracerProvider
    tracer: trace.Tracer
    capture_content: bool


_config: _Config | None = None


def init(
    db_path: str | None = "agent_tracer.db",
    *,
    service_name: str = "agent",
    capture_content: bool = False,
    exporters: Sequence[SpanExporter] = (),
    batch: bool = True,
    set_global: bool = True,
) -> TracerProvider:
    """Start recording spans.

    Args:
        db_path: SQLite file to store spans in, or None to skip local storage.
        service_name: Name of the application, stored on every span.
        capture_content: Also record prompts, completions and tool arguments.
            Off by default because they may contain personal data.
        exporters: Extra OpenTelemetry exporters, e.g. an OTLP exporter for Jaeger.
        batch: Export in the background (production). False exports each span
            immediately, which is useful in tests and short scripts.
        set_global: Register as the global OpenTelemetry provider, so other
            instrumentation libraries send their spans to agent-tracer too.
    """
    global _config
    shutdown()
    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    processor = BatchSpanProcessor if batch else SimpleSpanProcessor
    all_exporters = list(exporters)
    if db_path is not None:
        from agent_tracer.storage import SQLiteSpanExporter

        all_exporters.insert(0, SQLiteSpanExporter(db_path))
    for exporter in all_exporters:
        provider.add_span_processor(processor(exporter))
    if set_global:
        trace.set_tracer_provider(provider)
    _config = _Config(provider, provider.get_tracer(_TRACER_NAME), capture_content)
    return provider


def flush(timeout_millis: int = 30_000) -> bool:
    """Export all finished spans now. Call before a short script exits."""
    return _config.provider.force_flush(timeout_millis) if _config else True


def shutdown() -> None:
    """Flush and stop the provider created by ``init()``."""
    global _config
    if _config is not None:
        _config.provider.shutdown()
        _config = None


def _tracer() -> trace.Tracer:
    return _config.tracer if _config else trace.get_tracer(_TRACER_NAME)


def _capture_content() -> bool:
    return bool(_config and _config.capture_content)


def _to_text(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, default=str, ensure_ascii=False)
    if len(text) > MAX_CONTENT_CHARS:
        text = text[:MAX_CONTENT_CHARS] + "...[truncated]"
    return text


class SpanHandle:
    """Yielded by every helper. Use it to attach data to the current span."""

    def __init__(self, span: Span, input_key: str | None = None, output_key: str | None = None) -> None:
        self.span = span
        self._input_key = input_key
        self._output_key = output_key

    @property
    def trace_id(self) -> str:
        """Id of the whole run (32 hex characters), as stored and shown by agent-tracer."""
        return format(self.span.get_span_context().trace_id, "032x")

    def set(self, key: str, value: Any) -> SpanHandle:
        """Set any attribute. None values are ignored."""
        if value is not None:
            self.span.set_attribute(key, value)
        return self

    def usage(self, input_tokens: int | None = None, output_tokens: int | None = None) -> SpanHandle:
        """Record token usage reported by the model provider."""
        return self.set(c.INPUT_TOKENS, input_tokens).set(c.OUTPUT_TOKENS, output_tokens)

    def response_model(self, model: str) -> SpanHandle:
        """The exact model that answered, e.g. ``gpt-4o-mini-2024-07-18``."""
        return self.set(c.RESPONSE_MODEL, model)

    def cost(self, usd: float) -> SpanHandle:
        """Set the cost directly, instead of computing it from the price table."""
        return self.set(c.COST_USD, float(usd))

    def input(self, value: Any) -> SpanHandle:
        """Record the prompt or tool arguments (only when content capture is on)."""
        if self._input_key and _capture_content():
            self.span.set_attribute(self._input_key, _to_text(value))
        return self

    def output(self, value: Any) -> SpanHandle:
        """Record the completion or tool result (only when content capture is on)."""
        if self._output_key and _capture_content():
            self.span.set_attribute(self._output_key, _to_text(value))
        return self

    def evaluation(
        self,
        name: str,
        *,
        score: float | None = None,
        label: str | None = None,
        explanation: str | None = None,
        claims: Sequence[Mapping[str, Any]] = (),
    ) -> SpanHandle:
        """Record a quality score, from an LLM judge, a person or plain code.

        The explanation and claims quote the answer being scored, so like prompts
        they are only recorded when content capture is on.
        """
        attributes: dict[str, Any] = {c.EVALUATION_NAME: name}
        if score is not None:
            attributes[c.EVALUATION_SCORE] = float(score)
        if label is not None:
            attributes[c.EVALUATION_LABEL] = label
        if _capture_content():
            if explanation:
                attributes[c.EVALUATION_EXPLANATION] = _to_text(explanation)
            if claims:
                # Not truncated: cutting JSON in half would make it unreadable.
                attributes[c.EVAL_CLAIMS] = json.dumps(list(claims), ensure_ascii=False)
        self.span.add_event(c.EVALUATION_EVENT, attributes)
        return self


@contextmanager
def _span(
    name: str,
    *,
    kind: SpanKind,
    attributes: Mapping[str, Any],
    input_key: str | None = None,
    output_key: str | None = None,
) -> Iterator[SpanHandle]:
    attrs = {key: value for key, value in attributes.items() if value is not None}
    with _tracer().start_as_current_span(
        name, kind=kind, attributes=attrs, record_exception=False, set_status_on_exception=False
    ) as span:
        try:
            yield SpanHandle(span, input_key, output_key)
        except Exception as exc:
            span.set_attribute(c.ERROR_TYPE, type(exc).__qualname__)
            span.record_exception(exc)
            span.set_status(Status(StatusCode.ERROR, str(exc)[:500]))
            raise


def run(name: str, *, attributes: Mapping[str, Any] | None = None) -> AbstractContextManager[SpanHandle]:
    """One end-to-end execution, e.g. answering one user question. Becomes the root span."""
    return _span(
        f"run {name}",
        kind=SpanKind.INTERNAL,
        attributes={c.RUN_NAME: name, **(attributes or {})},
    )


def agent(
    name: str,
    *,
    agent_id: str | None = None,
    conversation_id: str | None = None,
    attributes: Mapping[str, Any] | None = None,
) -> AbstractContextManager[SpanHandle]:
    """One invocation of an agent. LLM calls and tools inside it are charged to it."""
    return _span(
        f"{c.OP_AGENT} {name}",
        kind=SpanKind.INTERNAL,
        attributes={
            c.OPERATION: c.OP_AGENT,
            c.AGENT_NAME: name,
            c.AGENT_ID: agent_id,
            c.CONVERSATION_ID: conversation_id,
            **(attributes or {}),
        },
        input_key=c.INPUT_MESSAGES,
        output_key=c.OUTPUT_MESSAGES,
    )


def llm(
    model: str,
    *,
    provider: str | None = None,
    operation: str = c.OP_CHAT,
    attributes: Mapping[str, Any] | None = None,
) -> AbstractContextManager[SpanHandle]:
    """One request to a model. Record tokens with ``handle.usage(...)``."""
    return _span(
        f"{operation} {model}",
        kind=SpanKind.CLIENT,
        attributes={
            c.OPERATION: operation,
            c.REQUEST_MODEL: model,
            c.PROVIDER: provider,
            **(attributes or {}),
        },
        input_key=c.INPUT_MESSAGES,
        output_key=c.OUTPUT_MESSAGES,
    )


def tool(
    name: str,
    *,
    call_id: str | None = None,
    attributes: Mapping[str, Any] | None = None,
) -> AbstractContextManager[SpanHandle]:
    """One tool execution (search, database query, API call, ...)."""
    return _span(
        f"{c.OP_TOOL} {name}",
        kind=SpanKind.INTERNAL,
        attributes={
            c.OPERATION: c.OP_TOOL,
            c.TOOL_NAME: name,
            c.TOOL_CALL_ID: call_id,
            **(attributes or {}),
        },
        input_key=c.TOOL_ARGUMENTS,
        output_key=c.TOOL_RESULT,
    )
