import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind, StatusCode

import agent_tracer
from agent_tracer import conventions as c


@pytest.fixture
def spans():
    exporter = InMemorySpanExporter()
    yield (
        exporter,
        lambda capture=False: agent_tracer.init(
            None, exporters=[exporter], batch=False, set_global=False, capture_content=capture
        ),
    )
    agent_tracer.shutdown()


def by_name(exporter):
    return {s.name: s for s in exporter.get_finished_spans()}


def test_spans_use_genai_conventions(spans):
    exporter, start = spans
    start()
    with agent_tracer.run("qa"), agent_tracer.agent("researcher", agent_id="r-1"):
        with agent_tracer.llm("gpt-4o-mini", provider="openai") as call:
            call.usage(120, 30).response_model("gpt-4o-mini-2024-07-18")
        with agent_tracer.tool("web_search", call_id="call_1"):
            pass

    found = by_name(exporter)
    assert set(found) == {"run qa", "invoke_agent researcher", "chat gpt-4o-mini", "execute_tool web_search"}

    llm_span = found["chat gpt-4o-mini"]
    assert llm_span.kind == SpanKind.CLIENT
    assert llm_span.attributes[c.OPERATION] == "chat"
    assert llm_span.attributes[c.PROVIDER] == "openai"
    assert llm_span.attributes[c.REQUEST_MODEL] == "gpt-4o-mini"
    assert llm_span.attributes[c.RESPONSE_MODEL] == "gpt-4o-mini-2024-07-18"
    assert llm_span.attributes[c.INPUT_TOKENS] == 120
    assert llm_span.attributes[c.OUTPUT_TOKENS] == 30

    agent_span = found["invoke_agent researcher"]
    assert agent_span.attributes[c.AGENT_NAME] == "researcher"
    assert agent_span.attributes[c.AGENT_ID] == "r-1"
    assert found["execute_tool web_search"].attributes[c.TOOL_CALL_ID] == "call_1"
    assert found["run qa"].attributes[c.RUN_NAME] == "qa"


def test_spans_nest_into_one_trace(spans):
    exporter, start = spans
    start()
    with agent_tracer.run("qa") as run, agent_tracer.agent("a"), agent_tracer.llm("m"):
        pass

    found = by_name(exporter)
    root, agent, llm = found["run qa"], found["invoke_agent a"], found["chat m"]
    assert root.parent is None
    assert agent.parent.span_id == root.context.span_id
    assert llm.parent.span_id == agent.context.span_id
    assert {s.context.trace_id for s in found.values()} == {root.context.trace_id}
    assert run.trace_id == format(root.context.trace_id, "032x")


def test_errors_are_recorded_and_reraised(spans):
    exporter, start = spans
    start()
    with pytest.raises(TimeoutError), agent_tracer.tool("slow_api"):
        raise TimeoutError("took too long")

    span = by_name(exporter)["execute_tool slow_api"]
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes[c.ERROR_TYPE] == "TimeoutError"
    assert span.events[0].name == "exception"


def test_content_is_not_captured_by_default(spans):
    exporter, start = spans
    start()
    with agent_tracer.llm("m") as call:
        call.input([{"role": "user", "content": "my secret"}]).output("answer")

    attrs = by_name(exporter)["chat m"].attributes
    assert c.INPUT_MESSAGES not in attrs
    assert c.OUTPUT_MESSAGES not in attrs


def test_content_is_captured_when_enabled(spans):
    exporter, start = spans
    start(capture=True)
    with agent_tracer.llm("m") as call:
        call.input([{"role": "user", "content": "hi"}]).output("hello")
    with agent_tracer.tool("search") as t:
        t.input({"q": "otel"}).output(["result"])

    found = by_name(exporter)
    assert '"content": "hi"' in found["chat m"].attributes[c.INPUT_MESSAGES]
    assert found["chat m"].attributes[c.OUTPUT_MESSAGES] == "hello"
    assert found["execute_tool search"].attributes[c.TOOL_ARGUMENTS] == '{"q": "otel"}'


def test_long_content_is_truncated(spans):
    exporter, start = spans
    start(capture=True)
    with agent_tracer.llm("m") as call:
        call.output("x" * 20_000)

    text = by_name(exporter)["chat m"].attributes[c.OUTPUT_MESSAGES]
    assert text.endswith("[truncated]")
    assert len(text) < 16_100


def test_helpers_work_as_decorators(spans):
    exporter, start = spans
    start()

    @agent_tracer.tool("add")
    def add(a, b):
        return a + b

    assert add(1, 2) == 3
    assert add(3, 4) == 7
    assert [s.name for s in exporter.get_finished_spans()] == ["execute_tool add"] * 2


def test_works_without_init():
    agent_tracer.shutdown()
    with agent_tracer.agent("a") as handle, agent_tracer.llm("m") as call:
        call.usage(1, 2)
    assert handle.span is not None
