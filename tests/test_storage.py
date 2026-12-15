import pytest

import agent_tracer
from agent_tracer import conventions as c
from agent_tracer.storage import NO_AGENT, TraceStore, build_row


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "traces.db"
    agent_tracer.init(str(path), service_name="test-app", batch=False, set_global=False, capture_content=True)
    yield path
    agent_tracer.shutdown()


def multi_agent_run():
    with agent_tracer.run("research") as run:
        with agent_tracer.agent("planner"), agent_tracer.llm("gpt-4o-mini") as call:
            call.usage(1_000, 200)
        with agent_tracer.agent("researcher"):
            with agent_tracer.tool("web_search"):
                pass
            with agent_tracer.llm("gpt-4o") as call:
                call.usage(4_000, 500)
            with agent_tracer.agent("fact_checker"), agent_tracer.llm("gpt-4o-mini") as call:
                call.usage(2_000, 100)
    return run.trace_id


def test_run_totals(db):
    trace_id = multi_agent_run()
    [run] = TraceStore(db).runs()

    assert run["trace_id"] == trace_id
    assert run["name"] == "run research"
    assert run["service"] == "test-app"
    assert run["llm_calls"] == 3
    assert run["tool_calls"] == 1
    assert run["input_tokens"] == 7_000
    assert run["output_tokens"] == 800
    assert run["errors"] == 0
    assert run["unpriced_calls"] == 0
    # 3,000 in / 300 out on gpt-4o-mini + 4,000 in / 500 out on gpt-4o
    expected = (3_000 * 0.15 + 300 * 0.60 + 4_000 * 2.50 + 500 * 10.00) / 1_000_000
    assert run["cost_usd"] == pytest.approx(expected)
    assert run["duration_ms"] >= 0


def test_breakdown_charges_each_call_to_nearest_agent(db):
    trace_id = multi_agent_run()
    rows = {r["agent"]: r for r in TraceStore(db).breakdown(trace_id)}

    assert set(rows) == {"planner", "researcher", "fact_checker"}
    assert rows["researcher"]["input_tokens"] == 4_000  # not including fact_checker's 2,000
    assert rows["researcher"]["tool_calls"] == 1
    assert rows["fact_checker"]["input_tokens"] == 2_000
    assert rows["planner"]["llm_calls"] == 1
    # Most expensive agent first
    assert TraceStore(db).breakdown(trace_id)[0]["agent"] == "researcher"


def test_tokens_on_agent_spans_are_not_double_counted(db):
    with agent_tracer.run("r") as run, agent_tracer.agent("a") as agent:
        agent.usage(999, 999)  # some frameworks report totals on the agent span too
        with agent_tracer.llm("gpt-4o-mini") as call:
            call.usage(10, 5)

    [summary] = TraceStore(db).runs()
    assert summary["input_tokens"] == 10
    assert summary["output_tokens"] == 5
    assert TraceStore(db).breakdown(run.trace_id)[0]["input_tokens"] == 10


def test_unknown_model_is_reported_as_unpriced(db):
    with agent_tracer.run("r") as run, agent_tracer.llm("my-local-llama") as call:
        call.usage(100, 100)

    [summary] = TraceStore(db).runs()
    assert summary["unpriced_calls"] == 1
    assert summary["cost_usd"] is None
    assert TraceStore(db).breakdown(run.trace_id)[0]["agent"] == NO_AGENT


def test_explicit_cost_overrides_price_table(db):
    with agent_tracer.run("r"), agent_tracer.llm("gpt-4o") as call:
        call.usage(100, 100).cost(0.5)

    assert TraceStore(db).runs()[0]["cost_usd"] == pytest.approx(0.5)


def test_errors_are_stored_with_exception_event(db):
    with pytest.raises(ValueError), agent_tracer.run("r") as run, agent_tracer.tool("parse"):
        raise ValueError("bad json")

    store = TraceStore(db)
    assert store.runs()[0]["errors"] == 1
    failed = next(s for s in store.spans(run.trace_id) if s["name"] == "execute_tool parse")
    assert failed["status"] == "ERROR"
    assert failed["error_type"] == "ValueError"
    assert failed["events"][0]["name"] == "exception"


def test_errors_are_counted_where_they_started(db):
    with agent_tracer.run("r") as run:
        with agent_tracer.agent("retrier"):
            # A tool fails, the agent catches it and retries successfully.
            with pytest.raises(TimeoutError), agent_tracer.tool("flaky"):
                raise TimeoutError
            with agent_tracer.tool("flaky"):
                pass
        with pytest.raises(RuntimeError), agent_tracer.agent("broken"):
            raise RuntimeError("agent itself failed")

    store = TraceStore(db)
    assert store.runs()[0]["errors"] == 2
    rows = {r["agent"]: r for r in store.breakdown(run.trace_id)}
    assert rows["retrier"]["errors"] == 1
    assert rows["retrier"]["tool_calls"] == 2
    assert rows["broken"]["errors"] == 1


def test_spans_keep_attributes_and_parent_links(db):
    with agent_tracer.run("r") as run, agent_tracer.agent("a"), agent_tracer.llm("gpt-4o-mini") as call:
        call.input([{"role": "user", "content": "hi"}])

    spans = TraceStore(db).spans(run.trace_id)
    assert [s["name"] for s in spans] == ["run r", "invoke_agent a", "chat gpt-4o-mini"]
    assert spans[1]["parent_id"] == spans[0]["span_id"]
    assert spans[2]["parent_id"] == spans[1]["span_id"]
    assert '"hi"' in spans[2]["attributes"][c.INPUT_MESSAGES]


def test_find_trace_by_unique_prefix(db):
    first = multi_agent_run()
    second = multi_agent_run()
    store = TraceStore(db)

    assert store.find_trace(first[:12]) == first
    assert store.find_trace(second) == second
    assert store.find_trace("") is None  # ambiguous
    assert store.find_trace("zzzz") is None


def test_parents_come_before_children_even_with_identical_timestamps(tmp_path):
    store = TraceStore(tmp_path / "tree.db")

    def row(span_id, parent_id, end_ns):
        return build_row(
            span_id=span_id,
            trace_id="t" * 32,
            parent_id=parent_id,
            name=span_id,
            kind="INTERNAL",
            service=None,
            start_ns=1_000,  # same start for every span, like on a coarse clock
            end_ns=end_ns,
            status="UNSET",
            attributes={},
            events=[],
        )

    # Inserted children-first, the way OpenTelemetry exports finished spans
    store.insert_rows(
        [row("grandchild", "child", 1_000), row("child", "root", 1_000), row("root", None, 1_000)]
    )
    store.insert_rows([row("sibling", "root", 1_000)])

    assert [s["span_id"] for s in store.spans("t" * 32)] == ["root", "child", "grandchild", "sibling"]


def test_runs_are_newest_first(db):
    first = multi_agent_run()
    second = multi_agent_run()
    assert [r["trace_id"] for r in TraceStore(db).runs()] == [second, first]


def test_run_without_any_operation_counts_zero_tools(db):
    with agent_tracer.run("empty"):
        pass
    [run] = TraceStore(db).runs()
    assert run["tool_calls"] == 0
