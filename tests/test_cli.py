import pytest

import agent_tracer
from agent_tracer.cli import main


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "traces.db"
    agent_tracer.init(str(path), service_name="cli-test", batch=False, set_global=False)
    with agent_tracer.run("support-ticket") as run:
        with agent_tracer.agent("triage"), agent_tracer.llm("gpt-4o-mini") as call:
            call.usage(1_000, 100)
        with agent_tracer.agent("resolver"):
            with pytest.raises(TimeoutError), agent_tracer.tool("crm_lookup"):
                raise TimeoutError
            with agent_tracer.llm("custom-model") as call:
                call.usage(50, 50)
    agent_tracer.shutdown()
    return str(path), run.trace_id


def test_runs_lists_totals(db, capsys):
    path, trace_id = db
    assert main(["--db", path, "runs"]) == 0
    out = capsys.readouterr().out
    assert trace_id[:12] in out
    assert "run support-ticket" in out
    assert "1,050/150" in out
    assert "(+1 unpriced)" in out


def test_show_prints_tree_and_agent_costs(db, capsys):
    path, trace_id = db
    assert main(["--db", path, "show", trace_id[:8]]) == 0
    out = capsys.readouterr().out
    assert "    chat gpt-4o-mini [1,000/100 tok]" in out  # nested two levels deep
    assert "execute_tool crm_lookup ERROR TimeoutError" in out
    assert "Cost by agent" in out
    assert "triage" in out
    assert "resolver" in out


def test_show_unknown_run_fails(db, capsys):
    path, _ = db
    assert main(["--db", path, "show", "nope"]) == 1
    assert "No single run matches" in capsys.readouterr().err


def test_missing_database_fails(tmp_path, capsys):
    assert main(["--db", str(tmp_path / "missing.db"), "runs"]) == 1
    assert "No trace database" in capsys.readouterr().err
