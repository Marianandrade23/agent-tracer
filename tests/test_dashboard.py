from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import agent_tracer
from agent_tracer.api import create_app
from agent_tracer.dashboard import charts
from agent_tracer.dashboard.data import (
    ApiSource,
    LocalSource,
    claims_frame,
    content_of,
    kpis,
    runs_frame,
    scores_frame,
    span_category,
    waterfall_frame,
)

APP = Path(agent_tracer.__file__).parent / "dashboard" / "app.py"


def record_runs(path, count=3):
    agent_tracer.init(
        str(path), service_name="dash-test", batch=False, set_global=False, capture_content=True
    )
    ids = []
    for i in range(count):
        with agent_tracer.run(f"job-{i}") as run:
            with agent_tracer.agent("planner"), agent_tracer.llm("gpt-4o-mini") as call:
                call.input([{"role": "user", "content": "plan it"}]).usage(1_000, 100)
            with agent_tracer.agent("worker"):
                if i == 0:
                    with pytest.raises(TimeoutError), agent_tracer.tool("search"):
                        raise TimeoutError("slow")
                with agent_tracer.llm("gpt-4o") as call:
                    call.usage(2_000, 200)
        ids.append(run.trace_id)
    agent_tracer.shutdown()
    return ids


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "dash.db"
    ids = record_runs(path)
    return str(path), ids


def test_runs_frame_and_kpis(db):
    path, ids = db
    df = runs_frame(LocalSource(path).runs(100))
    assert list(df["trace_id"]) == ids[::-1]  # newest first
    assert set(df["tokens"]) == {3_300}
    numbers = kpis(df)
    assert numbers["runs"] == 3
    assert numbers["error_rate"] == pytest.approx(1 / 3)
    assert numbers["cost_usd"] == pytest.approx(3 * (1_000 * 0.15 + 100 * 0.6 + 2_000 * 2.5 + 200 * 10) / 1e6)
    assert numbers["p50_s"] <= numbers["p95_s"]


def test_kpis_of_no_runs():
    assert kpis(runs_frame([]))["runs"] == 0


def test_waterfall_rows_are_nested_and_typed(db):
    path, ids = db
    detail = LocalSource(path).run_detail(ids[0])
    df = waterfall_frame(detail["spans"])

    assert list(df["category"]) == ["Run", "Agent", "LLM call", "Agent", "Tool", "LLM call"]
    assert list(df["depth"]) == [0, 1, 2, 1, 2, 2]
    assert df.loc[0, "offset_ms"] == 0
    assert (df["offset_ms"] >= 0).all()
    assert df["error"].tolist() == [False, False, False, False, True, False]
    assert df.loc[4, "error_type"] == "TimeoutError"
    assert df.loc[2, "label"].startswith(" " * 6)


def test_span_category_for_unknown_spans():
    assert span_category({"operation": None, "model": None, "attributes": {}}) == "Other"


def test_content_of_returns_captured_prompt(db):
    path, ids = db
    spans = LocalSource(path).run_detail(ids[0])["spans"]
    llm = next(s for s in spans if s["name"] == "chat gpt-4o-mini")
    assert "plan it" in content_of(llm)["Input"]
    assert content_of({"attributes": {}}) == {}


def test_api_source_matches_local_source(db, tmp_path):
    path, ids = db
    api = ApiSource("http://testserver", client=TestClient(create_app(path)))
    local = LocalSource(path)
    assert api.runs(10) == local.runs(10)
    assert api.run_detail(ids[1])["agents"] == local.run_detail(ids[1])["agents"]
    assert api.run_detail("missing") is None


def test_charts_build_for_both_themes(db):
    path, ids = db
    detail = LocalSource(path).run_detail(ids[0])
    df = runs_frame(LocalSource(path).runs(10))
    for theme in (charts.LIGHT, charts.DARK):
        timeline = charts.waterfall(waterfall_frame(detail["spans"]), theme)
        legend = {t.name for t in timeline.data if t.showlegend is not False}
        assert legend == {"Run", "Agent", "LLM call", "Tool"}
        [error_layer] = [t for t in timeline.data if t.name == "Error"]
        assert list(error_layer.text) == ["⚠ error TimeoutError"]
        assert charts.cost_by_agent(detail["agents"], theme).data[0].orientation == "h"
        assert len(charts.over_time(df, "cost_usd", theme, "$.4f").data[0].x) == 3


def test_dashboard_app_renders(db, monkeypatch):
    from streamlit.testing.v1 import AppTest

    path, ids = db
    monkeypatch.setenv("AGENT_TRACER_DB", path)
    monkeypatch.delenv("AGENT_TRACER_API", raising=False)
    app = AppTest.from_file(str(APP), default_timeout=60).run()

    assert not app.exception
    metrics = {m.label: m.value for m in app.metric}
    assert metrics["Runs"] == "3"
    assert metrics["Runs with errors"] == "33%"
    # The newest run is selected by default
    assert any(ids[-1] in caption.value for caption in app.caption)


def test_dashboard_app_empty_state(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("AGENT_TRACER_DB", str(tmp_path / "empty.db"))
    monkeypatch.delenv("AGENT_TRACER_API", raising=False)
    app = AppTest.from_file(str(APP), default_timeout=60).run()

    assert not app.exception
    assert "No runs yet" in app.info[0].value


def test_dashboard_shows_scores_and_puts_problem_claims_first(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    path = str(tmp_path / "scores.db")
    agent_tracer.init(path, batch=False, set_global=False, capture_content=True)
    with agent_tracer.run("eval") as run, agent_tracer.agent("judge") as judge:
        claims = [
            {"text": "fine", "verdict": "supported", "quote": "invented", "quote_found": False},
            {"text": "wrong", "verdict": "contradicted", "quote": "real", "quote_found": True},
        ]
        judge.evaluation("faithfulness", score=0.5, claims=claims)
        judge.evaluation("context_recall", label="not_applicable")
    agent_tracer.shutdown()

    evaluations = LocalSource(path).run_detail(run.trace_id)["evaluations"]
    assert scores_frame(evaluations)["score"].isna().tolist() == [False, True]
    frame = claims_frame(evaluations)
    assert frame["claim"].tolist() == ["wrong", "fine"]
    assert frame["quote_found"].tolist() == ["yes", "NO"]

    monkeypatch.setenv("AGENT_TRACER_DB", path)
    monkeypatch.delenv("AGENT_TRACER_API", raising=False)
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not app.exception
    assert any("Scores" in m.value for m in app.markdown)
