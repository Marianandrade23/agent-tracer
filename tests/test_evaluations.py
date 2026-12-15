"""Recording scores on spans and reading them back."""

from fastapi.testclient import TestClient

import agent_tracer
from agent_tracer import conventions as c
from agent_tracer.api import create_app
from agent_tracer.storage import TraceStore, build_row


def record(path, *, capture_content):
    agent_tracer.init(str(path), batch=False, set_global=False, capture_content=capture_content)
    with agent_tracer.run("answer") as answered:
        pass
    target = {c.EVAL_TARGET_TRACE: answered.trace_id, c.EVAL_CASE_ID: "q1"}
    with agent_tracer.run("eval") as scored, agent_tracer.agent("judge", attributes=target) as judge:
        judge.evaluation(
            "faithfulness",
            score=0.5,
            label="hallucination",
            explanation="1 of 2 claims supported",
            claims=[{"text": "Paris is in Spain", "verdict": "contradicted"}],
        )
    agent_tracer.shutdown()
    return answered.trace_id, scored.trace_id


def test_scores_are_found_from_the_eval_run_and_the_scored_run(tmp_path):
    answered, scored = record(tmp_path / "t.db", capture_content=True)
    store = TraceStore(tmp_path / "t.db")

    [result] = store.evaluations(answered)
    assert store.evaluations(scored) == [result]
    assert (result["metric"], result["score"], result["label"]) == ("faithfulness", 0.5, "hallucination")
    assert result["case_id"] == "q1"
    assert result["claims"][0]["verdict"] == "contradicted"
    assert store.evaluations("unknown") == []


def test_text_is_not_recorded_without_content_capture(tmp_path):
    answered, _ = record(tmp_path / "t.db", capture_content=False)
    [result] = TraceStore(tmp_path / "t.db").evaluations(answered)
    assert result["score"] == 0.5
    assert result["explanation"] is None
    assert result["claims"] == []
    assert b"Paris" not in (tmp_path / "t.db").read_bytes()


def test_api_returns_evaluations(tmp_path):
    answered, _ = record(tmp_path / "t.db", capture_content=True)
    detail = TestClient(create_app(str(tmp_path / "t.db"))).get(f"/api/runs/{answered}").json()
    assert detail["evaluations"][0]["metric"] == "faithfulness"


def test_malformed_claims_from_other_tools_are_ignored(tmp_path):
    store = TraceStore(tmp_path / "t.db")
    event = {"name": c.EVALUATION_EVENT, "time_ns": 1}
    event["attributes"] = {c.EVALUATION_NAME: "toxicity", c.EVAL_CLAIMS: "{not json"}
    store.insert_rows(
        [
            build_row(
                span_id="a" * 16,
                trace_id="b" * 32,
                parent_id=None,
                name="external",
                kind="INTERNAL",
                service=None,
                start_ns=1,
                end_ns=2,
                status="UNSET",
                attributes={},
                events=[event],
            )
        ]
    )
    [result] = store.evaluations("b" * 32)
    assert result["claims"] == []
    assert result["score"] is None
