import json
from pathlib import Path

import httpx
import pytest
from judge_stub import FakeEndpoint, relevance, verdict

import agent_tracer
from agent_tracer import evals
from agent_tracer.cli import main
from agent_tracer.evals import Case, JudgeUnavailable, evaluate, load_cases
from agent_tracer.storage import TraceStore

TARGET = "ab" * 16
SAMPLE = Path(__file__).parent.parent / "examples" / "rag_cases.jsonl"


def make_case(case_id, **changes):
    return Case(**{"id": case_id, "question": "q", "answer": "a", "contexts": ["blue sky"], **changes})


def test_mean_ignores_failed_and_not_applicable_cases():
    endpoint = FakeEndpoint(relevance(True), "junk", relevance(True, False))
    cases = [make_case("1"), make_case("2"), make_case("3")]
    report = evaluate(endpoint.judge(attempts=1), cases, ["answer_relevance", "context_recall"])

    assert report.errors == 1
    assert report.summary()["answer_relevance"] == {
        "mean": 0.75,
        "scored": 2,
        "not_applicable": 0,
        "errors": 1,
    }
    assert report.summary()["context_recall"]["mean"] is None
    assert report.summary()["context_recall"]["not_applicable"] == 3


def test_results_are_linked_to_the_run_that_was_scored(tmp_path):
    agent_tracer.init(str(tmp_path / "t.db"), batch=False, set_global=False)
    endpoint = FakeEndpoint({"claims": ["a"]}, verdict("supported", "blue sky"))
    report = evaluate(endpoint.judge(), [make_case("q1", trace_id=TARGET)], ["faithfulness"])
    agent_tracer.shutdown()

    store = TraceStore(tmp_path / "t.db")
    [score] = store.evaluations(TARGET)
    assert score["score"] == 1
    assert score["eval_trace_id"] == report.trace_id
    [cost] = store.breakdown(report.trace_id)
    assert cost["agent"] == "faithfulness judge"
    assert cost["llm_calls"] == 2


def test_dead_judge_stops_the_evaluation():
    endpoint = FakeEndpoint(httpx.Response(401))
    with pytest.raises(JudgeUnavailable):
        evaluate(endpoint.judge(), [make_case("1"), make_case("2")], ["answer_relevance"])
    assert len(endpoint.requests) == 1


def test_sample_cases_are_valid():
    assert len(load_cases(SAMPLE)) == 5


@pytest.mark.parametrize(
    ("second_line", "message"),
    [
        ("{oops", "line 2"),
        ('{"id": "2", "question": "q", "answer": "a"}', "line 2: contexts"),
        ('{"id": "1", "question": "q", "answer": "a", "contexts": []}', "used twice"),
    ],
)
def test_bad_line_is_named(tmp_path, second_line, message):
    path = tmp_path / "cases.jsonl"
    path.write_text('{"id": "1", "question": "q", "answer": "a", "contexts": []}\n' + second_line)
    with pytest.raises(ValueError, match=message):
        load_cases(path)


@pytest.fixture
def cli_eval(tmp_path, monkeypatch):
    cases = tmp_path / "cases.jsonl"
    cases.write_text(make_case("q1").model_dump_json(), encoding="utf-8")

    def run(endpoint, *extra):
        monkeypatch.setattr(evals, "Judge", lambda model, **_: endpoint.judge(attempts=1))
        db = str(tmp_path / "t.db")
        return main(["--db", db, "eval", str(cases), "--model", "m", *extra]), db

    return run


def test_cli_prints_problems_and_writes_the_report(cli_eval, tmp_path, capsys):
    endpoint = FakeEndpoint(
        {"claims": ["sky is red", "sky is blue"]},
        verdict("contradicted", "blue sky"),
        verdict("supported", "made up"),
    )
    output = tmp_path / "report.json"
    code, db = cli_eval(endpoint, "--metrics", "faithfulness", "--output", str(output))

    assert code == 0
    out = capsys.readouterr().out
    assert "q1: faithfulness 0.50" in out
    assert "contradicted: sky is red" in out
    assert 'not in the documents: "made up"' in out
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["summary"]["faithfulness"]["mean"] == 0.5
    assert b"sky is red" not in Path(db).read_bytes()  # only stored with --capture-content

    assert main(["--db", db, "show", report["trace_id"]]) == 0
    assert "hallucination" in capsys.readouterr().out


def test_cli_fails_when_some_answers_could_not_be_judged(cli_eval, capsys):
    code, _ = cli_eval(FakeEndpoint("junk"), "--metrics", "answer_relevance")
    assert code == 1
    assert "answer_relevance ERROR" in capsys.readouterr().out


def test_cli_rejects_bad_input_before_calling_the_judge(cli_eval, capsys):
    endpoint = FakeEndpoint()
    assert cli_eval(endpoint, "--metrics", "vibes")[0] == 2
    assert cli_eval(endpoint, "--output", "missing-folder/report.json")[0] == 2
    assert endpoint.requests == []
    err = capsys.readouterr().err
    assert "Unknown metric vibes" in err
    assert "doesn't exist" in err


def test_cli_report_includes_the_agent_runs_behind_the_answers(tmp_path, monkeypatch):
    db = str(tmp_path / "t.db")
    agent_tracer.init(db, service_name="bot", batch=False, set_global=False)
    with agent_tracer.run("answer q1") as run, agent_tracer.llm("gpt-4o-mini") as call:
        call.usage(1_000, 200)
    agent_tracer.shutdown()
    cases = tmp_path / "cases.jsonl"
    cases.write_text(make_case("q1", trace_id=run.trace_id).model_dump_json(), encoding="utf-8")
    endpoint = FakeEndpoint(relevance(True))
    monkeypatch.setattr(evals, "Judge", lambda model, **_: endpoint.judge(attempts=1))
    output = tmp_path / "report.json"

    args = ["--db", db, "eval", str(cases), "--model", "m", "--metrics", "answer_relevance"]
    assert main([*args, "--output", str(output)]) == 0

    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["agent"]["runs"] == 1
    assert report["agent"]["tokens_per_answer"] == 1_200
    assert report["agent"]["cost_usd"] > 0
    # The judge's own calls are reported apart from the agent's.
    assert report["judging"]["llm_calls"] == 1
    assert report["judging"]["input_tokens"] == 100


def test_cli_report_has_no_agent_block_when_answers_name_no_run(cli_eval, tmp_path):
    output = tmp_path / "report.json"
    code, _ = cli_eval(
        FakeEndpoint(relevance(True)), "--metrics", "answer_relevance", "--output", str(output)
    )
    assert code == 0
    assert json.loads(output.read_text(encoding="utf-8"))["agent"] is None
