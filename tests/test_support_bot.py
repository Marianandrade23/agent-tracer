"""The demo bot the quality gate watches, run against a fake endpoint."""

import importlib.util
import json
from pathlib import Path

import httpx

from agent_tracer.evals import load_cases
from agent_tracer.gate import agent_stats
from agent_tracer.storage import TraceStore

BOT = Path(__file__).parent.parent / "examples" / "gate" / "support_bot.py"
spec = importlib.util.spec_from_file_location("support_bot", BOT)
support_bot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(support_bot)


def fake_model(fail_on=None):
    def reply(request):
        question = json.loads(request.content)["messages"][1]["content"]
        if fail_on and fail_on in question:
            return httpx.Response(500, text="model crashed")
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "Answer."}}], "usage": {"prompt_tokens": 90}}
        )

    return httpx.Client(transport=httpx.MockTransport(reply))


def run_bot(tmp_path, client):
    db, output = str(tmp_path / "bot.db"), tmp_path / "answers.jsonl"
    args = ["--model", "m", "--base-url", "http://fake/v1", "--db", db, "--output", str(output)]
    return support_bot.main(args, client=client), db, output


def test_search_finds_the_matching_article():
    articles = support_bot.load_articles(BOT.parent / "help_center.md")
    assert len(articles) == 5
    found = support_bot.search(articles, "Does the warranty cover a cracked laptop screen?")
    assert found[0].startswith("Warranty")


def test_answers_are_ready_for_eval_and_linked_to_their_runs(tmp_path):
    code, db, output = run_bot(tmp_path, fake_model())
    assert code == 0
    cases = load_cases(output)  # the eval accepts the file as it is
    assert len(cases) == 7
    assert all(case.contexts and case.reference for case in cases)

    stats = agent_stats(TraceStore(db), [case.trace_id for case in cases])
    assert stats["runs"] == 7  # the warm-up request is not traced
    assert stats["tokens_per_answer"] == 90
    assert stats["errors"] == 0


def test_a_failed_answer_is_recorded_as_an_agent_error(tmp_path):
    code, db, output = run_bot(tmp_path, fake_model(fail_on="Saturday"))
    assert code == 0
    cases = load_cases(output)
    failed = next(case for case in cases if case.id == "weekend-support")
    assert "something went wrong" in failed.answer
    assert agent_stats(TraceStore(db), [case.trace_id for case in cases])["errors"] == 1


def test_unreachable_model_stops_before_answering(tmp_path):
    code, _, output = run_bot(tmp_path, fake_model(fail_on="Warm-up"))
    assert code == 2
    assert not output.exists()
