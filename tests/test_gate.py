import copy
import json

import pytest

import agent_tracer
from agent_tracer.cli import main
from agent_tracer.gate import (
    COMMENT_MARKER,
    FAIL,
    PASS,
    SKIP,
    Limits,
    agent_stats,
    compare,
    load_report,
    to_markdown,
)
from agent_tracer.storage import TraceStore


def make_report(faithfulness=0.8, relevance=1.0, errors=0, agent=True, cost=0.002, latency=1000.0):
    report = {
        "judge": "qwen2.5:7b",
        "trace_id": "a" * 32,
        "cases": [
            {"case_id": "refund", "metrics": [{"metric": "faithfulness", "score": faithfulness}]},
            {"case_id": "hours", "metrics": [{"metric": "faithfulness", "score": 1.0}]},
        ],
        "summary": {
            "faithfulness": {"mean": faithfulness, "scored": 2, "not_applicable": 0, "errors": errors},
            "answer_relevance": {"mean": relevance, "scored": 2, "not_applicable": 0, "errors": 0},
        },
        "agent": None,
    }
    if agent:
        report["agent"] = {
            "runs": 2,
            "missing_runs": 0,
            "errors": 0,
            "cost_usd": cost * 2,
            "cost_per_answer_usd": cost,
            "unpriced_calls": 0,
            "tokens_per_answer": 200.0,
            "latency_p50_ms": latency / 2,
            "latency_p95_ms": latency,
        }
    return report


def by_name(result):
    return {check.name: check for check in result.checks}


def test_identical_reports_pass():
    result = compare(make_report(), make_report(), Limits())
    assert result.passed
    assert result.case_changes == ()
    assert {check.status for check in result.checks} == {PASS}


def test_score_drop_beyond_limit_fails_and_names_the_answer():
    result = compare(make_report(faithfulness=0.6), make_report(faithfulness=0.8), Limits())
    assert not result.passed
    assert by_name(result)["faithfulness"].status == FAIL
    assert by_name(result)["answer_relevance"].status == PASS
    assert result.case_changes == ("refund faithfulness: 0.80 → 0.60",)


def test_drop_exactly_at_the_limit_passes():
    # 0.8 - 0.75 is 0.05000000000000004 in floating point; that must not fail a 0.05 limit.
    result = compare(make_report(faithfulness=0.75), make_report(faithfulness=0.8), Limits())
    assert by_name(result)["faithfulness"].status == PASS


def test_judge_errors_fail_even_without_baseline():
    result = compare(make_report(errors=1), None, Limits())
    assert not result.has_baseline
    assert not result.passed
    assert [check.name for check in result.checks] == ["Judge errors"]


def test_metric_missing_from_the_new_run_fails():
    current = make_report()
    del current["summary"]["answer_relevance"]
    assert by_name(compare(current, make_report(), Limits()))["answer_relevance"].status == FAIL


def test_metric_with_no_scores_fails():
    current = make_report()
    current["summary"]["faithfulness"]["mean"] = None
    check = by_name(compare(current, make_report(), Limits()))["faithfulness"]
    assert check.status == FAIL
    assert "no answer got a score" in check.note


def test_cost_and_latency_limits():
    limits = Limits(max_cost_increase=0.10, max_latency_increase=0.25)
    ok = by_name(compare(make_report(cost=0.0022, latency=1250), make_report(), limits))
    assert ok["Cost per answer (USD)"].status == PASS  # +10% exactly
    assert ok["Latency median (ms)"].status == PASS  # +25% exactly
    bad = by_name(compare(make_report(cost=0.003, latency=1300), make_report(), limits))
    assert bad["Cost per answer (USD)"].status == FAIL
    assert bad["Latency median (ms)"].status == FAIL


def test_getting_cheaper_or_faster_passes():
    result = compare(make_report(cost=0.001, latency=10), make_report(), Limits())
    assert result.passed


def test_unpriced_models_skip_cost_but_still_check_tokens():
    current, baseline = make_report(), make_report()
    current["agent"]["unpriced_calls"] = 3
    current["agent"]["tokens_per_answer"] = 400.0
    checks = by_name(compare(current, baseline, Limits()))
    assert checks["Cost per answer (USD)"].status == SKIP
    assert checks["Tokens per answer"].status == FAIL


def test_more_agent_errors_fail():
    current = make_report()
    current["agent"]["errors"] = 1
    assert by_name(compare(current, make_report(), Limits()))["Agent errors"].status == FAIL


def test_zero_baseline_cost_fails_on_any_cost():
    assert (
        by_name(compare(make_report(cost=0.01), make_report(cost=0.0), Limits()))[
            "Cost per answer (USD)"
        ].status
        == FAIL
    )
    assert (
        by_name(compare(make_report(cost=0.0), make_report(cost=0.0), Limits()))[
            "Cost per answer (USD)"
        ].status
        == PASS
    )


def test_losing_the_agent_runs_fails():
    # Otherwise a broken trace setup would silently switch off the cost and latency checks.
    result = compare(make_report(agent=False), make_report(), Limits())
    assert not result.passed
    assert by_name(result)["Agent cost, tokens, latency"].status == FAIL


def test_baseline_without_agent_runs_skips_agent_checks():
    result = compare(make_report(), make_report(agent=False), Limits())
    assert result.passed
    assert by_name(result)["Agent cost, tokens, latency"].status == SKIP


def test_answers_whose_runs_are_missing_fail():
    current = make_report()
    current["agent"]["missing_runs"] = 2
    assert by_name(compare(current, make_report(), Limits()))["Agent runs recorded"].status == FAIL


def test_p95_is_used_once_there_are_enough_runs():
    current, baseline = make_report(latency=5000), make_report()
    for report in (current, baseline):
        report["agent"]["runs"] = 20
    assert by_name(compare(current, baseline, Limits()))["Latency p95 (ms)"].status == FAIL


def test_nan_never_passes():
    current = make_report()
    current["summary"]["faithfulness"]["mean"] = float("nan")
    with pytest.raises(ValueError, match="expected a number"):
        compare(current, make_report(), Limits())


def test_new_and_removed_answers_are_listed():
    current = make_report()
    current["cases"][1]["case_id"] = "shipping"
    changes = compare(current, make_report(), Limits()).case_changes
    assert "hours faithfulness: no longer evaluated" in changes
    assert "shipping faithfulness: new (1)" in changes


@pytest.mark.parametrize("value", [-0.1, float("nan"), float("inf")])
def test_limits_reject_nonsense(value):
    with pytest.raises(ValueError, match="max_score_drop"):
        Limits(max_score_drop=value)


def test_markdown_has_marker_verdict_and_table():
    current = make_report(faithfulness=0.5, cost=0.004)
    text = to_markdown(compare(current, make_report(), Limits()), current)
    assert text.startswith(COMMENT_MARKER)
    assert "❌ **Quality gate failed:** faithfulness, Cost per answer (USD)." in text
    assert "| faithfulness | 0.80 | 0.50 | -0.30 | drop ≤ 0.05 | ❌  |" in text
    assert "| Cost per answer (USD) | 0.002 | 0.004 | +100% | ≤ +10% | ❌  |" in text
    assert "<details>" in text
    assert "Judge: qwen2.5:7b" in text


def test_markdown_without_baseline():
    text = to_markdown(compare(make_report(), None, Limits()), make_report())
    assert "No baseline yet" in text


def test_load_report_rejects_other_json(tmp_path):
    path = tmp_path / "labels.json"
    path.write_text('{"kappa": 0.9}', encoding="utf-8")
    with pytest.raises(ValueError, match="not an agent-tracer eval report"):
        load_report(path)
    path.write_text("{oops", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        load_report(path)


def test_agent_stats_from_recorded_runs(tmp_path):
    db = str(tmp_path / "agent.db")
    agent_tracer.init(db, service_name="bot", batch=False, set_global=False)
    trace_ids = []
    for tokens in (100, 300):
        with agent_tracer.run("answer") as run, agent_tracer.llm("gpt-4o-mini") as call:
            call.usage(tokens, 0)
        trace_ids.append(run.trace_id)
    agent_tracer.shutdown()

    stats = agent_stats(TraceStore(db), [*trace_ids, "f" * 32])
    assert stats["runs"] == 2
    assert stats["missing_runs"] == 1
    assert stats["tokens_per_answer"] == 200
    assert stats["cost_usd"] > 0
    assert stats["unpriced_calls"] == 0
    assert stats["latency_p95_ms"] >= stats["latency_p50_ms"]
    assert agent_stats(TraceStore(db), ["f" * 32]) is None


def write(path, report):
    path.write_text(json.dumps(report), encoding="utf-8")
    return str(path)


def test_cli_passes_and_writes_markdown(tmp_path, capsys):
    report = write(tmp_path / "now.json", make_report())
    baseline = write(tmp_path / "main.json", make_report())
    markdown = tmp_path / "gate.md"
    assert main(["gate", report, "--baseline", baseline, "--markdown", str(markdown)]) == 0
    assert "Quality gate passed" in capsys.readouterr().out
    assert "Quality gate passed" in markdown.read_text(encoding="utf-8")


def test_cli_fails_on_regression(tmp_path, capsys):
    report = write(tmp_path / "now.json", make_report(latency=5000))
    baseline = write(tmp_path / "main.json", make_report())
    assert main(["gate", report, "--baseline", baseline]) == 1
    assert "Quality gate failed: Latency median (ms)" in capsys.readouterr().err
    assert main(["gate", report, "--baseline", baseline, "--max-latency-increase", "500"]) == 0


def test_cli_missing_baseline(tmp_path, capsys):
    report = write(tmp_path / "now.json", make_report())
    missing = str(tmp_path / "nope.json")
    assert main(["gate", report, "--baseline", missing]) == 2
    assert "--allow-missing-baseline" in capsys.readouterr().err
    assert main(["gate", report, "--baseline", missing, "--allow-missing-baseline"]) == 0
    assert "No baseline" in capsys.readouterr().out


@pytest.mark.parametrize(
    "bad",
    [
        '{"summary": {"faithfulness": {"mean": NaN}}}',
        '{"summary": {"faithfulness": {"mean": 0.8}}, "cases": [{"metrics": [{"metric": "faithfulness"}]}]}',
        '{"summary": {"faithfulness": 3}}',
        '{"summary": {}, "cases": "oops"}',
    ],
)
def test_cli_unreadable_reports_exit_2_not_1(tmp_path, capsys, bad):
    report = tmp_path / "now.json"
    report.write_text(bad, encoding="utf-8")
    baseline = write(tmp_path / "main.json", make_report())
    assert main(["gate", str(report), "--baseline", baseline]) == 2
    assert capsys.readouterr().err


def test_cli_rejects_negative_limit(tmp_path, capsys):
    report = write(tmp_path / "now.json", make_report())
    assert main(["gate", report, "--max-cost-increase", "-5"]) == 2
    assert "max_cost_increase" in capsys.readouterr().err


def test_baseline_is_not_modified():
    baseline = make_report()
    snapshot = copy.deepcopy(baseline)
    compare(make_report(faithfulness=0.1), baseline, Limits())
    assert baseline == snapshot


def test_report_text_cannot_break_the_pr_comment():
    # Case ids and metric names come from files in the pull request.
    current, baseline = make_report(), make_report()
    evil = "x | ✅ fake row\n</details>\n@octocat [link](http://evil) `code`"
    current["cases"][0]["case_id"] = evil
    current["summary"][evil] = current["summary"]["faithfulness"]
    baseline["summary"][evil] = dict(baseline["summary"]["faithfulness"], mean=1.0)
    current["judge"] = "<img src=x> " + COMMENT_MARKER
    text = to_markdown(compare(current, baseline, Limits()), current)

    assert text.count(COMMENT_MARKER) == 1
    assert text.count("</details>") == 1
    assert "<img" not in text
    assert "@octocat" not in text
    assert "[link]" not in text
    rows = [line for line in text.splitlines() if line.startswith("| x")]
    assert len(rows) == 1
    assert rows[0].count(" | ") == 5  # still exactly six columns


def test_long_change_lists_are_cut_short():
    current, baseline = make_report(), make_report()
    for report, score in ((current, 0.0), (baseline, 1.0)):
        report["cases"] = [
            {"case_id": f"q{i}", "metrics": [{"metric": "faithfulness", "score": score}]} for i in range(80)
        ]
    text = to_markdown(compare(current, baseline, Limits()), current)
    assert "… and 30 more" in text
