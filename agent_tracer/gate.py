"""Compare an evaluation report with a baseline and decide if the change can merge.

Both files come from ``agent-tracer eval --output``. The gate fails when a score drops,
the judge errored, or the agent got more expensive, slower or more error-prone than the
limits allow. Every check says why it passed, failed or was skipped, so a red build is
never a mystery.

Only the standard library is used, so the GitHub Action installs nothing extra.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agent_tracer.storage import TraceStore

PASS, FAIL, SKIP = "pass", "fail", "skip"
COMMENT_MARKER = "<!-- agent-tracer-gate -->"


@dataclass(frozen=True)
class Limits:
    """How much worse each number may get. Increases are fractions: 0.25 means +25%."""

    max_score_drop: float = 0.05
    max_cost_increase: float = 0.10
    max_tokens_increase: float = 0.10
    max_latency_increase: float = 0.25

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if not (isinstance(value, int | float) and math.isfinite(value) and value >= 0):
                raise ValueError(f"{name} must be a number of 0 or more, got {value!r}")


@dataclass(frozen=True)
class Check:
    name: str
    status: str
    baseline: float | None = None
    current: float | None = None
    limit: str = ""
    note: str = ""
    percent: bool = False  # show the change as a percentage (cost, tokens, latency)


@dataclass(frozen=True)
class GateResult:
    checks: tuple[Check, ...]
    has_baseline: bool
    case_changes: tuple[str, ...] = field(default=())

    @property
    def passed(self) -> bool:
        return all(check.status != FAIL for check in self.checks)

    @property
    def failures(self) -> tuple[Check, ...]:
        return tuple(check for check in self.checks if check.status == FAIL)


def agent_stats(store: TraceStore, trace_ids: list[str]) -> dict[str, Any] | None:
    """Totals for the agent runs that produced the answers, or None if none were recorded."""
    runs = [run for run in map(store.run, trace_ids) if run]
    if not runs:
        return None
    durations = sorted(run["duration_ms"] for run in runs)
    tokens = sum((run["input_tokens"] or 0) + (run["output_tokens"] or 0) for run in runs)
    costs = [run["cost_usd"] for run in runs if run["cost_usd"] is not None]
    return {
        "runs": len(runs),
        "missing_runs": len(trace_ids) - len(runs),
        "errors": sum(run["errors"] or 0 for run in runs),
        "cost_usd": sum(costs) if costs else None,
        "unpriced_calls": sum(run["unpriced_calls"] or 0 for run in runs),
        "tokens_per_answer": tokens / len(runs),
        "latency_p50_ms": _percentile(durations, 0.50),
        "latency_p95_ms": _percentile(durations, 0.95),
    }


def _percentile(ordered: list[float], fraction: float) -> float:
    """Nearest-rank percentile: always a latency that really happened."""
    return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]


def load_report(path: str | Path) -> dict[str, Any]:
    """Read a report written by ``agent-tracer eval --output``. Raises ValueError if it isn't one."""
    try:
        report = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(report, dict) or not isinstance(report.get("summary"), dict):
        raise ValueError(f"{path} is not an agent-tracer eval report (no 'summary')")
    return report


def compare(current: dict[str, Any], baseline: dict[str, Any] | None, limits: Limits) -> GateResult:
    """Run every check. With no baseline, only problems in the current report can fail."""
    checks = [_judge_errors(current)]
    if baseline is None:
        return GateResult(tuple(checks), has_baseline=False)

    for metric, before in baseline["summary"].items():
        checks.append(_score(metric, before, current["summary"].get(metric), limits))

    before_agent, now_agent = baseline.get("agent"), current.get("agent")
    if before_agent and now_agent:
        checks += [
            _agent_errors(before_agent, now_agent),
            _cost(before_agent, now_agent, limits),
            _increase(
                "Tokens per answer",
                before_agent.get("tokens_per_answer"),
                now_agent.get("tokens_per_answer"),
                limits.max_tokens_increase,
            ),
            _increase(
                "Latency p95 (ms)",
                before_agent.get("latency_p95_ms"),
                now_agent.get("latency_p95_ms"),
                limits.max_latency_increase,
            ),
        ]
    else:
        missing = "the baseline" if not before_agent else "this run"
        checks.append(Check("Agent cost, tokens, latency", SKIP, note=f"no agent runs linked in {missing}"))
    return GateResult(tuple(checks), has_baseline=True, case_changes=_case_changes(current, baseline))


def _judge_errors(current: dict[str, Any]) -> Check:
    errors = sum(metric.get("errors", 0) for metric in current["summary"].values())
    if errors:
        return Check("Judge errors", FAIL, current=errors, limit="0", note="some answers have no score")
    return Check("Judge errors", PASS, current=0, limit="0")


def _score(metric: str, before: dict[str, Any], now: dict[str, Any] | None, limits: Limits) -> Check:
    limit = f"drop ≤ {limits.max_score_drop:.2f}"
    old = before.get("mean")
    if now is None:
        return Check(metric, FAIL, old, None, limit, "metric missing from this run")
    new = now.get("mean")
    if old is None:
        return Check(metric, SKIP, old, new, limit, "the baseline has no score")
    if new is None:
        return Check(metric, FAIL, old, new, limit, "no answer got a score")
    # Rounding first stops 0.8 - 0.75 = 0.05000000000000004 from failing a 0.05 limit.
    drop = round(old - new, 9)
    return Check(metric, FAIL if drop > limits.max_score_drop else PASS, old, new, limit)


def _agent_errors(before: dict[str, Any], now: dict[str, Any]) -> Check:
    old, new = before.get("errors", 0), now.get("errors", 0)
    return Check("Agent errors", FAIL if new > old else PASS, old, new, "no more than before")


def _cost(before: dict[str, Any], now: dict[str, Any], limits: Limits) -> Check:
    if before.get("unpriced_calls") or now.get("unpriced_calls"):
        return Check(
            "Cost (USD)",
            SKIP,
            before.get("cost_usd"),
            now.get("cost_usd"),
            note="some models have no price; tokens are checked instead",
            percent=True,
        )
    return _increase("Cost (USD)", before.get("cost_usd"), now.get("cost_usd"), limits.max_cost_increase)


def _increase(name: str, old: float | None, new: float | None, allowed: float) -> Check:
    limit = f"≤ +{allowed:.0%}"
    if old is None or new is None:
        return Check(name, SKIP, old, new, limit, "not recorded", percent=True)
    if old == 0:
        return Check(name, FAIL if new > 0 else PASS, old, new, limit, percent=True)
    status = FAIL if round(new / old - 1, 9) > allowed else PASS
    return Check(name, status, old, new, limit, percent=True)


def _case_changes(current: dict[str, Any], baseline: dict[str, Any]) -> tuple[str, ...]:
    """Name the answers whose scores changed, so a reviewer knows where to look."""

    def scores(report: dict[str, Any]) -> dict[tuple[str, str], float | None]:
        return {
            (case["case_id"], metric["metric"]): metric.get("score")
            for case in report.get("cases", [])
            for metric in case.get("metrics", [])
        }

    old, new = scores(baseline), scores(current)
    changes = []
    for key in sorted(old.keys() | new.keys()):
        case_id, metric = key
        if key not in new:
            changes.append(f"`{case_id}` {metric}: no longer evaluated")
        elif key not in old:
            changes.append(f"`{case_id}` {metric}: new ({_fmt(new[key])})")
        elif old[key] != new[key]:
            changes.append(f"`{case_id}` {metric}: {_fmt(old[key])} → {_fmt(new[key])}")
    return tuple(changes)


def _fmt(value: float | None) -> str:
    if value is None:
        return "-"
    if 0 < abs(value) < 0.01:
        return f"{value:.6f}"
    if float(value).is_integer() and abs(value) >= 1:
        return f"{value:,.0f}"
    return f"{value:,.2f}"


def _change(check: Check) -> str:
    if check.baseline is None or check.current is None:
        return ""
    diff = check.current - check.baseline
    if abs(diff) < 1e-9:
        return "same"
    if check.percent and check.baseline:
        return f"{diff / check.baseline:+.0%}"
    return f"{diff:+.2f}"


_ICONS = {PASS: "✅", FAIL: "❌", SKIP: "➖"}


def to_markdown(result: GateResult, current: dict[str, Any]) -> str:
    """A PR comment. The hidden marker lets the Action edit its old comment instead of adding one."""
    if not result.has_baseline:
        verdict = "⚪ **No baseline yet.** Nothing to compare with, so only judge errors are checked."
    elif result.passed:
        verdict = "✅ **Quality gate passed.** Nothing got worse than the limits allow."
    else:
        names = ", ".join(check.name for check in result.failures)
        verdict = f"❌ **Quality gate failed:** {names}."
    lines = [COMMENT_MARKER, "### agent-tracer quality gate", "", verdict, ""]
    lines += ["| Check | Baseline | This PR | Change | Limit | |", "|---|---:|---:|---:|---|---|"]
    for check in result.checks:
        cells = [check.name, _fmt(check.baseline), _fmt(check.current), _change(check), check.limit]
        lines.append(f"| {' | '.join(cells)} | {_ICONS[check.status]} {check.note} |")
    if result.case_changes:
        lines += ["", "<details><summary>Answers whose scores changed</summary>", ""]
        lines += [f"- {change}" for change in result.case_changes]
        lines += ["", "</details>"]
    lines += ["", f"<sub>Judge: {current.get('judge', '?')}. Scores are means over scored answers.</sub>"]
    return "\n".join(lines) + "\n"
