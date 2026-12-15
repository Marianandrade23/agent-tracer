"""Score a file of answers and record the results as one run."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from agent_tracer import conventions as c
from agent_tracer import tracing
from agent_tracer.evals.judge import Judge, JudgeError, JudgeUnavailable
from agent_tracer.evals.metrics import METRICS, NOT_APPLICABLE, Case, MetricResult


@dataclass(frozen=True)
class CaseResult:
    case_id: str
    metrics: tuple[MetricResult, ...]


@dataclass(frozen=True)
class Report:
    judge: str
    trace_id: str
    cases: tuple[CaseResult, ...]

    @property
    def errors(self) -> int:
        return sum(metric.error is not None for case in self.cases for metric in case.metrics)

    def summary(self) -> dict[str, dict[str, Any]]:
        """Mean per metric, over the cases that got a score. The counts say how many didn't."""
        by_metric: dict[str, list[MetricResult]] = {}
        for case in self.cases:
            for metric in case.metrics:
                by_metric.setdefault(metric.metric, []).append(metric)
        summary = {}
        for name, results in by_metric.items():
            scores = [r.score for r in results if r.score is not None]
            summary[name] = {
                "mean": sum(scores) / len(scores) if scores else None,
                "scored": len(scores),
                "not_applicable": sum(r.label == NOT_APPLICABLE for r in results),
                "errors": sum(r.error is not None for r in results),
            }
        return summary

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "summary": self.summary()}


def load_cases(path: str | Path) -> list[Case]:
    """Read a JSONL file, one case per line. Raises ValueError naming the bad line."""
    cases: list[Case] = []
    seen: set[str] = set()
    for number, line in enumerate(Path(path).read_text(encoding="utf-8-sig").split("\n"), start=1):
        if not line.strip():
            continue
        try:
            case = Case.model_validate_json(line)
        except ValidationError as exc:
            error = exc.errors()[0]
            field = ".".join(str(part) for part in error["loc"])
            raise ValueError(f"{path} line {number}: {field + ': ' if field else ''}{error['msg']}") from exc
        if case.id in seen:
            raise ValueError(f"{path} line {number}: id '{case.id}' is used twice")
        seen.add(case.id)
        cases.append(case)
    if not cases:
        raise ValueError(f"{path} has no cases")
    return cases


def evaluate(
    judge: Judge,
    cases: Iterable[Case],
    metrics: Sequence[str] = tuple(METRICS),
    *,
    name: str = "rag",
    on_case: Callable[[CaseResult], None] | None = None,
) -> Report:
    """Score every case. One bad judge reply only loses that metric; a dead judge stops everything.

    Each metric is traced as an agent, so "cost by agent" shows what each metric costs.
    """
    results = []
    with tracing.run(f"eval {name}") as run:
        for case in cases:
            scored = CaseResult(case.id, tuple(_score(judge, case, metric) for metric in metrics))
            results.append(scored)
            if on_case:
                on_case(scored)
    return Report(judge.model, run.trace_id, tuple(results))


def _score(judge: Judge, case: Case, metric: str) -> MetricResult:
    attributes = {c.EVAL_CASE_ID: case.id, c.EVAL_TARGET_TRACE: case.trace_id}
    try:
        with tracing.agent(f"{metric} judge", attributes=attributes) as span:
            result = METRICS[metric](judge, case)
            span.evaluation(
                metric,
                score=result.score,
                label=result.label,
                explanation=result.explanation,
                claims=[asdict(claim) for claim in result.claims],
            )
            return result
    except JudgeUnavailable:
        raise
    except JudgeError as exc:
        return MetricResult(metric, None, error=str(exc))
