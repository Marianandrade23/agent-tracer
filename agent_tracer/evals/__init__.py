"""Score RAG answers with an LLM judge. Needs: pip install "agent-tracer[eval]"."""

from agent_tracer.evals.judge import Judge, JudgeError, JudgeUnavailable
from agent_tracer.evals.metrics import METRICS, Case, Claim, MetricResult
from agent_tracer.evals.runner import CaseResult, Report, evaluate, load_cases

__all__ = [
    "METRICS",
    "Case",
    "CaseResult",
    "Claim",
    "Judge",
    "JudgeError",
    "JudgeUnavailable",
    "MetricResult",
    "Report",
    "evaluate",
    "load_cases",
]
