"""Score RAG answers with an LLM judge. Needs: pip install "agent-tracer[eval]"."""

from agent_tracer.evals.agreement import Agreement, Rating, agreement, cohens_kappa
from agent_tracer.evals.calibration import calibrate, load_labels
from agent_tracer.evals.judge import Judge, JudgeError, JudgeUnavailable
from agent_tracer.evals.metrics import METRICS, Case, Claim, MetricResult
from agent_tracer.evals.runner import CaseResult, Report, evaluate, load_cases

__all__ = [
    "METRICS",
    "Agreement",
    "Case",
    "CaseResult",
    "Claim",
    "Judge",
    "JudgeError",
    "JudgeUnavailable",
    "MetricResult",
    "Rating",
    "Report",
    "agreement",
    "calibrate",
    "cohens_kappa",
    "evaluate",
    "load_cases",
    "load_labels",
]
