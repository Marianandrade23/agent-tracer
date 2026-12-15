"""Score one RAG answer: faithfulness, answer relevance and context recall.

Faithfulness and recall are scored claim by claim. Asking a model "rate this answer
from 1 to 10" gives a number nobody can check; asking "is this one sentence in the
documents, and where?" gives a verdict a person can agree or disagree with.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from agent_tracer.evals.judge import Judge

NOT_APPLICABLE = "not_applicable"


class Case(BaseModel):
    """One answer to evaluate."""

    model_config = ConfigDict(extra="forbid")  # so a typo like "context" is an error, not ignored

    id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    answer: str
    contexts: list[str]
    reference: str | None = None  # the correct answer; only context recall needs it
    trace_id: str | None = None  # the recorded run that produced the answer

    @field_validator("trace_id")
    @classmethod
    def _full_trace_id(cls, value: str | None) -> str | None:
        if value is not None and not re.fullmatch(r"[0-9a-f]{32}", value):
            raise ValueError("must be a full run id (32 lowercase hex characters)")
        return value


@dataclass(frozen=True)
class Claim:
    text: str
    verdict: str  # supported, contradicted or not_found
    reason: str = ""
    quote: str = ""
    quote_found: bool | None = None  # is the quote really in the documents? None if there is no quote


@dataclass(frozen=True)
class MetricResult:
    metric: str
    score: float | None  # 0 to 1, or None when the metric doesn't apply or the judge failed
    label: str | None = None
    explanation: str = ""
    claims: tuple[Claim, ...] = ()
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# --- What the judge must reply with. The reason comes before the verdict on purpose:
# a model writes left to right, so this makes it reason first and decide second.


class _Reply(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ClaimList(_Reply):
    claims: list[str]


class ClaimVerdict(_Reply):
    claim_number: int
    reason: str
    quote: str
    verdict: Literal["supported", "contradicted", "not_found"]


class ClaimVerdicts(_Reply):
    verdicts: list[ClaimVerdict]


class RelevanceVerdict(_Reply):
    reason: str
    verdict: Literal["relevant", "partly_relevant", "not_relevant"]


_EXTRACT = """Split the text into its factual claims.
- Each claim is one complete sentence that can be checked on its own, never a single word or number. \
Replace pronouns with the thing they refer to; use the question to work out what that is.
- Keep every fact, number and name exactly as the text states it, even if you think it is wrong.
- Do not add anything that the text does not say.
- Skip greetings, opinions, questions, and statements that something is unknown.
- If there are no factual claims, return an empty list.

Example question: "Tell me about the Lund museum"
Example text: "It was founded in 1921 and has 40 rooms. Hope that helps!"
Example reply: {"claims": ["The Lund museum was founded in 1921.", "The Lund museum has 40 rooms."]}"""

_VERIFY = """Check each numbered claim against the documents. Use only the documents, not your own \
knowledge: a claim that is true in the real world but missing from the documents is not_found.
Return one verdict per claim. Fill in the fields in this order:
- claim_number: the number of the claim.
- reason: one sentence comparing what the claim says with what the documents say. Do not just name \
the verdict.
- quote: the exact words from the documents that decide it. Empty only for not_found.
- verdict: supported if the documents state the claim or it follows directly from them; contradicted if the \
documents say something that cannot be true at the same time; not_found if they do neither.

Example documents: ["The museum was founded in 1921. Entry is free on Sundays."]
Example claims: 1. "The museum was founded in 1921." 2. "The museum was founded in 1950." \
3. "The museum has a cafe."
Example reply: {"verdicts": [
{"claim_number": 1, "reason": "The claim and the documents both give 1921 as the founding year.", \
"quote": "The museum was founded in 1921.", "verdict": "supported"},
{"claim_number": 2, "reason": "The claim says 1950 but the documents say 1921.", \
"quote": "The museum was founded in 1921.", "verdict": "contradicted"},
{"claim_number": 3, "reason": "The documents never mention a cafe.", "quote": "", "verdict": "not_found"}]}"""

_RELEVANCE = """Decide whether the answer addresses the question. Do not judge whether it is correct.
Fill in the fields in this order:
- reason: one sentence comparing what was asked with what was answered. Do not just name the verdict.
- verdict: relevant if it directly answers everything that was asked; partly_relevant if it answers only \
part of the question, or buries the answer in unrelated information; not_relevant if it does not answer the \
question. Saying "I don't know" is not_relevant.

Example question: "When was the museum founded?" Example answer: "Entry is free on Sundays."
Example reply: {"reason": "The question asks for a founding date but the answer is about entry prices.", \
"verdict": "not_relevant"}"""


def faithfulness(judge: Judge, case: Case) -> MetricResult:
    """Share of the answer's claims that the retrieved documents support."""
    claims = _check_claims(judge, case.question, case.answer, case.contexts)
    if not claims:
        return MetricResult("faithfulness", None, NOT_APPLICABLE, "The answer makes no factual claims.")
    supported = sum(claim.verdict == "supported" for claim in claims)
    return MetricResult(
        "faithfulness",
        supported / len(claims),
        "faithful" if supported == len(claims) else "hallucination",
        f"{supported} of {len(claims)} claims are supported by the documents.",
        claims,
    )


def answer_relevance(judge: Judge, case: Case) -> MetricResult:
    """Does the answer address the question? Correctness is not considered."""
    if not case.answer.strip():
        return MetricResult("answer_relevance", 0.0, "not_relevant", "The answer is empty.")
    reply = judge.ask(_RELEVANCE, {"question": case.question, "answer": case.answer}, RelevanceVerdict)
    score = {"relevant": 1.0, "partly_relevant": 0.5, "not_relevant": 0.0}[reply.verdict]
    return MetricResult("answer_relevance", score, reply.verdict, reply.reason)


def context_recall(judge: Judge, case: Case) -> MetricResult:
    """Share of the reference answer that the retriever found. Low means retrieval is the problem."""
    if not case.reference:
        return MetricResult("context_recall", None, NOT_APPLICABLE, "The case has no reference answer.")
    claims = _check_claims(judge, case.question, case.reference, case.contexts)
    if not claims:
        return MetricResult("context_recall", None, NOT_APPLICABLE, "The reference makes no factual claims.")
    found = sum(claim.verdict == "supported" for claim in claims)
    return MetricResult(
        "context_recall",
        found / len(claims),
        "complete" if found == len(claims) else "incomplete",
        f"{found} of {len(claims)} reference claims are in the documents.",
        claims,
    )


METRICS: dict[str, Callable[[Judge, Case], MetricResult]] = {
    "faithfulness": faithfulness,
    "answer_relevance": answer_relevance,
    "context_recall": context_recall,
}


def _check_claims(judge: Judge, question: str, text: str, contexts: list[str]) -> tuple[Claim, ...]:
    if not text.strip():
        return ()
    # Two separate requests: while splitting the answer, the judge can't see the documents,
    # so it can't quietly "fix" a hallucinated claim.
    listed = judge.ask(_EXTRACT, {"question": question, "text": text}, ClaimList)
    claims = [claim.strip() for claim in listed.claims if claim.strip()]
    if not claims:
        return ()
    if not any(context.strip() for context in contexts):
        return tuple(Claim(claim, "not_found", "No documents were retrieved.") for claim in claims)

    expected = list(range(1, len(claims) + 1))

    def problem(reply: ClaimVerdicts) -> str | None:
        got = sorted(v.claim_number for v in reply.verdicts)
        if got != expected:
            return f"expected one verdict for each of claims {expected}, got {got}"
        unquoted = [
            v.claim_number for v in reply.verdicts if v.verdict != "not_found" and not _words(v.quote)
        ]
        if unquoted:
            return f"claims {unquoted} need a quote from the documents, or the verdict not_found"
        return None

    reply = judge.ask(
        _VERIFY,
        {
            "documents": contexts,
            "claims": [
                {"claim_number": n, "claim": claim} for n, claim in zip(expected, claims, strict=True)
            ],
        },
        ClaimVerdicts,
        problem,
    )
    verdicts = sorted(reply.verdicts, key=lambda v: v.claim_number)
    return tuple(
        Claim(
            text=claim,
            verdict=v.verdict,
            reason=v.reason,
            quote=v.quote,
            quote_found=quote_in(v.quote, contexts) if _words(v.quote) else None,
        )
        for claim, v in zip(claims, verdicts, strict=True)
    )


def quote_in(quote: str, contexts: list[str]) -> bool:
    """Is the quote really in one of the documents? Plain code, so the judge can't talk its way past it.

    Ignores case, spacing and punctuation, and allows "..." for skipped text.
    """
    parts = [words for part in re.split(r"\.{3}|…", quote) if (words := _words(part))]
    if not parts:
        return False
    return any(all(f" {part} " in f" {_words(context)} " for part in parts) for context in contexts)


def _words(text: str) -> str:
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))
