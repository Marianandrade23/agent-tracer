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


# --- What the judge must reply with. The field order matters: a model writes left to
# right, so it finds the evidence first, compares second and decides last.


class _Reply(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ClaimList(_Reply):
    claims: list[str]


class ClaimVerdict(_Reply):
    quote: str
    reason: str
    verdict: Literal["supported", "contradicted", "not_found"]


class AskedPart(_Reply):
    asked: str
    reason: str
    answered: bool


class AskedParts(_Reply):
    parts: list[AskedPart]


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

_VERIFY = """Check one claim against the documents. Use only the documents, not your own knowledge.
Fill in the fields in this order:
- quote: the sentence from the documents about the same thing as the claim, copied exactly. If there is \
none, an empty string.
- reason: one sentence. Say what the claim states, what the quote states, and whether they agree.
- verdict:
  supported = the documents say the same thing, possibly in other words, or the claim follows from them.
  contradicted = the documents give a different value or say the opposite, so both cannot be true.
  not_found = the documents do not say whether the claim is true.

When the documents give different rules for different groups, compare with the rule for the group \
in the claim.

Examples, all for this document: "Entry is free on Sundays. Adults pay 9 dollars on other days; \
students pay 5."
Claim "Students pay 5 dollars on a Tuesday."
{"quote": "Adults pay 9 dollars on other days; students pay 5.", "reason": "The claim says students pay 5 on \
a weekday and the quote also says students pay 5, so they agree.", "verdict": "supported"}
Claim "Students pay 9 dollars on a Tuesday."
{"quote": "Adults pay 9 dollars on other days; students pay 5.", "reason": "The claim says students pay 9 \
but the quote says students pay 5, so they disagree.", "verdict": "contradicted"}
Claim "You do not have to pay on Sundays."
{"quote": "Entry is free on Sundays.", "reason": "Not having to pay means the same as free, so they agree.", \
"verdict": "supported"}
Claim "There is a cafe."
{"quote": "", "reason": "The documents never mention a cafe.", "verdict": "not_found"}"""

_RELEVANCE = """List each separate thing the question asks for, and decide whether the answer gives it.
Most questions ask for one thing. Never list something that the question does not ask for.
For each part, fill in the fields in this order:
- asked: the thing the question asks for.
- reason: one sentence saying what the answer gives for it.
- answered: true if the answer gives it, even if you think it is wrong or the answer adds extra details. \
false if the answer does not mention it, talks about something else, or says it is unknown.

Question "When was the museum founded?" Answer "In 1921, by a local painter."
{"parts": [{"asked": "founding date", "reason": "The answer gives 1921.", "answered": true}]}
Question "Who runs the museum and how big is it?" Answer "It is run by the city."
{"parts": [{"asked": "who runs it", "reason": "The answer says the city.", "answered": true}, \
{"asked": "size", "reason": "The answer does not give a size.", "answered": false}]}
Question "When was the museum founded?" Answer "Entry is free on Sundays."
{"parts": [{"asked": "founding date", "reason": "The answer is about prices.", "answered": false}]}"""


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
    reply = judge.ask(
        _RELEVANCE,
        {"question": case.question, "answer": case.answer},
        AskedParts,
        lambda reply: None if reply.parts else "list at least one part",
    )
    # The judge answers small yes/no questions; the label is worked out here.
    answered = sum(part.answered for part in reply.parts)
    label = "relevant" if answered == len(reply.parts) else "partly_relevant" if answered else "not_relevant"
    score = {"relevant": 1.0, "partly_relevant": 0.5, "not_relevant": 0.0}[label]
    explanation = " ".join(f"{part.asked}: {part.reason}" for part in reply.parts)
    return MetricResult("answer_relevance", score, label, explanation)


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
    return verify_claims(judge, claims, contexts) if claims else ()


def verify_claims(judge: Judge, claims: list[str], contexts: list[str]) -> tuple[Claim, ...]:
    """One verdict per claim, in the same order."""
    if not any(context.strip() for context in contexts):
        return tuple(Claim(claim, "not_found", "No documents were retrieved.") for claim in claims)

    # One request per claim. It costs more calls, but with several claims in one request a
    # small model mixes them up.
    return tuple(_verify_claim(judge, claim, contexts) for claim in claims)


def _verify_claim(judge: Judge, claim: str, contexts: list[str]) -> Claim:
    def problem(reply: ClaimVerdict) -> str | None:
        if reply.verdict != "not_found" and not _words(reply.quote):
            return f"{reply.verdict} needs a quote from the documents; without one the verdict is not_found"
        return None

    reply = judge.ask(_VERIFY, {"documents": contexts, "claim": claim}, ClaimVerdict, problem)
    return Claim(
        text=claim,
        verdict=reply.verdict,
        reason=reply.reason,
        quote=reply.quote,
        quote_found=quote_in(reply.quote, contexts) if _words(reply.quote) else None,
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
