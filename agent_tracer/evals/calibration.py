"""Compare the judge with labels written by a person.

A label file is JSONL with two kinds of lines:

    {"documents": ["..."], "claims": [{"claim": "...", "label": "supported"}]}
    {"question": "...", "answer": "...", "label": "relevant"}

An optional "split" keeps the examples used for tuning prompts apart from the ones used for
the final number.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from agent_tracer import tracing
from agent_tracer.evals.agreement import Rating
from agent_tracer.evals.judge import Judge, JudgeError, JudgeUnavailable
from agent_tracer.evals.metrics import Case, answer_relevance, verify_claims

ERROR = "error"  # the judge gave no usable reply; no person uses it, so it counts as a disagreement
LABELS = {
    "claims": ("supported", "contradicted", "not_found"),
    "relevance": ("relevant", "partly_relevant", "not_relevant"),
}


class _Line(BaseModel):
    model_config = ConfigDict(extra="forbid")

    split: str | None = None


class LabelledClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim: str = Field(min_length=1)
    label: Literal["supported", "contradicted", "not_found"] | None = None


class ClaimSet(_Line):
    documents: list[str]
    claims: list[LabelledClaim] = Field(min_length=1)


class LabelledAnswer(_Line):
    question: str = Field(min_length=1)
    answer: str
    label: Literal["relevant", "partly_relevant", "not_relevant"] | None = None


@dataclass(frozen=True)
class Item:
    """One thing to label. ``target`` is the part of the file that holds its label."""

    kind: str  # claims or relevance
    line: int
    source: ClaimSet | LabelledAnswer
    target: LabelledClaim | LabelledAnswer

    @property
    def label(self) -> str | None:
        return self.target.label

    @property
    def text(self) -> str:
        if isinstance(self.target, LabelledClaim):
            return self.target.claim
        return f"{self.target.question} -> {self.target.answer}"


def load_labels(path: str | Path, split: str | None = None) -> list[ClaimSet | LabelledAnswer]:
    """Read a label file. Raises ValueError naming the bad line."""
    lines: list[ClaimSet | LabelledAnswer] = []
    for number, text in enumerate(Path(path).read_text(encoding="utf-8-sig").split("\n"), start=1):
        if not text.strip():
            continue
        try:
            raw = json.loads(text)
            model = ClaimSet if isinstance(raw, dict) and "claims" in raw else LabelledAnswer
            line = model.model_validate(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path} line {number}: not valid JSON ({exc.msg})") from exc
        except ValidationError as exc:
            error = exc.errors()[0]
            field = ".".join(str(part) for part in error["loc"])
            raise ValueError(f"{path} line {number}: {field + ': ' if field else ''}{error['msg']}") from exc
        if split is None or line.split == split:
            lines.append(line)
    if not lines:
        raise ValueError(f"{path} has no examples" + (f" in split '{split}'" if split else ""))
    return lines


def save_labels(path: str | Path, lines: Sequence[ClaimSet | LabelledAnswer]) -> None:
    text = "".join(line.model_dump_json(exclude_none=True) + "\n" for line in lines)
    # Write next to the file and swap, so stopping halfway can't destroy earlier labels.
    temporary = Path(f"{path}.tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def items(lines: Sequence[ClaimSet | LabelledAnswer]) -> Iterator[Item]:
    for number, line in enumerate(lines):
        if isinstance(line, ClaimSet):
            for claim in line.claims:
                yield Item("claims", number, line, claim)
        else:
            yield Item("relevance", number, line, line)


def calibrate(
    judge: Judge,
    lines: Sequence[ClaimSet | LabelledAnswer],
    *,
    name: str = "labels",
    on_item: Callable[[Item, str], None] | None = None,
) -> tuple[dict[str, list[Rating]], str]:
    """Ask the judge about every item. Returns the ratings per kind, and the run id."""
    todo = list(items(lines))
    if missing := sum(item.label is None for item in todo):
        raise ValueError(f"{missing} of {len(todo)} examples have no label yet")
    ratings: dict[str, list[Rating]] = {}
    with tracing.run(f"calibrate {name}") as run:
        for item in todo:
            got = _ask(judge, item)
            ratings.setdefault(item.kind, []).append(Rating(item.label or "", got, item.line, item.text))
            if on_item:
                on_item(item, got)
    return ratings, run.trace_id


def compare(
    first: Sequence[ClaimSet | LabelledAnswer], second: Sequence[ClaimSet | LabelledAnswer]
) -> dict[str, list[Rating]]:
    """Ratings from two people who labelled the same file. Skips items that either left empty."""
    ratings: dict[str, list[Rating]] = {}
    for a, b in zip(items(first), items(second), strict=True):
        if a.label and b.label:
            ratings.setdefault(a.kind, []).append(Rating(a.label, b.label, a.line, a.text))
    return ratings


def without_labels(lines: Sequence[Any]) -> list[Any]:
    copies = [line.model_copy(deep=True) for line in lines]
    for item in items(copies):
        item.target.label = None
    return copies


def _ask(judge: Judge, item: Item) -> str:
    try:
        with tracing.agent(f"{item.kind} judge"):
            if isinstance(item.source, ClaimSet):
                return verify_claims(judge, [item.text], item.source.documents)[0].verdict
            case = Case(id="x", question=item.source.question, answer=item.source.answer, contexts=[])
            return answer_relevance(judge, case).label or ERROR
    except JudgeUnavailable:
        raise
    except JudgeError:
        return ERROR
