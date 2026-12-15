import pytest
from judge_stub import FakeEndpoint, verdict
from pydantic import ValidationError

from agent_tracer.evals import Case
from agent_tracer.evals.metrics import answer_relevance, context_recall, faithfulness, quote_in

DOCS = ["The Eiffel Tower is 330 metres tall.", "It opened in 1889, in Paris."]


def case(**changes):
    fields = {"id": "q1", "question": "How tall is it?", "answer": "330 m. Opened 1900.", "contexts": DOCS}
    return Case(**{**fields, **changes})


def test_faithfulness_is_the_share_of_supported_claims():
    endpoint = FakeEndpoint(
        {"claims": ["It is 330 m tall.", "It opened in 1900.", "It is red."]},
        {
            "verdicts": [  # out of order on purpose
                verdict(2, "contradicted", "opened in 1889"),
                verdict(1, "supported", "330 metres tall"),
                verdict(3, "not_found"),
            ]
        },
    )
    result = faithfulness(endpoint.judge(), case())

    assert result.score == pytest.approx(1 / 3)
    assert result.label == "hallucination"
    assert [c.verdict for c in result.claims] == ["supported", "contradicted", "not_found"]
    assert [c.quote_found for c in result.claims] == [True, True, None]


def test_documents_are_hidden_while_claims_are_extracted():
    endpoint = FakeEndpoint({"claims": ["x"]}, {"verdicts": [verdict(1, "supported", "1889")]})
    faithfulness(endpoint.judge(), case())
    assert "330 metres" not in endpoint.body(0)["messages"][1]["content"]
    assert "330 metres" in endpoint.body(1)["messages"][1]["content"]


def test_skipped_or_duplicated_claims_are_asked_again():
    endpoint = FakeEndpoint(
        {"claims": ["a", "b"]},
        {"verdicts": [verdict(1, "supported", "1889"), verdict(1, "supported", "1889")]},
        {"verdicts": [verdict(1, "supported", "1889"), verdict(2, "supported", "1889")]},
    )
    assert faithfulness(endpoint.judge(), case()).score == 1
    assert "got [1, 1]" in endpoint.body(2)["messages"][-1]["content"]


def test_verdict_without_evidence_is_asked_again():
    endpoint = FakeEndpoint(
        {"claims": ["a"]},
        {"verdicts": [verdict(1, "contradicted", " ")]},
        {"verdicts": [verdict(1, "supported", "1889")]},
    )
    assert faithfulness(endpoint.judge(), case()).score == 1
    assert "claims [1] need a quote" in endpoint.body(2)["messages"][-1]["content"]


def test_answer_without_claims_is_not_scored():
    result = faithfulness(FakeEndpoint({"claims": []}).judge(), case(answer="I don't know."))
    assert result.score is None
    assert result.label == "not_applicable"


def test_no_documents_means_nothing_is_supported():
    endpoint = FakeEndpoint({"claims": ["a"]})  # and no second request
    assert faithfulness(endpoint.judge(), case(contexts=[])).score == 0


def test_invented_quote_is_flagged():
    endpoint = FakeEndpoint({"claims": ["a"]}, {"verdicts": [verdict(1, "supported", "opened in 1900")]})
    [claim] = faithfulness(endpoint.judge(), case()).claims
    assert claim.quote_found is False


@pytest.mark.parametrize(
    ("quote", "found"),
    [
        ("the eiffel  tower is 330 METRES tall", True),
        ("The Eiffel Tower ... 330 metres tall.", True),
        ("opened in 188", False),  # whole words only
        ("330 metres tall. It opened", False),  # joins two documents
        ("...", False),
    ],
)
def test_quote_in(quote, found):
    assert quote_in(quote, DOCS) is found


@pytest.mark.parametrize(("label", "score"), [("relevant", 1), ("partly_relevant", 0.5), ("not_relevant", 0)])
def test_relevance(label, score):
    endpoint = FakeEndpoint({"reason": "r", "verdict": label})
    assert answer_relevance(endpoint.judge(), case()).score == score
    assert "330 metres" not in endpoint.body(0)["messages"][1]["content"]  # documents aren't its business


def test_empty_answer_needs_no_judge():
    assert answer_relevance(FakeEndpoint().judge(), case(answer=" ")).score == 0


def test_recall_checks_the_reference_not_the_answer():
    endpoint = FakeEndpoint(
        {"claims": ["a", "b"]}, {"verdicts": [verdict(1, "supported", "1889"), verdict(2, "not_found")]}
    )
    result = context_recall(endpoint.judge(), case(reference="The correct answer."))
    assert result.score == 0.5
    assert "The correct answer." in endpoint.body(0)["messages"][1]["content"]
    assert context_recall(FakeEndpoint().judge(), case()).score is None


def test_case_rejects_typos_and_short_run_ids():
    with pytest.raises(ValidationError, match="context"):
        Case(id="q", question="q", answer="a", contexts=[], context=["oops"])
    with pytest.raises(ValidationError, match="full run id"):
        case(trace_id="3f9a1c")
