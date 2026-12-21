import pytest

from agent_tracer.evals import Rating, agreement, cohens_kappa


def test_kappa_matches_the_textbook_example():
    # 50 items: both yes 20, both no 15, 5 and 10 split. Observed 0.7, chance 0.5.
    pairs = [("y", "y")] * 20 + [("y", "n")] * 5 + [("n", "y")] * 10 + [("n", "n")] * 15
    assert cohens_kappa(pairs) == pytest.approx(0.4)


def test_always_giving_the_common_answer_scores_zero():
    result = agreement([Rating("supported", "supported")] * 9 + [Rating("contradicted", "supported")])
    assert result.accuracy == 0.9
    assert result.kappa == 0


def test_kappa_limits():
    assert cohens_kappa([("a", "a"), ("b", "b"), ("c", "c")]) == 1
    assert cohens_kappa([("a", "b"), ("b", "a")]) == -1
    assert cohens_kappa([("a", "a")] * 5) is None  # no way to disagree, so nothing was measured
    with pytest.raises(ValueError):
        cohens_kappa([])


def test_perfect_agreement_does_not_claim_a_certain_interval():
    result = agreement([Rating("a", "a"), Rating("b", "b")])
    assert (result.kappa, result.low, result.high) == (1, None, None)


def test_interval_contains_kappa_and_is_repeatable():
    ratings = [Rating("a", "a"), Rating("b", "b"), Rating("a", "b"), Rating("b", "b")] * 5
    result = agreement(ratings)
    assert result.low < result.kappa < result.high
    assert result == agreement(ratings)
    assert result.confusion == {"a": {"a": 5, "b": 5}, "b": {"b": 10}}


def test_items_about_the_same_document_count_as_one_piece_of_evidence():
    def width(grouped):
        ratings = [
            Rating(label, label if doc % 3 else "c", doc if grouped else None)
            for doc in range(12)
            for label in ("a", "b", "a", "b")
        ]
        result = agreement(ratings)
        return result.high - result.low

    assert width(grouped=True) > width(grouped=False)
