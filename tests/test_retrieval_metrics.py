
import pytest

from app.retrieval_metrics import (
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    mean_reciprocal_rank
)


def test_precision_at_k():

    retrieved = ["A", "B", "C"]
    relevant = ["B", "C"]

    score = precision_at_k(retrieved, relevant, k=3)

    assert score == pytest.approx(2 / 3)


def test_recall_at_k():

    retrieved = ["A", "B", "C"]
    relevant = ["B", "C", "D"]

    score = recall_at_k(retrieved, relevant, k=3)

    assert score == pytest.approx(2 / 3)


def test_reciprocal_rank():

    retrieved = ["A", "B", "C"]
    relevant = ["B"]

    score = reciprocal_rank(retrieved, relevant)

    assert score == pytest.approx(0.5)


def test_reciprocal_rank_when_no_relevant_chunk():

    retrieved = ["A", "B", "C"]
    relevant = ["D"]

    score = reciprocal_rank(retrieved, relevant)

    assert score == 0.0


def test_mean_reciprocal_rank():

    retrieved_results = [
        ["A", "B", "C"],
        ["D", "E", "F"],
        ["G", "H", "I"]
    ]

    relevant_results = [
        ["B"],
        ["D"],
        ["I"]
    ]

    score = mean_reciprocal_rank(
        retrieved_results,
        relevant_results
    )

    expected = (0.5 + 1.0 + (1 / 3)) / 3

    assert score == pytest.approx(expected)


def test_mrr_rejects_mismatched_question_counts():

    with pytest.raises(ValueError):

        mean_reciprocal_rank(
            [["A", "B"]],
            [["A"], ["B"]]
        )
