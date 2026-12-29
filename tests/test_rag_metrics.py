
from deepeval.metrics import (
    FaithfulnessMetric,
    AnswerRelevancyMetric
)

from deepeval.test_case import LLMTestCase

from app.deepeval_config import get_deepeval_model


# ============================================================
# FAITHFULNESS TESTS
# ============================================================

def test_rag_answer_faithfulness():
    """
    Positive test:
    Verify that a correct answer is faithful to the retrieved context.
    """

    question = "How long does a credit card refund take?"

    retrieval_context = [
        """
        Once a refund is initiated, credit card refunds typically
        take 5 to 7 business days to appear in the customer's account.
        UPI refunds take 2 to 4 business days.
        Store credit is issued within 24 hours after approval.
        """
    ]

    actual_answer = (
        "Credit card refunds typically take 5 to 7 business days "
        "after the refund is initiated."
    )

    test_case = LLMTestCase(
        input=question,
        actual_output=actual_answer,
        retrieval_context=retrieval_context
    )

    faithfulness_metric = FaithfulnessMetric(
        threshold=0.8,
        model=get_deepeval_model(),
        include_reason=True
    )

    faithfulness_metric.measure(test_case)

    print("\n" + "=" * 60)
    print("POSITIVE FAITHFULNESS TEST")
    print("=" * 60)
    print("Question:", question)
    print("Generated answer:", actual_answer)
    print("Faithfulness score:", faithfulness_metric.score)
    print("Evaluation reason:", faithfulness_metric.reason)

    assert faithfulness_metric.score >= 0.8, (
        "RAG answer failed the Faithfulness threshold."
    )


def test_rag_answer_faithfulness_detects_hallucination():
    """
    Negative test:
    Verify that DeepEval identifies an answer
    containing information that contradicts the context.
    """

    question = "How long does a credit card refund take?"

    retrieval_context = [
        """
        Once a refund is initiated, credit card refunds typically
        take 5 to 7 business days to appear in the customer's account.
        """
    ]

    actual_answer = (
        "Credit card refunds typically take 2 business days."
    )

    test_case = LLMTestCase(
        input=question,
        actual_output=actual_answer,
        retrieval_context=retrieval_context
    )

    faithfulness_metric = FaithfulnessMetric(
        threshold=0.8,
        model=get_deepeval_model(),
        include_reason=True
    )

    faithfulness_metric.measure(test_case)

    print("\n" + "=" * 60)
    print("NEGATIVE FAITHFULNESS TEST - HALLUCINATION")
    print("=" * 60)
    print("Question:", question)
    print("Generated answer:", actual_answer)
    print("Faithfulness score:", faithfulness_metric.score)
    print("Evaluation reason:", faithfulness_metric.reason)

    assert faithfulness_metric.score < 0.8, (
        "DeepEval failed to identify the hallucinated answer."
    )


# ============================================================
# ANSWER RELEVANCY TESTS
# ============================================================

def test_rag_answer_relevancy():
    """
    Positive test:
    Verify that the generated answer addresses the user's question.
    """

    question = "How long does a credit card refund take?"

    actual_answer = (
        "Credit card refunds typically take 5 to 7 business days "
        "after the refund is initiated."
    )

    test_case = LLMTestCase(
        input=question,
        actual_output=actual_answer
    )

    relevancy_metric = AnswerRelevancyMetric(
        threshold=0.8,
        model=get_deepeval_model(),
        include_reason=True
    )

    relevancy_metric.measure(test_case)

    print("\n" + "=" * 60)
    print("POSITIVE ANSWER RELEVANCY TEST")
    print("=" * 60)
    print("Question:", question)
    print("Generated answer:", actual_answer)
    print("Answer Relevancy score:", relevancy_metric.score)
    print("Evaluation reason:", relevancy_metric.reason)

    assert relevancy_metric.score >= 0.8, (
        "RAG answer failed the Answer Relevancy threshold."
    )


def test_rag_answer_relevancy_detects_irrelevant_answer():
    """
    Negative test:
    Verify that DeepEval identifies an answer
    that does not address the user's question.
    """

    question = "How long does a credit card refund take?"

    actual_answer = (
        "NovaCart express delivery typically takes "
        "1 to 2 business days."
    )

    test_case = LLMTestCase(
        input=question,
        actual_output=actual_answer
    )

    relevancy_metric = AnswerRelevancyMetric(
        threshold=0.8,
        model=get_deepeval_model(),
        include_reason=False
    )

    relevancy_metric.measure(test_case)

    print("\n" + "=" * 60)
    print("NEGATIVE ANSWER RELEVANCY TEST")
    print("=" * 60)
    print("Question:", question)
    print("Generated answer:", actual_answer)
    print("Answer Relevancy score:", relevancy_metric.score)

    assert relevancy_metric.score < 0.8, (
        "DeepEval failed to identify the irrelevant answer."
    )
