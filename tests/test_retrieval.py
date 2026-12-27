
import re
import pytest

from app.retriever import search_documents


def normalize_text(text):
    """
    Normalize whitespace before comparing retrieved text.
    """

    return re.sub(r"\s+", " ", text).strip().lower()


@pytest.mark.parametrize(
    "question, expected_text",
    [
        (
            "How long does a credit card refund take?",
            "5 to 7 business days"
        ),
        (
            "How long does standard delivery take?",
            "3 to 5 business days after dispatch"
        ),
        (
            "Can I cancel an order that has already been dispatched?",
            "packed or dispatched generally cannot be cancelled"
        ),
        (
            "What should I do if money was deducted but no order exists?",
            "escalate the case to the payments team"
        )
    ]
)
def test_retrieval_returns_expected_information(question, expected_text):

    results = search_documents(question, k=3)

    retrieved_content = " ".join(
        result.page_content for result in results
    )

    normalized_content = normalize_text(retrieved_content)
    normalized_expected = normalize_text(expected_text)

    assert normalized_expected in normalized_content, (
        f"Expected information was not retrieved: {expected_text}"
    )
