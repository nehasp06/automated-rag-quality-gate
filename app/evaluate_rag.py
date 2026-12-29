
import sys

from deepeval.metrics import (
    FaithfulnessMetric,
    AnswerRelevancyMetric
)
from deepeval.test_case import LLMTestCase

from app.rag_pipeline import generate_answer
from app.deepeval_config import get_deepeval_model


def evaluate_rag_answer():

    question = "How long does a credit card refund take?"

    print("\n" + "=" * 65)
    print("NOVACART RAG + DEEPEVAL EVALUATION")
    print("=" * 65)

    # Step 1: Generate answer using the actual RAG pipeline
    print("\nGenerating RAG answer...")

    result = generate_answer(question)

    print("\nQuestion:")
    print(result["question"])

    print("\nGenerated Answer:")
    print(result["answer"])

    # Step 2: Create DeepEval test case
    test_case = LLMTestCase(
        input=result["question"],
        actual_output=result["answer"],
        retrieval_context=result["retrieval_context"]
    )

    # Step 3: Configure Gemini judge
    judge_model = get_deepeval_model()

    # Step 4: Define evaluation metrics
    metrics = [
        FaithfulnessMetric(
            threshold=0.8,
            model=judge_model,
            include_reason=False
        ),
        AnswerRelevancyMetric(
            threshold=0.8,
            model=judge_model,
            include_reason=False
        )
    ]

    results = []

    # Step 5: Execute each metric independently
    for metric in metrics:

        metric_name = metric.__class__.__name__

        print("\n" + "-" * 65)
        print(metric_name.upper())
        print("-" * 65)

        try:
            metric.measure(test_case)

            passed = metric.is_successful()

            results.append({
                "metric": metric_name,
                "status": "PASSED" if passed else "FAILED",
                "score": metric.score,
                "threshold": metric.threshold
            })

            print("Score:", metric.score)
            print("Threshold:", metric.threshold)
            print("Result:", "PASSED" if passed else "FAILED")

        except Exception as error:

            error_message = str(error)

            if "503" in error_message or "UNAVAILABLE" in error_message:
                status = "API_UNAVAILABLE"
            else:
                status = "EVALUATION_ERROR"

            results.append({
                "metric": metric_name,
                "status": status,
                "error": error_message
            })

            print("Status:", status)
            print("Error:", error_message)

    # Step 6: Overall quality gate
    print("\n" + "=" * 65)
    print("OVERALL RAG QUALITY GATE")
    print("=" * 65)

    for result in results:
        print(
            result["metric"],
            ":",
            result["status"]
        )

    statuses = [result["status"] for result in results]

    if all(status == "PASSED" for status in statuses):

        print("\nQUALITY GATE: PASSED")
        print("All answer-quality metrics meet their thresholds.")
        return 0

    if any(
        status in ["API_UNAVAILABLE", "EVALUATION_ERROR"]
        for status in statuses
    ):

        print("\nQUALITY GATE: NOT EVALUATED")
        print("One or more evaluations could not be completed.")
        print("Check API availability or evaluation errors.")
        return 2

    print("\nQUALITY GATE: FAILED")
    print("One or more answer-quality metrics failed.")
    return 1


if __name__ == "__main__":
    exit_code = evaluate_rag_answer()
    sys.exit(exit_code)
