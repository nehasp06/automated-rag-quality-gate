
from pathlib import Path
import json
import time

from deepeval.metrics import (
    FaithfulnessMetric,
    AnswerRelevancyMetric
)
from deepeval.test_case import LLMTestCase

from app.rag_pipeline import generate_answer
from app.deepeval_config import get_deepeval_model


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = PROJECT_ROOT / "tests" / "golden_dataset.json"

# Separate checkpoint for the improved prompt (V2)
CHECKPOINT_PATH = (
    PROJECT_ROOT / "tests" / "rag_evaluation_results_prompt_v2.json"
)

THRESHOLD = 0.8

# Wait between metric evaluations to reduce Gemini API rate limits
WAIT_SECONDS = 60

# Evaluate these nine manually reviewed questions first
SELECTED_QUESTION_IDS = [
    "Q001", "Q002", "Q003", "Q004", "Q005",
    "Q006", "Q008", "Q010", "Q011", "Q013"
]


def load_json_file(file_path, default=None):
    """
    Load JSON data from a file.
    Return default if the file does not exist.
    """
    if not file_path.exists():
        return default

    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_checkpoint(results):
    """
    Save evaluation progress after every metric.
    """
    with open(CHECKPOINT_PATH, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)


def load_dataset():
    """
    Load the golden dataset and select the nine questions.
    """
    dataset = load_json_file(DATASET_PATH, default=[])

    if not dataset:
        raise ValueError("Evaluation dataset is empty.")

    selected_dataset = [
        item for item in dataset
        if item["id"] in SELECTED_QUESTION_IDS
    ]

    found_ids = {
        item["id"] for item in selected_dataset
    }

    missing_ids = (
        set(SELECTED_QUESTION_IDS) - found_ids
    )

    if missing_ids:
        raise ValueError(
            f"Questions missing from golden dataset: {missing_ids}"
        )

    return selected_dataset


def create_metrics(judge_model):
    """
    Create DeepEval metrics.
    """
    return {
        "FaithfulnessMetric": FaithfulnessMetric(
            threshold=THRESHOLD,
            model=judge_model,
            include_reason=False
        ),

        "AnswerRelevancyMetric": AnswerRelevancyMetric(
            threshold=THRESHOLD,
            model=judge_model,
            include_reason=False
        )
    }


def evaluate_metric(metric_name, metric, test_case):
    """
    Execute one DeepEval metric and classify its result.
    """
    try:
        metric.measure(test_case)

        passed = metric.is_successful()

        return {
            "status": "PASSED" if passed else "FAILED",
            "score": metric.score,
            "threshold": metric.threshold
        }

    except Exception as error:

        error_message = str(error)
        upper_error = error_message.upper()

        if any(code in upper_error for code in [
            "429",
            "503",
            "UNAVAILABLE",
            "RESOURCE_EXHAUSTED"
        ]):
            status = "API_UNAVAILABLE"
        else:
            status = "EVALUATION_ERROR"

        return {
            "status": status,
            "error": error_message
        }


def evaluate_dataset():

    dataset = load_dataset()

    checkpoint = load_json_file(
        CHECKPOINT_PATH,
        default={}
    )

    if not isinstance(checkpoint, dict):
        raise ValueError(
            "Invalid checkpoint format. Expected a JSON object."
        )

    judge_model = get_deepeval_model()

    print("\n" + "=" * 70)
    print("NOVACART PROMPT V2 RAG EVALUATION")
    print("=" * 70)

    print("Prompt version: V2")
    print("Total questions:", len(dataset))
    print("Metric threshold:", THRESHOLD)
    print("Wait between metric evaluations:", WAIT_SECONDS, "seconds")

    print("\nCheckpoint file:")
    print(CHECKPOINT_PATH)

    if checkpoint:
        print("\nExisting V2 evaluation progress found.")
        print("Completed results will be reused.")

    total_metric_attempts = 0

    # Evaluate each selected question
    for index, item in enumerate(dataset, start=1):

        question_id = item["id"]
        question = item["question"]

        print("\n" + "=" * 70)
        print(f"QUESTION {index}/{len(dataset)} - {question_id}")
        print("=" * 70)

        question_checkpoint = checkpoint.get(
            question_id,
            {}
        )

        # Reuse saved RAG answer if available
        if (
            question_checkpoint.get("answer")
            and question_checkpoint.get("retrieval_context")
        ):

            print("\nReusing saved RAG answer.")

            rag_result = {
                "question": question,
                "answer": question_checkpoint["answer"],
                "retrieval_context": question_checkpoint[
                    "retrieval_context"
                ]
            }

        else:

            print("\nGenerating RAG answer...")

            try:

                rag_result = generate_answer(question)

                question_checkpoint = {
                    "answer": rag_result["answer"],
                    "retrieval_context": rag_result[
                        "retrieval_context"
                    ],
                    "metrics": {}
                }

                checkpoint[question_id] = question_checkpoint
                save_checkpoint(checkpoint)

            except Exception as error:

                print("\nRAG PIPELINE ERROR:", error)

                question_checkpoint["pipeline_status"] = (
                    "RAG_PIPELINE_ERROR"
                )

                question_checkpoint["pipeline_error"] = str(error)

                checkpoint[question_id] = question_checkpoint
                save_checkpoint(checkpoint)

                continue

        print("\nGenerated Answer:")
        print(rag_result["answer"])

        # Create DeepEval test case
        test_case = LLMTestCase(
            input=rag_result["question"],
            actual_output=rag_result["answer"],
            expected_output=item["expected_answer"],
            retrieval_context=rag_result["retrieval_context"]
        )

        metrics = create_metrics(judge_model)

        # Evaluate both metrics
        for metric_name, metric in metrics.items():

            existing_result = (
                question_checkpoint
                .get("metrics", {})
                .get(metric_name, {})
            )

            # Skip completed evaluations
            if existing_result.get("status") in [
                "PASSED",
                "FAILED"
            ]:

                print(
                    f"\n{metric_name}: Already completed - "
                    f"{existing_result['status']}"
                )

                continue

            # Wait before making the next metric request
            if total_metric_attempts > 0:

                print(
                    f"\nWaiting {WAIT_SECONDS} seconds "
                    "before the next metric evaluation..."
                )

                time.sleep(WAIT_SECONDS)

            print("\nEvaluating:", metric_name)

            result = evaluate_metric(
                metric_name,
                metric,
                test_case
            )

            print("Status:", result["status"])

            if "score" in result:

                print("Score:", result["score"])
                print("Threshold:", result["threshold"])

            if "error" in result:

                print("Error:", result["error"])

            # Save result immediately
            question_checkpoint.setdefault(
                "metrics",
                {}
            )[metric_name] = result

            checkpoint[question_id] = question_checkpoint

            save_checkpoint(checkpoint)

            total_metric_attempts += 1

    # Final evaluation summary
    print("\n" + "=" * 70)
    print("PROMPT V2 EVALUATION SUMMARY")
    print("=" * 70)

    all_statuses = {
        "PASSED": 0,
        "FAILED": 0,
        "API_UNAVAILABLE": 0,
        "EVALUATION_ERROR": 0,
        "NOT_RUN": 0
    }

    metric_scores = {
        "FaithfulnessMetric": [],
        "AnswerRelevancyMetric": []
    }

    for item in dataset:

        question_id = item["id"]

        question_result = checkpoint.get(
            question_id,
            {}
        )

        print(f"\n{question_id}: {item['question']}")

        for metric_name in metric_scores:

            metric_result = (
                question_result
                .get("metrics", {})
                .get(metric_name, {})
            )

            status = metric_result.get(
                "status",
                "NOT_RUN"
            )

            all_statuses[status] += 1

            if "score" in metric_result:

                metric_scores[metric_name].append(
                    metric_result["score"]
                )

                print(
                    f"  {metric_name}: {status} "
                    f"(Score: {metric_result['score']:.3f})"
                )

            else:

                print(
                    f"  {metric_name}: {status}"
                )

    print("\n" + "-" * 70)
    print("TOTAL METRIC RESULTS")
    print("-" * 70)

    for status, count in all_statuses.items():
        print(f"{status}: {count}")

    print("\nAVERAGE METRIC SCORES")
    print("-" * 70)

    for metric_name, scores in metric_scores.items():

        if scores:

            average_score = sum(scores) / len(scores)

            print(
                f"{metric_name}: {average_score:.3f} "
                f"({len(scores)} completed evaluations)"
            )

        else:

            print(f"{metric_name}: No completed evaluations")

    print("\n" + "=" * 70)

    if (
        all_statuses["FAILED"] > 0
        or all_statuses["API_UNAVAILABLE"] > 0
        or all_statuses["EVALUATION_ERROR"] > 0
        or all_statuses["NOT_RUN"] > 0
    ):

        print("QUALITY GATE: NOT PASSED OR INCOMPLETE")

        if all_statuses["FAILED"] > 0:
            print("Some AI quality metrics failed.")

        if (
            all_statuses["API_UNAVAILABLE"] > 0
            or all_statuses["EVALUATION_ERROR"] > 0
        ):
            print("Some evaluations encountered errors.")

        if all_statuses["NOT_RUN"] > 0:
            print("Some metrics have not been evaluated.")

    else:

        print("QUALITY GATE: PASSED")

    print("=" * 70)


if __name__ == "__main__":
    evaluate_dataset()