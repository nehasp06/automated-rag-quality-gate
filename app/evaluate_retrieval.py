
import json
import sys
from pathlib import Path

from app.retriever import search_documents_with_ids

from app.retrieval_metrics import (
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    mean_reciprocal_rank
)

from app.quality_gate import evaluate_quality_gate


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = PROJECT_ROOT / "tests" / "golden_dataset.json"

CONFIG_PATH = PROJECT_ROOT / "config" / "evaluation_config.json"


def load_json_file(file_path):
    """Load a JSON file."""

    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def evaluate_retrieval():

    dataset = load_json_file(DATASET_PATH)
    config = load_json_file(CONFIG_PATH)

    k = config["top_k"]
    thresholds = config["thresholds"]

    all_retrieved_ids = []
    all_relevant_ids = []

    precision_scores = []
    recall_scores = []

    print("\n" + "=" * 65)
    print("NOVACART RAG RETRIEVAL EVALUATION")
    print("=" * 65)

    for item in dataset:

        question = item["question"]
        relevant_ids = item["relevant_chunk_ids"]

        results = search_documents_with_ids(
            question,
            k=k
        )

        retrieved_ids = [
            result["chunk_id"]
            for result in results
        ]

        precision = precision_at_k(
            retrieved_ids, relevant_ids, k=k
        )

        recall = recall_at_k(
            retrieved_ids, relevant_ids, k=k
        )

        rr = reciprocal_rank(
            retrieved_ids, relevant_ids
        )

        all_retrieved_ids.append(retrieved_ids)
        all_relevant_ids.append(relevant_ids)

        precision_scores.append(precision)
        recall_scores.append(recall)

        print("\nQuestion ID:", item["id"])
        print("Question:", question)
        print("Expected chunks:", relevant_ids)
        print("Retrieved chunks:", retrieved_ids)

        print(f"Precision@{k}: {precision:.3f}")
        print(f"Recall@{k}: {recall:.3f}")
        print(f"Reciprocal Rank: {rr:.3f}")

    # Calculate overall metrics
    metrics = {
        "precision_at_k": sum(precision_scores) / len(precision_scores),
        "recall_at_k": sum(recall_scores) / len(recall_scores),
        "mrr": mean_reciprocal_rank(
            all_retrieved_ids,
            all_relevant_ids
        )
    }

    print("\n" + "=" * 65)
    print("OVERALL RETRIEVAL QUALITY REPORT")
    print("=" * 65)

    print("Total questions evaluated:", len(dataset))

    for metric_name, value in metrics.items():
        print(f"{metric_name}: {value:.3f}")

    # Run quality gate
    passed, failures = evaluate_quality_gate(
        metrics,
        thresholds
    )

    print("\n" + "=" * 65)
    print("QUALITY GATE RESULT")
    print("=" * 65)

    if passed:

        print("QUALITY GATE: PASSED")
        print("All retrieval metrics meet their thresholds.")

    else:

        print("QUALITY GATE: FAILED")

        for failure in failures:

            print(
                f"{failure['metric']}: "
                f"Actual={failure['actual']:.3f}, "
                f"Required={failure['required']:.3f}"
            )

    print("=" * 65)

    return passed


if __name__ == "__main__":

    try:

        quality_passed = evaluate_retrieval()

        if not quality_passed:
            sys.exit(1)

        sys.exit(0)

    except Exception as error:

        print("\nEVALUATION ERROR:", error)
        sys.exit(1)
