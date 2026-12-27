
def evaluate_quality_gate(metrics, thresholds):
    """
    Compare actual retrieval metrics against configured thresholds.

    Returns:
        passed: Whether all metrics satisfy their thresholds.
        failures: List of metrics that failed.
    """

    failures = []

    for metric_name, minimum_value in thresholds.items():

        actual_value = metrics[metric_name]

        if actual_value < minimum_value:

            failures.append({
                "metric": metric_name,
                "actual": actual_value,
                "required": minimum_value
            })

    passed = len(failures) == 0

    return passed, failures


if __name__ == "__main__":

    # Example: Your current evaluation results
    metrics = {
        "precision_at_k": 0.417,
        "recall_at_k": 1.0,
        "mrr": 1.0
    }

    thresholds = {
        "precision_at_k": 0.40,
        "recall_at_k": 0.90,
        "mrr": 0.90
    }

    passed, failures = evaluate_quality_gate(
        metrics,
        thresholds
    )

    if passed:

        print("\nQUALITY GATE: PASSED")
        print("All retrieval metrics meet their thresholds.")

    else:

        print("\nQUALITY GATE: FAILED")

        for failure in failures:

            print(
                f"{failure['metric']}: "
                f"Actual={failure['actual']}, "
                f"Required={failure['required']}"
            )
