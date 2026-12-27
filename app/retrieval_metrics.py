
def precision_at_k(retrieved_ids, relevant_ids, k=3):
    """
    Calculate Precision@K.

    Precision@K = Relevant retrieved chunks / K
    """

    if k <= 0:
        raise ValueError("K must be greater than zero.")

    top_k = retrieved_ids[:k]

    relevant_set = set(relevant_ids)

    relevant_retrieved = sum(
        1 for chunk_id in top_k
        if chunk_id in relevant_set
    )

    return relevant_retrieved / k


def recall_at_k(retrieved_ids, relevant_ids, k=3):
    """
    Calculate Recall@K.

    Recall@K = Relevant retrieved chunks / Total relevant chunks
    """

    relevant_set = set(relevant_ids)

    if not relevant_set:
        return 0.0

    top_k = retrieved_ids[:k]

    relevant_retrieved = sum(
        1 for chunk_id in top_k
        if chunk_id in relevant_set
    )

    return relevant_retrieved / len(relevant_set)


def reciprocal_rank(retrieved_ids, relevant_ids):
    """
    Calculate Reciprocal Rank for one question.

    Reciprocal Rank = 1 / Rank of first relevant result
    """

    relevant_set = set(relevant_ids)

    for rank, chunk_id in enumerate(retrieved_ids, start=1):

        if chunk_id in relevant_set:
            return 1 / rank

    return 0.0


def mean_reciprocal_rank(retrieved_results, relevant_results):
    """
    Calculate MRR across multiple questions.

    MRR = Average of Reciprocal Ranks
    """

    if len(retrieved_results) != len(relevant_results):
        raise ValueError(
            "Retrieved results and relevant results "
            "must have the same number of questions."
        )

    if not retrieved_results:
        return 0.0

    reciprocal_ranks = []

    for retrieved_ids, relevant_ids in zip(
        retrieved_results,
        relevant_results
    ):

        score = reciprocal_rank(
            retrieved_ids,
            relevant_ids
        )

        reciprocal_ranks.append(score)

    return sum(reciprocal_ranks) / len(reciprocal_ranks)


if __name__ == "__main__":

    # Example retrieved results for one question
    retrieved_ids = [
        "novacart-chunk-4",
        "novacart-chunk-9",
        "novacart-chunk-6"
    ]

    # Ground-truth relevant chunk
    relevant_ids = ["novacart-chunk-9"]

    print("Precision@3:", precision_at_k(
        retrieved_ids, relevant_ids, k=3
    ))

    print("Recall@3:", recall_at_k(
        retrieved_ids, relevant_ids, k=3
    ))

    print("Reciprocal Rank:", reciprocal_rank(
        retrieved_ids, relevant_ids
    ))
