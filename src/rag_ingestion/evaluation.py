from typing import Any


def evaluate_retriever(
    retriever: Any,
    test_cases: list[dict],
    k: int = 3,
) -> dict:

    if k <= 0:
        raise ValueError("k must be positive.")

    if not test_cases:
        raise ValueError("At least one test case is required.")

    total_precision = 0.0
    total_recall = 0.0
    total_reciprocal_rank = 0.0

    for test_case in test_cases:

        query = test_case["query"]
        relevant_sources = set(test_case["relevant_sources"])

        if not relevant_sources:
            raise ValueError("Relevant sources cannot be empty.")

        results = retriever.search(query, top_k=k)

        retrieved_sources = []

        for result in results:

            chunk = result[0]

            source = chunk.metadata.get("source")

            if source is not None and source not in retrieved_sources:
                retrieved_sources.append(source)

        relevant_count = sum(
            1
            for source in retrieved_sources
            if source in relevant_sources
        )

        # Source-level Precision@K.
        precision = relevant_count / k

        # Source-level Recall@K.
        recall = relevant_count / len(relevant_sources)

        reciprocal_rank = 0.0

        for rank, source in enumerate(retrieved_sources, start=1):

            if source in relevant_sources:
                reciprocal_rank = 1 / rank
                break

        total_precision += precision
        total_recall += recall
        total_reciprocal_rank += reciprocal_rank

    number_of_queries = len(test_cases)

    return {
        "precision_at_k": total_precision / number_of_queries,
        "recall_at_k": total_recall / number_of_queries,
        "mrr": total_reciprocal_rank / number_of_queries,
        "k": k,
        "number_of_queries": number_of_queries,
    }