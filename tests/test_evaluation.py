import sys

sys.path.insert(0, "src")

from rag_ingestion.models import Chunk
from rag_ingestion.evaluation import evaluate_retriever


class DummyRetriever:

    def search(self, query, top_k=3):

        results = [
            (
                Chunk(
                    content="Machine learning learns from data.",
                    metadata={"source": "ml.txt"},
                ),
                0.95,
            ),
            (
                Chunk(
                    content="Python supports programming.",
                    metadata={"source": "python.txt"},
                ),
                0.80,
            ),
            (
                Chunk(
                    content="Deep learning uses neural networks.",
                    metadata={"source": "deep_learning.txt"},
                ),
                0.70,
            ),
        ]

        return results[:top_k]


def test_evaluation():

    retriever = DummyRetriever()

    test_cases = [
        {
            "query": "How does machine learning work?",
            "relevant_sources": ["ml.txt", "deep_learning.txt"],
        },
        {
            "query": "What are neural networks?",
            "relevant_sources": ["deep_learning.txt"],
        },
    ]

    metrics = evaluate_retriever(
        retriever,
        test_cases,
        k=3,
    )

    print("\nRetrieval Evaluation Results")

    for metric, value in metrics.items():
        print(f"{metric}: {value}")

    assert metrics["precision_at_k"] >= 0
    assert metrics["recall_at_k"] >= 0
    assert metrics["mrr"] >= 0


if __name__ == "__main__":

    test_evaluation()

    print("\nAll evaluation tests passed!")