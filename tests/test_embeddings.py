
import sys
from pathlib import Path
import math

# Make the src directory importable.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag_ingestion.embeddings import (
    generate_document_embeddings,
    generate_query_embedding,
    EMBEDDING_DIMENSIONS,
)


def main():

    # Three sample document chunks.
    documents = [
        "Python is a popular programming language.",
        "Machine learning allows computers to learn from data.",
        "Deep learning is a subset of machine learning.",
    ]

    print("Generating document embeddings...")

    document_vectors = generate_document_embeddings(documents)

    assert len(document_vectors) == len(documents)

    for index, vector in enumerate(document_vectors):
        assert len(vector) == EMBEDDING_DIMENSIONS
        assert all(math.isfinite(value) for value in vector)

        print(
            f"Document {index + 1}: "
            f"{len(vector)} dimensions"
        )

    print("\nGenerating query embedding...")

    query = "What is machine learning?"

    query_vector = generate_query_embedding(query)

    assert len(query_vector) == EMBEDDING_DIMENSIONS
    assert all(math.isfinite(value) for value in query_vector)

    print("Query:", query)
    print("Query vector dimensions:", len(query_vector))

    print("\nAll embedding tests passed!")


if __name__ == "__main__":
    main()
