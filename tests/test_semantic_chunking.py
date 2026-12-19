import sys
from pathlib import Path

sys.path.insert(0, "src")

from rag_ingestion.models import Document
from rag_ingestion.semantic_chunking import (
    split_into_sentences,
    cosine_similarity,
    semantic_chunk_document,
)


def test_sentence_splitting():

    text = (
        "Python is a programming language. "
        "It is used in data science. "
        "The Earth revolves around the Sun."
    )

    sentences = split_into_sentences(text)

    assert len(sentences) == 3

    print("Sentence splitting test passed.")


def test_cosine_similarity():

    import numpy as np

    vector_a = np.array([1, 0, 0])
    vector_b = np.array([1, 0, 0])
    vector_c = np.array([0, 1, 0])

    assert abs(cosine_similarity(vector_a, vector_b) - 1.0) < 1e-6
    assert abs(cosine_similarity(vector_a, vector_c)) < 1e-6

    print("Cosine similarity test passed.")


def test_semantic_chunking():

    document = Document(
        content=(
            "Python is a programming language. "
            "Python supports functions and classes. "
            "Python is widely used for machine learning. "
            "The solar system contains eight planets. "
            "Earth is the third planet from the Sun. "
            "Jupiter is the largest planet."
        ),
        metadata={"source": "semantic_test.txt"},
    )

    chunks = semantic_chunk_document(
        document,
        similarity_threshold=0.65,
        max_chunk_size=500,
    )

    assert len(chunks) >= 1

    for chunk in chunks:
        assert chunk.content.strip()
        assert chunk.metadata["chunking_strategy"] == "semantic"

    print("\nSemantic chunks created:")

    for index, chunk in enumerate(chunks, start=1):
        print(f"\nChunk {index}:")
        print(chunk.content)


if __name__ == "__main__":

    test_sentence_splitting()
    test_cosine_similarity()
    test_semantic_chunking()

    print("\nAll semantic chunking tests passed!")