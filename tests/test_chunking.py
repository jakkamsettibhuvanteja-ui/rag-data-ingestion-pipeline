
import sys

sys.path.insert(0, "src")

from rag_ingestion.models import Document

from rag_ingestion.chunking import (
    fixed_size_chunking,
    sentence_chunking,
    paragraph_chunking,
    recursive_chunking,
    chunk_document,
)


sample_text = """
ARTIFICIAL INTELLIGENCE

Artificial Intelligence is a branch of computer science.
It focuses on creating intelligent machines.

MACHINE LEARNING

Machine Learning is a subset of Artificial Intelligence.
It allows computers to learn patterns from data.

DEEP LEARNING

Deep Learning is a subset of Machine Learning.
It uses neural networks with multiple layers.
"""


document = Document(
    content=sample_text.strip(),
    metadata={
        "source": "sample.txt",
        "file_type": "txt",
    },
)


def test_fixed_size():

    chunks = fixed_size_chunking(
        document,
        chunk_size=100,
        overlap=20,
    )

    assert len(chunks) > 0

    assert all(len(chunk.content) <= 100 for chunk in chunks)

    assert all(
        chunk.metadata["chunking_strategy"] == "fixed_size"
        for chunk in chunks
    )

    assert chunks[0].metadata["source"] == "sample.txt"

    print("Fixed-size chunking test passed!")


def test_sentence():

    chunks = sentence_chunking(
        document,
        chunk_size=100,
    )

    assert len(chunks) > 0

    assert all(chunk.content.strip() for chunk in chunks)

    print("Sentence chunking test passed!")


def test_paragraph():

    chunks = paragraph_chunking(
        document,
        chunk_size=100,
    )

    assert len(chunks) > 0

    assert all(chunk.content.strip() for chunk in chunks)

    print("Paragraph chunking test passed!")


def test_recursive():

    chunks = recursive_chunking(
        document,
        chunk_size=100,
        overlap=20,
    )

    assert len(chunks) > 0

    assert all(len(chunk.content) <= 100 for chunk in chunks)

    print("Recursive chunking test passed!")


def test_strategy_selector():

    strategies = [
        "fixed",
        "sentence",
        "paragraph",
        "recursive",
    ]

    for strategy in strategies:

        chunks = chunk_document(
            document,
            strategy=strategy,
            chunk_size=100,
            overlap=20,
        )

        assert len(chunks) > 0

    print("Strategy selector test passed!")


def test_invalid_strategy():

    try:

        chunk_document(
            document,
            strategy="invalid",
        )

    except ValueError:
        print("Invalid strategy test passed!")

    else:
        raise AssertionError(
            "Expected ValueError for invalid strategy."
        )


if __name__ == "__main__":

    test_fixed_size()
    test_sentence()
    test_paragraph()
    test_recursive()
    test_strategy_selector()
    test_invalid_strategy()

    print("\nAll chunking tests passed!")
