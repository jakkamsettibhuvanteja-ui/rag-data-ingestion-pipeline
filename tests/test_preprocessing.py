
import sys

sys.path.insert(0, "src")

from rag_ingestion.models import Document
from rag_ingestion.preprocessing import (
    clean_text,
    preprocess_document,
    preprocess_documents,
)


def test_clean_text():

    raw_text = (
        "   Artificial    Intelligence   \r\n"
        "\r\n"
        "Machine   Learning\t is important.\r\n"
        "\r\n\r\n"
    )

    cleaned = clean_text(raw_text)

    expected = (
        "Artificial Intelligence\n\n"
        "Machine Learning is important."
    )

    assert cleaned == expected

    print("Test 1 passed: Whitespace normalization")


def test_control_characters():

    raw_text = "Artificial\x00 Intelligence"

    cleaned = clean_text(raw_text)

    assert "\x00" not in cleaned

    assert cleaned == "Artificial Intelligence"

    print("Test 2 passed: Control character removal")


def test_document_metadata_preservation():

    document = Document(
        content="   Machine    Learning   ",
        metadata={
            "source": "AI_Notes.pdf",
            "page": 5,
            "file_type": "pdf",
        },
    )

    processed = preprocess_document(document)

    assert processed.content == "Machine Learning"

    assert processed.metadata == document.metadata

    assert processed is not document

    print("Test 3 passed: Metadata preservation")


def test_multiple_documents():

    documents = [
        Document(
            content="   Python    is powerful. ",
            metadata={"source": "python.txt"},
        ),
        Document(
            content="   AI   is interesting. ",
            metadata={"source": "ai.txt"},
        ),
    ]

    processed = preprocess_documents(documents)

    assert len(processed) == 2

    assert processed[0].content == "Python is powerful."

    assert processed[1].content == "AI is interesting."

    print("Test 4 passed: Multiple document preprocessing")


if __name__ == "__main__":

    test_clean_text()

    test_control_characters()

    test_document_metadata_preservation()

    test_multiple_documents()

    print("\nAll preprocessing tests passed!")
