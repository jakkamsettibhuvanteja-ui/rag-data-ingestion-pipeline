import sys

sys.path.insert(0, "src")

from rag_ingestion.loaders import load_documents_from_directory


def test_directory_loading():

    documents = load_documents_from_directory("data/raw")

    assert len(documents) > 0

    print("\nDirectory loading results:")

    for document in documents:

        print("\nSource:", document.metadata.get("source"))
        print("File type:", document.metadata.get("file_type"))
        print("Content length:", len(document.content))

    print("\nDirectory loading test passed!")


if __name__ == "__main__":
    test_directory_loading()