import sys

sys.path.insert(0, "src")

from rag_ingestion.loaders import load_document

file_path = "data/raw/sample.txt"

documents = load_document(file_path)

print("Number of documents:", len(documents))

for document in documents:

    print("\nDocument Content:")
    print(document.content)

    print("\nDocument Metadata:")
    print(document.metadata)