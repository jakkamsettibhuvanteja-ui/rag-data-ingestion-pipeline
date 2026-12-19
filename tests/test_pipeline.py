
import sys

sys.path.insert(0, "src")

from rag_ingestion.loaders import load_document
from rag_ingestion.preprocessing import preprocess_documents


file_path = (
    "data/raw/Invest Telangana Global Summit 2026 Report.pdf"
)


# STEP 1: Load the document
raw_documents = load_document(file_path)

print("=" * 50)
print("RAW DOCUMENT")
print("=" * 50)

for document in raw_documents:
    print(document.content)


# STEP 2: Preprocess the document
processed_documents = preprocess_documents(raw_documents)

print("\n" + "=" * 50)
print("PROCESSED DOCUMENT")
print("=" * 50)

for document in processed_documents:
    print(document.content)


# STEP 3: Display metadata
print("\n" + "=" * 50)
print("DOCUMENT METADATA")
print("=" * 50)

for document in processed_documents:
    print(document.metadata)


print("\nDocument ingestion and preprocessing completed!")
