
from src.rag_ingestion.pipeline import ingest_file


file_path = "data/raw/sample.txt"


chunks = ingest_file(
    file_path=file_path,
    strategy="recursive",
    chunk_size=150,
    overlap=30,
)


print("\nRAG DATA INGESTION RESULTS")
print("=" * 60)

print("Total chunks:", len(chunks))

for chunk in chunks:

    print("\n" + "-" * 60)

    print("Chunk index:", chunk.metadata["chunk_index"])

    print("Strategy:", chunk.metadata["chunking_strategy"])

    print("Source:", chunk.metadata["source"])

    print("Content length:", len(chunk.content))

    print("\nContent:")
    print(chunk.content)
